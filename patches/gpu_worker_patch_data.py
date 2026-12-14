# gpu_worker_patch_data.py
# SM80 (170HX) prefill-lane port, patch 4b/5
# Worker wiring: create the lane after the runner is warm (lazy, on the
# first execute_model after init_device), submit scheduler_output.lane_jobs
# before the main forward, take the lane report after it, and publish the
# main path's load. The scheduler does not know about the lane thread; the
# worker owns it entirely.
#
# Anchors are exact strings from vllm 0.34.0rc1.dev897+g9c1d45c21
# vllm/v1/worker/gpu_worker.py.

ANCHORS = [
    # 1) imports (anchor on the gpu import block near the top).
    (
        "from vllm.distributed import (\n    ensure_model_parallel_initialized,",
        "from vllm.v1.lane.prefill import PrefillLane\nfrom vllm.v1.lane.jobs import LaneJob\nfrom vllm.distributed import (\n    ensure_model_parallel_initialized,",
    ),
    # 2) execute_model: submit + report around the main forward.
    (
        '''        with self.annotate_profile(scheduler_output):
            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )''',
        '''        if getattr(scheduler_output, "lane_jobs", None):
            self._prefill_lane_submit(scheduler_output)
        with self.annotate_profile(scheduler_output):
            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )
            output = self._prefill_lane_poll(scheduler_output, output)''',
    ),
    # 3) lane accessors on Worker (inserted after execute_model — NOT right
    #    before it: this fork decorates execute_model, and methods inserted
    #    between the decorator stack and the def get wrapped by it).
    (
        '''    def take_draft_token_ids(''',
        '''    # -- prefill lane (SM80 port) ------------------------------------------

    # A lane report taken from the runtime but not yet attached to any step
    # output: the step that finished the job may carry no main-path work, so
    # its execute_model returns None. Attached on the next poll instead —
    # dropping it would lose the job's settled signal and hang its request.
    # (prefill-lane port, phase 3.1)
    _pending_lane_report: object | None = None

    @property
    def prefill_lane(self) -> "PrefillLane | None":
        """The lane, created lazily on the first call after init_device."""
        lane = getattr(self, "_prefill_lane", None)
        if lane is None and not getattr(self, "_prefill_lane_failed", False):
            config = self.vllm_config.prefill_lane_config
            if config.enabled:
                try:
                    lane = PrefillLane.create(self.model_runner, self.vllm_config)
                except Exception:  # noqa: BLE001
                    logger.exception("Prefill lane start failed")
                    lane = None
                if lane is None:
                    # Do not retry every step; create() turned the config off
                    # when it disabled itself.
                    if config.enabled:
                        self._prefill_lane_failed = True
                else:
                    self._prefill_lane = lane
        return lane

    def _prefill_lane_submit(self, scheduler_output: "SchedulerOutput") -> None:
        lane = self.prefill_lane
        if lane is None:
            return
        # The main path's load this step: running decodes + short prompts.
        lane.set_main_load(
            len(scheduler_output.scheduled_cached_reqs.req_ids)
            + len(scheduler_output.scheduled_new_reqs)
        )
        lane.submit(
            LaneJob(
                job_id=job.job_id,
                new_req=job.new_req,
                end=job.end,
                zero_block_ids=job.zero_block_ids,
            )
            for job in scheduler_output.lane_jobs
        )

    def _prefill_lane_poll(
        self,
        scheduler_output: "SchedulerOutput",
        output: Any,
    ) -> Any:
        lane = getattr(self, "_prefill_lane", None)
        if lane is None:
            return output
        report = lane.take_report()
        # A None output cannot carry the report, and take_report already
        # consumed the runtime's queue: keep the report on the worker and
        # attach it to a later poll's output, or the job's settled signal is
        # lost and its request waits forever. (prefill-lane port, phase 3.1)
        pending = self._pending_lane_report
        if report:
            if pending is not None:
                pending.finished |= report.finished
                pending.failed |= report.failed
            else:
                pending = report
        if pending is not None and output is not None:
            try:
                output.lane_report = pending
                pending = None
            except Exception:  # noqa: BLE001
                pass
        self._pending_lane_report = pending
        if report.failed:
            # Fail-stop: a lane job failure is a bug in the lane or a
            # configuration it does not handle (ReVolta semantics). The
            # scheduler raises on it in update_from_output.
            logger.error(
                "Prefill lane job(s) %s failed; the engine will stop.",
                sorted(report.failed),
            )
        return output

    def take_draft_token_ids(''',
    ),
]
