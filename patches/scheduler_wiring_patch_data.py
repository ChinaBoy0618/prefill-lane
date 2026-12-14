# scheduler_lane_wiring_patch_data.py
# SM80 (170HX) prefill-lane port, patch 7/7
# Wires PrefillLaneScheduler into the 760 fork's scheduler: the 9 hooks,
# mirroring ReVolta's integration points, adapted to this fork's control
# flow (_handle_blocked_waiting_request instead of
# _try_promote_blocked_waiting_request; step_skipped_waiting via
# skip_request; no exact_end.hits; _store_retry signature).

ANCHORS = [
    # ---- request.py: WAITING_FOR_LANE status ------------------------------
    (
        '''    WAITING_FOR_REMOTE_KVS = enum.auto()
    WAITING_FOR_STREAMING_REQ = enum.auto()''',
        '''    WAITING_FOR_REMOTE_KVS = enum.auto()
    WAITING_FOR_STREAMING_REQ = enum.auto()
    # Held by the prefill lane: its blocks are allocated and its job runs on
    # the lane thread; the main path never preempts it here. (prefill-lane
    # port; must stay before PREEMPTED — later statuses count as finished.)
    WAITING_FOR_LANE = enum.auto()''',
    ),
    # ---- scheduler.py: import --------------------------------------------
    (
        '''from vllm.v1.core.sched.output import (
    CachedRequestData,''',
        '''from vllm.v1.core.sched.lane import (
    LANE_WAIT,
    PrefillLaneScheduler,
    lane_block_ids,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,''',
    ),
    # ---- scheduler.py: lane init (after the mamba split flags) ------------
    (
        '''        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )''',
        '''        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        # Prefill lane scheduler side (SM80 port). Created when the lane is
        # enabled; if the configuration cannot run it, every long prompt
        # takes the normal path with the reason logged once.
        self.lane: PrefillLaneScheduler | None = None
        if self.vllm_config.prefill_lane_config.enabled:
            self.lane = PrefillLaneScheduler(
                self.vllm_config,
                mamba_align=self.need_mamba_block_aligned_split,
                mamba_state_block_size=(
                    self.cache_config.block_size
                ),
                use_eagle=self.use_eagle,
            )
            if self.lane.mamba_align:
                self.lane.retention_interval = (
                    self.cache_config.prefix_cache_retention_interval or None
                )''',
    ),
    # ---- scheduler.py: admit call in the waiting loop ----------------------
    # Insert the lane admission check right before the fork's per-request
    # bookkeeping resets; sets lane_end for the allocation below.
    (
        '''                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False''',
        '''                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                # Prefill lane admission (SM80 port): a plain-WAITING request
                # whose remaining prefill the lane takes gets its lane end
                # here; the tokens up to it are allocated now but scheduled
                # on the lane, and the request waits in WAITING_FOR_LANE.
                lane_end = None
                if (
                    self.lane is not None
                    and request.status == RequestStatus.WAITING
                    and num_computed_tokens == 0
                    and not num_external_computed_tokens
                    and not load_kv_async
                ):
                    lane_end = self.lane.admit(request, num_computed_tokens)
                    if lane_end == LANE_WAIT:
                        break
                    if self.lane.deferred:
                        request_queue.pop_request()
                        step_skipped_waiting.appendleft(request)
                        continue''',
    ),
    # ---- scheduler.py: zero-token diagnostics at the budget assert ----------
    (
        '''                    num_new_tokens = min(num_new_tokens, request_token_budget)
                    assert num_new_tokens > 0''',
        '''                    # Prefill lane: the job's tokens are computed on the lane
                    # thread and their blocks were committed at admission; the
                    # main path's per-step token budget does not apply to them.
                    # (prefill-lane port, phase 3; without this the 8192 budget
                    # clip starves the lane's block allocation and promote's
                    # cache_blocks slices past the block list.)
                    if lane_end is None:
                        num_new_tokens = min(num_new_tokens, request_token_budget)
                    if num_new_tokens <= 0 and self.lane is not None:
                        # Diagnostics for the lane bring-up (temporary).
                        logger.error(
                            "lane debug: zero tokens req=%s status=%s computed=%s "
                            "new=%s lane_end=%s budget=%s token_budget=%s "
                            "input_budget=%s deferred=%s",
                            request.request_id,
                            request.status,
                            num_computed_tokens,
                            num_new_tokens,
                            lane_end,
                            request_token_budget,
                            token_budget,
                            input_budget,
                            len(self.deferred_waiting),
                        )
                    assert num_new_tokens > 0''',
    ),
    # ---- scheduler.py: skip the mamba-aligned split for lane jobs ----------
    (
        '''                    # Apply Mamba alignment before encoder caps.
                    if self.need_mamba_block_aligned_split:
                        num_new_tokens = self._mamba_block_aligned_split(''',
        '''                    # Apply Mamba alignment before encoder caps. A lane
                    # job already ends on a state checkpoint (lane_end), so
                    # the main path's split must not clip it.
                    if self.need_mamba_block_aligned_split and lane_end is None:
                        num_new_tokens = self._mamba_block_aligned_split(''',
    ),
    # ---- scheduler.py: lane jobs keep their full tail (no spec lookahead) ---
    # _reserve_prefill_lookahead reserves a draft-lookahead tail for the main
    # path's chunked prefill; a lane job ends on its state checkpoint and
    # must not be shortened (it would make lane_end - num_computed_tokens
    # inconsistent with the blocks the scheduler allocated).
    (
        '''                    # Multi-module MTP: avoid ending a prefill chunk within
                    # num_prefill_lookahead of the prefill end.
                    num_new_tokens = self._reserve_prefill_lookahead(
                        request, num_computed_tokens, num_new_tokens
                    )''',
        '''                    # Multi-module MTP: avoid ending a prefill chunk within
                    # num_prefill_lookahead of the prefill end. A lane job's
                    # tokens are all prefilled on the lane; the main path only
                    # samples the last prompt token, so no lookahead tail.
                    if lane_end is None:
                        num_new_tokens = self._reserve_prefill_lookahead(
                            request, num_computed_tokens, num_new_tokens
                        )''',
    ),
    # ---- scheduler.py: lane jobs allocate to lane_end, not num_tokens ------
    # (the fork's num_new_tokens assignment; the lane replaces it)
    (
        '''                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens''',
        '''                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    if lane_end is not None:
                        # Prefill lane: the lane computes these tokens.
                        num_new_tokens = lane_end - num_computed_tokens
                    else:
                        num_new_tokens = request.num_tokens - num_computed_tokens''',
    ),
    # ---- scheduler.py: divert the lane-held request out of the main batch --
    (
        '''                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self.running.append(request)''',
        '''                if lane_end is not None:
                    # Prefill lane: blocks are allocated (up to lane_end);
                    # the job computes [num_computed_tokens, lane_end) on the
                    # lane thread and the request waits for its report.
                    assert self.lane is not None
                    request = request_queue.pop_request()
                    self.deferred_waiting.discard(request)
                    request.status = RequestStatus.WAITING_FOR_LANE
                    step_skipped_waiting.appendleft(request)
                    request.num_computed_tokens = num_computed_tokens
                    _lane_blocks = self.kv_cache_manager.get_blocks(request_id)
                    self.lane.issue(
                        request,
                        lane_block_ids(
                            _lane_blocks,
                            self.kv_cache_config.kv_cache_groups,
                            lane_end,
                            self.lane.mamba_align,
                        ),
                        lane_end,
                        kv_cache_groups=self.kv_cache_config.kv_cache_groups,
                        blocks=_lane_blocks,
                    )
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self.running.append(request)''',
    ),
    # ---- scheduler.py: keep the lane's blocks out of the step zero list ----
    # The main runner zeroes new_block_ids_to_zero on the MAIN stream at the
    # step head; the lane writes those same blocks on the LANE stream. The
    # two streams are unsynchronized, so the zero races the lane's KV writes
    # and long prompts decode to garbage (report §16.3). The lane zeroes its
    # own blocks before its first chunk instead (upstream PR #71544's
    # PrefillJob.zero_block_ids semantics). (prefill-lane port, phase 4.2)
    (
        '''    def _get_new_block_ids_to_zero(self) -> list[int] | None:
        # Drain new attention block ids every step so the manager-side list
        # does not grow unbounded; only kv-cache zeroing consumes them.
        new_block_ids_to_zero = self.kv_cache_manager.take_new_block_ids()
        if not self.needs_kv_cache_zeroing:
            return None
        return new_block_ids_to_zero or None''',
        '''    def _get_new_block_ids_to_zero(self) -> list[int] | None:
        # Drain new attention block ids every step so the manager-side list
        # does not grow unbounded; only kv-cache zeroing consumes them.
        new_block_ids_to_zero = self.kv_cache_manager.take_new_block_ids()
        if not self.needs_kv_cache_zeroing:
            return None
        # Blocks a lane job writes: the lane zeroes them itself, on its own
        # stream, before its first chunk — zeroing them here would race the
        # lane's writes. (prefill-lane port, phase 4.2)
        if self.lane is not None and new_block_ids_to_zero:
            lane_owned = self.lane.zero_block_ids_of_pending_jobs()
            if lane_owned:
                lane_set = set(lane_owned)
                new_block_ids_to_zero = [
                    b for b in new_block_ids_to_zero if b not in lane_set
                ]
        return new_block_ids_to_zero or None''',
    ),
    # ---- scheduler.py: count lane-bypassed long prompts on the main path ----
    (
        '''                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)''',
        '''                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                if self.lane is not None:
                    self.lane.scheduled_on_main_path(request)''',
    ),
    # ---- scheduler.py: attach lane_jobs to the SchedulerOutput -------------
    (
        '''        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store''',
        '''        if self.lane is not None:
            scheduler_output.lane_jobs = self.lane.take_jobs()
            # The step's zero list was built before take_jobs drained the
            # lane's pending jobs, so blocks the lane owns are still in it:
            # the main stream zeroing them would race the lane's writes on
            # the lane stream. Strip them here — the _get_new_block_ids_to_zero
            # filter only covers the steps after the issue one.
            # (prefill-lane port, phase 4.2)
            if scheduler_output.new_block_ids_to_zero:
                owned = {
                    b
                    for job in scheduler_output.lane_jobs
                    for b in job.zero_block_ids
                }
                if owned:
                    scheduler_output.new_block_ids_to_zero = [
                        b
                        for b in scheduler_output.new_block_ids_to_zero
                        if b not in owned
                    ]

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store''',
    ),
    # ---- scheduler.py: abort a lane-held request's job at finish -----------
    (
        '''        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:''',
        '''        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if (
                request.status == RequestStatus.WAITING_FOR_LANE
                and self.lane is not None
            ):
                # The request died while its job ran: the blocks wait for the
                # job's report (the lane is still writing them).
                delay_free_blocks = self.lane.abort(request)
            elif request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:''',
    ),
    # ---- scheduler.py: blocked-waiting set gains WAITING_FOR_LANE ----------
    (
        '''        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
        )''',
        '''        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
            RequestStatus.WAITING_FOR_LANE,
        )''',
    ),
    # ---- scheduler.py: promote a settled lane request in _handle_blocked ---
    (
        '''        elif request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            # Streaming input request waiting for more input.
            assert not request.streaming_queue
            return False

        return True''',
        '''        elif request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            # Streaming input request waiting for more input.
            assert not request.streaming_queue
            return False

        elif request.status == RequestStatus.WAITING_FOR_LANE:
            # The lane job finished on this rank: its KV is cached up to the
            # job's end and the request continues on the main path, which
            # computes the rest and samples. (prefill-lane port)
            assert self.lane is not None
            status = self.lane.promote(request, self.kv_cache_manager)
            if status is None:
                return False
            if request.num_computed_tokens == 0:
                self._inflight_prefills.discard(request)
            request.status = status

        return True''',
    ),
    # ---- scheduler.py: apply the worker's lane report in update_from_output -
    (
        '''        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output''',
        '''        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output

        if self.lane is not None:
            # The worker reports finished lane jobs; promote happens in
            # _handle_blocked_waiting_request on the next scheduling pass.
            # A job that failed on the worker raises here (engine stops).
            self.lane.update(model_runner_output.lane_report)''',
    ),
    # ---- outputs.py: ModelRunnerOutput carries the lane report -------------
    (
        '''    ec_connector_output: ECConnectorOutput | None = None''',
        '''    ec_connector_output: ECConnectorOutput | None = None

    # Finished/failed prefill-lane job IDs this rank reported since its last
    # step (prefill-lane port; None keeps the wire unchanged).
    lane_report: object | None = None''',
    ),
    # ---- lane.py: tolerate a repeated finished job id -----------------------
    # step_with_batch_queue can ride one take_report() result on two step
    # outputs; the second update() must not KeyError on the id that promote
    # already dropped.
    (
        '''        for job_id in sorted(report.finished):
            state = self.jobs[job_id]''',
        '''        for job_id in sorted(report.finished):
            # A step output can carry the same report twice (batch queue);
            # an id already promoted and dropped here is not an error.
            if job_id not in self.jobs:
                continue
            state = self.jobs[job_id]''',
    ),
]
