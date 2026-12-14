# lane_runner_patch_data.py
# SM80 (170HX) prefill-lane port, patch 8/8 (phase 3)
# The lane's own GPUModelRunner instance (vllm/v1/lane/fork_runner.py):
# 1) the workspace manager gains a second lane when the prefill lane is on,
#    which the lane thread selects through use_workspace_lane(1);
# 2) the PLE disk-offload staging window is scope-keyed, so the lane stages
#    and reads its own staging rows beside the main path's.
#
# Anchors are exact strings from the container's vllm tree
# (0.34.0rc1.dev897+g9c1d45c21 + the fork's patches).

ANCHORS = [
    # ---- gpu_worker.py: a second workspace lane for the prefill lane ------
    (
        '''def _num_workspace_lanes(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    return (
        2 if spec_config is not None and spec_config.uses_separate_workspace_lane else 1
    )''',
        '''def _num_workspace_lanes(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    lanes = (
        2 if spec_config is not None and spec_config.uses_separate_workspace_lane else 1
    )
    # The prefill lane's thread selects lane 1 (lane_scope); give the
    # manager a second independent workspace set for it. (prefill-lane
    # port, phase 3)
    lane_config = getattr(vllm_config, "prefill_lane_config", None)
    if lane_config is not None and lane_config.enabled:
        lanes = max(lanes, 2)
    return lanes''',
    ),
    # ---- ngram_embedding.py: scope-keyed PLE disk-offload staging ---------
    # The staging window (host_ids + planes) is a fixed device buffer the
    # worker's prepare_inputs rewrites every step for the main path's
    # tokens. The lane's forward reads it from the lane thread with the
    # lane's ids. Key the whole staging state by runner scope: the main
    # runner keeps the persistent buffers; a lane gets its own set through
    # scoped_get/scoped_set (per-scope state, made on the lane's first
    # staging call and reused after).
    (
        '''    def copy_ids_to_host(self, ids: torch.Tensor) -> None:
        self._host_ids[: ids.shape[0]].copy_(ids, non_blocking=True)''',
        '''    def _staging(self):
        """(host_ids, planes, output, row_ids) for this runner scope.

        Main keeps the persistent buffers; a lane gets its own set, made on
        its first staging call and cached in its scope's state. The file
        handles, shard views and sizes (_fds/_sources/_shard_size) are
        read-only after bind and shared as is. (prefill-lane port, phase 3)
        """
        from vllm.v1.lane.scope import in_lane, scoped_get, scoped_set

        if not in_lane():
            return (
                self._host_ids,
                self._planes,
                getattr(self, "_output", None),
                getattr(self, "_row_ids", None),
            )
        key = "ple_disk_offload_staging"
        state = scoped_get(self, key)
        if state is None:
            rows = self._host_ids.shape
            device = self.weight.device
            host_ids = torch.empty(
                rows, dtype=self._host_ids.dtype, device="cpu", pin_memory=True
            )
            planes: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for name, (_, host, _) in self._planes.items():
                shape, dtype = (*rows, host.shape[-1]), host.dtype
                new_host = torch.empty(
                    shape, dtype=dtype, device="cpu", pin_memory=True
                )
                planes[name] = (
                    torch.zeros(shape, dtype=dtype, device=device),
                    new_host,
                    torch.empty_like(new_host).view(torch.uint8).flatten(0, 1),
                )
            output = row_ids = None
            if self._nvfp4:
                output = torch.zeros(
                    (*rows, self.weight.shape[-1]),
                    dtype=self._planes["weight"][0].dtype,
                    device=device,
                )
                row_ids = torch.arange(rows[0] * rows[1], device=device)
            state = (host_ids, planes, output, row_ids)
            scoped_set(self, key, state)
        return state

    def copy_ids_to_host(self, ids: torch.Tensor) -> None:
        host_ids, _, _, _ = self._staging()
        host_ids[: ids.shape[0]].copy_(ids, non_blocking=True)''',
    ),
    (
        '''    def stage_rows(self, num_tokens: int) -> None:
        """Read the rows of `_host_ids[:num_tokens]` and copy them to staging."""
        ids = self._host_ids[:num_tokens].flatten()
        if not self._fds:
            for _, host, _ in self._planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
        else:
            ids, inverse = ids.unique(return_inverse=True)
            if ids.numel() and not 0 <= ids[0] <= ids[-1] < self.org_vocab_size:
                raise IndexError(f"PLE id out of range for {self.org_vocab_size} rows")
            shard = ids // self._shard_size
            local = ids - shard * self._shard_size
            for name, (_, host, rows) in self._planes.items():
                out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
                self._read_rows(name, shard, local, rows[: ids.numel()])
                torch.index_select(rows[: ids.numel()], 0, inverse, out=out)
        for staging, host, _ in self._planes.values():
            staging[:num_tokens].copy_(host[:num_tokens], non_blocking=True)''',
        '''    def stage_rows(self, num_tokens: int) -> None:
        """Read the rows of the scope's ids and copy them to its staging."""
        host_ids, planes, _, _ = self._staging()
        ids = host_ids[:num_tokens].flatten()
        if not self._fds:
            for _, host, _ in planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
        else:
            ids, inverse = ids.unique(return_inverse=True)
            if ids.numel() and not 0 <= ids[0] <= ids[-1] < self.org_vocab_size:
                raise IndexError(f"PLE id out of range for {self.org_vocab_size} rows")
            shard = ids // self._shard_size
            local = ids - shard * self._shard_size
            for name, (_, host, rows) in planes.items():
                out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
                self._read_rows(name, shard, local, rows[: ids.numel()])
                torch.index_select(rows[: ids.numel()], 0, inverse, out=out)
        for staging, host, _ in planes.values():
            staging[:num_tokens].copy_(host[:num_tokens], non_blocking=True)''',
    ),
    (
        '''    def staged_rows(self, num_tokens: int) -> torch.Tensor:
        """Return this step's staged rows, decoded if they are NVFP4."""
        weight, *scale = (
            staging[:num_tokens] for staging, _, _ in self._planes.values()
        )
        if not self._nvfp4:
            return weight.flatten(-2)
        num_rows = weight.shape[0] * weight.shape[1]
        output = self._output[:num_tokens]
        # Staged rows are compact, so the i-th staged row has id i.
        Qwen4ExpPLENvFp4EmbeddingMethod.decode_rows(
            weight,
            scale[0],
            self.weight_scale_2,
            self._row_ids[:num_rows],
            output,
            0,
            num_rows,
        )
        return output.flatten(-2)''',
        '''    def staged_rows(self, num_tokens: int) -> torch.Tensor:
        """Return this scope's staged rows, decoded if they are NVFP4."""
        _, planes, output_buf, row_ids = self._staging()
        weight, *scale = (
            staging[:num_tokens] for staging, _, _ in planes.values()
        )
        if not self._nvfp4:
            return weight.flatten(-2)
        num_rows = weight.shape[0] * weight.shape[1]
        output = output_buf[:num_tokens]
        # Staged rows are compact, so the i-th staged row has id i.
        Qwen4ExpPLENvFp4EmbeddingMethod.decode_rows(
            weight,
            scale[0],
            self.weight_scale_2,
            row_ids[:num_rows],
            output,
            0,
            num_rows,
        )
        return output.flatten(-2)''',
    ),
    # ---- gpu_worker.py: build and bind the lane at KV-cache time ---------
    # The lane used to be created lazily on the first execute_model, but a
    # lane job arrives with lane_jobs set on the very step that admitted it,
    # and its runner needs block_tables/KV views before any chunk runs. The
    # full setup therefore runs right after the main runner's KV cache: the
    # lane's profiled activation peak was already counted by memory
    # profiling only when the profile_warmup ran — which for a lazy lane
    # never did, so fit_after_kv's free-memory check doubles as the guard
    # here (the lane turns itself off when the room is missing).
    (
        '''        from vllm.dsv41_memory import maybe_enable_expandable_after_kv

        maybe_enable_expandable_after_kv()''',
        '''        # Prefill lane full setup (SM80 port, phase 3): the lane runner
        # is built here, on the main thread but through the runtime's lane
        # thread (call), and binds to the just-created KV cache. Lazy
        # creation on the first execute_model would be too late: a lane job
        # can arrive with lane_jobs already set on that first step.
        lane_cfg = getattr(self.vllm_config, "prefill_lane_config", None)
        if lane_cfg is not None and lane_cfg.enabled:
            from vllm.v1.lane.prefill import PrefillLane

            # The lane runtime's thread runs under inference_mode (its
            # forwards must), but the runner construction and KV binding do
            # staged in-place writes the mode forbids; drop out of it for
            # setup only.
            with torch.inference_mode(False):
                with torch.no_grad():
                    # The lane's warm-ups must grow the (process-global)
                    # workspace manager to the sizes the forwards need, so
                    # unlock for the setup. Re-lock only if it was locked
                    # on entry: on this fork the main runner locks at the
                    # end of capture_model, AFTER this hook, and an
                    # unconditional re-lock here would lock the workspace
                    # before capture, killing capture-stream workspace
                    # allocations (marlin_locks assert). (prefill-lane
                    # port, phase 3.1)
                    import vllm.v1.worker.workspace as _ws

                    lane = getattr(self, "_prefill_lane", None)
                    if lane is None:
                        lane = PrefillLane.create(
                            self.model_runner, self.vllm_config
                        )
                        if lane is not None:
                            self._prefill_lane = lane
                    if lane is not None:
                        manager = _ws.current_workspace_manager()
                        was_locked = manager.is_locked()
                        if was_locked:
                            _ws.unlock_workspace()
                        try:
                            lane.finish_setup()
                        finally:
                            if was_locked:
                                _ws.lock_workspace()

        from vllm.dsv41_memory import maybe_enable_expandable_after_kv

        maybe_enable_expandable_after_kv()''',
    ),
]
