# connector_lane_patch_data.py
# P43 (SM80): wire the PrefillLaneConnector into the fork's connector
# framework so the lane rides the native async-KV-load path — the same
# integration upstream PR #71544 uses, which is what lets prefix caching
# stay ON (block allocation, CoW, zeroing and the block tables all stay in
# the scheduler's normal path).

ANCHORS = [
    # ---- gpu_worker.py: a second workspace lane for the prefill lane ------
    # (moved from lane_runner_patch anchor 0: the connector build path needs
    # the workspace manager to have lane 1 before the lane thread selects it)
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
    # ---- factory.py: register the connector -------------------------------
    (
        '''KVConnectorFactory.register_connector(
    "HF3FSKVConnector",
    "vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_connector",
    "HF3FSKVConnector",
)''',
        '''KVConnectorFactory.register_connector(
    "HF3FSKVConnector",
    "vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_connector",
    "HF3FSKVConnector",
)
KVConnectorFactory.register_connector(
    "PrefillLaneConnector",
    "vllm.distributed.kv_transfer.kv_connector.v1.prefill_lane_connector",
    "PrefillLaneConnector",
)''',
    ),
    # ---- kv_connector.py: agent forwards bind_model_runner ----------------
    (
        '''    def set_disabled(self, disabled: bool) -> None:
        # Ensure that layer-wise connector hooks aren't called when disabled.''',
        '''    def bind_model_runner(self, runner: Any) -> None:
        # For connectors that run the model themselves (PrefillLaneConnector).
        bind = getattr(self.kv_connector, "bind_model_runner", None)
        if bind is not None:
            bind(runner)

    def set_disabled(self, disabled: bool) -> None:
        # Ensure that layer-wise connector hooks aren't called when disabled.''',
    ),
    # ---- model_runner.py: call the agent's bind after kv_connector exists -
    (
        '''            self.kv_caches_by_layer = kv_caches_dict
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)''',
        '''            self.kv_caches_by_layer = kv_caches_dict
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)
            self.kv_connector.bind_model_runner(self)''',
    ),
    # ---- scheduler.py: partial_tail floored only when the connector does
    #      NOT order its writes after the CoW (upstream's extends_local_hits
    #      branch) ------------------------------------------------------------
    (
        '''                    if self.connector is not None:
                        # Present a block-aligned local hit to the connector so
                        # a strictly longer remote hit can supersede a local
                        # sub-block tail without racing its copy-on-write.
                        partial_tail = num_new_local_computed_tokens % self.block_size''',
        '''                    if self.connector is not None:
                        # Present a block-aligned local hit to the connector so
                        # a strictly longer remote hit can supersede a local
                        # sub-block tail without racing its copy-on-write —
                        # unless the connector orders its writes after it
                        # (the prefill lane prefills on top of the hit's
                        # state, after this step's block copies).
                        partial_tail = (
                            0
                            if getattr(self.connector, "extends_local_hits", False)
                            else num_new_local_computed_tokens % self.block_size
                        )''',
    ),
    # ---- scheduler.py: pass external_extends_local_hit to allocate_slots --
    (
        '''                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    skip_zeroing_group_ids=(''',
        '''                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    external_extends_local_hit=(
                        load_kv_async
                        and self.connector is not None
                        and getattr(self.connector, "extends_local_hits", False)
                    ),
                    skip_zeroing_group_ids=(''',
    ),
    # ---- kv_cache_manager.py: allocate_slots forwards the flag ------------
    (
        '''        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> KVCacheBlocks | None:''',
        '''        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        external_extends_local_hit: bool = False,
    ) -> KVCacheBlocks | None:''',
    ),
    (
        '''                num_external_computed_tokens=num_external_computed_tokens,
                num_tokens_main_model=num_tokens_main_model,
                skip_zeroing_group_ids=skip_zeroing_group_ids,
            )''',
        '''                num_external_computed_tokens=num_external_computed_tokens,
                num_tokens_main_model=num_tokens_main_model,
                skip_zeroing_group_ids=skip_zeroing_group_ids,
                external_extends_local_hit=external_extends_local_hit,
            )''',
    ),
    # ---- kv_cache_coordinator.py: Mamba groups keep the local hit's state
    #      when the external tokens extend it (upstream's keeps_hit_state) ---
    (
        '''        num_tokens_main_model: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:''',
        '''        num_tokens_main_model: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        external_extends_local_hit: bool = False,
    ) -> None:''',
    ),
    (
        '''        for i, manager in enumerate(self.single_type_managers):
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )''',
        '''        keeps_hit_state = [
            external_extends_local_hit and type(manager).__name__ == "MambaManager"
            for manager in self.single_type_managers
        ]
        for i, manager in enumerate(self.single_type_managers):
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                0 if keeps_hit_state[i] else num_external_computed_tokens,
            )''',
    ),
]
