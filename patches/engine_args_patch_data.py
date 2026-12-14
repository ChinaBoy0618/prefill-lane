# engine_args_patch_data.py
# SM80 (170HX) prefill-lane port, patch 6/6
# Registers --prefill-lane-config on EngineArgs and passes it into
# VllmConfig, mirroring how kv-transfer-config is wired.

ANCHORS = [
    # 1) import PrefillLaneConfig in arg_utils's from-vllm.config block
    #    (alphabetical: after ObservabilityConfig, before OffloadConfig).
    (
        "    ObservabilityConfig,\n    OffloadConfig,\n",
        "    ObservabilityConfig,\n    OffloadConfig,\n    PrefillLaneConfig,\n",
    ),
    # 2) EngineArgs field (next to kv_transfer_config).
    (
        '''    kv_transfer_config: KVTransferConfig | None = None
    kv_events_config: KVEventsConfig | None = None''',
        '''    kv_transfer_config: KVTransferConfig | None = None
    kv_events_config: KVEventsConfig | None = None

    prefill_lane_config: PrefillLaneConfig = get_field(
        VllmConfig, "prefill_lane_config"
    )
    """Configuration for the same-GPU prefill lane (SM80 port)."""''',
    ),
    # 3) CLI registration (after --kv-transfer-config).
    (
        '''        vllm_group.add_argument(
            "--kv-transfer-config", **vllm_kwargs["kv_transfer_config"]
        )''',
        '''        vllm_group.add_argument(
            "--kv-transfer-config", **vllm_kwargs["kv_transfer_config"]
        )
        vllm_kwargs["prefill_lane_config"]["type"] = optional_type(json.loads)
        vllm_group.add_argument(
            "--prefill-lane-config", **vllm_kwargs["prefill_lane_config"]
        )''',
    ),
    # 4) VllmConfig construction (after kv_transfer_config=...).
    (
        '''            kv_transfer_config=self.kv_transfer_config,
            kv_events_config=self.kv_events_config,''',
        '''            kv_transfer_config=self.kv_transfer_config,
            kv_events_config=self.kv_events_config,
            prefill_lane_config=self.prefill_lane_config,''',
    ),
]
