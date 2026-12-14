# config_lane_patch_data.py
# SM80 (170HX) prefill-lane port, patch 3/5
# Wires PrefillLaneConfig into the config package and VllmConfig, mirroring
# ReVolta's vllm/config/{__init__,vllm}.py integration.
#
# Anchors are exact strings from vllm 0.34.0rc1.dev897+g9c1d45c21.

ANCHORS = [
    # config/__init__.py: import (after ec_transfer import, alphabetical-ish
    # block; we anchor on the fault_tolerance import which follows).
    (
        "from vllm.config.fault_tolerance import FaultToleranceConfig\n",
        "from vllm.config.fault_tolerance import FaultToleranceConfig\nfrom vllm.config.lane import PrefillLaneConfig\n",
    ),
    # config/__init__.py: __all__ entry (next to FaultToleranceConfig).
    (
        '    "FaultToleranceConfig",\n',
        '    "FaultToleranceConfig",\n    "PrefillLaneConfig",\n',
    ),
    # config/vllm.py: import (the file uses relative imports).
    (
        "from .kv_transfer import KVCacheAccess, KVTransferConfig, hisparse_host_pool_gib\n",
        "from .kv_transfer import KVCacheAccess, KVTransferConfig, hisparse_host_pool_gib\nfrom .lane import PrefillLaneConfig\n",
    ),
    # config/vllm.py: field mount next to kv_transfer_config.
    (
        '''    kv_transfer_config: KVTransferConfig | None = None
    """The configurations for distributed KV cache transfer."""''',
        '''    kv_transfer_config: KVTransferConfig | None = None
    """The configurations for distributed KV cache transfer."""
    prefill_lane_config: PrefillLaneConfig = Field(default_factory=PrefillLaneConfig)
    """Configuration for the same-GPU prefill lane (SM80 port)."""
''',
    ),
]
