# parallel_state_tp_lane_patch_data.py
# SM80 (170HX) prefill-lane port, patch 2/5
# Routes the lane thread's TP collectives through a dedicated lane
# GroupCoordinator, mirroring ReVolta's _tp_lane threading.local design.
#
# Anchors are exact strings from vllm 0.34.0rc1.dev897+g9c1d45c21
# vllm/distributed/parallel_state.py.

ANCHORS = [
    # 0) Add threading import near the top (after os import; file imports
    #    torch etc. below). We anchor on the existing weakref import block
    #    which sits after the stdlib imports.
    (
        "import weakref\n",
        "import threading\nimport weakref\n",
    ),
    # 1) Add _tp_lane thread-local + _lookup_group after _register_group.
    (
        '''def _register_group(group: "GroupCoordinator") -> None:
    _groups[group.unique_name] = weakref.ref(group)
''',
        '''def _register_group(group: "GroupCoordinator") -> None:
    _groups[group.unique_name] = weakref.ref(group)


# A thread that runs a forward concurrently with the main one (the prefill
# lane) talks to the other ranks over its own TP communicator (see
# use_tp_lane). Collectives baked into compiled graphs name the TP group, so
# the lookup by name is redirected too. (prefill-lane port, from ReVolta)
_tp_lane = threading.local()


def _lookup_group(group_name: str) -> "GroupCoordinator | None":
    lane = _tp_lane.__dict__.get("groups")
    if lane is not None and group_name in lane:
        return lane[group_name]
    ref = _groups.get(group_name)
    return ref() if ref is not None else None
''',
    ),
    # 2) Rewrite the three custom-op group lookups to go through
    #    _lookup_group (keeps the "not found" assertion like ReVolta).
    (
        '''def all_reduce(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
    assert group_name in _groups, f"Group {group_name} is not found."
    group = _groups[group_name]()
    if group is None:
        raise ValueError(f"Group {group_name} is destroyed.")
    return group._all_reduce_out_place(tensor)''',
        '''def all_reduce(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
    group = _lookup_group(group_name)
    assert group is not None, f"Group {group_name} is not found."
    return group._all_reduce_out_place(tensor)''',
    ),
    (
        '''    assert group_name in _groups, f"Group {group_name} is not found."
    group = _groups[group_name]()
    if group is None:
        raise ValueError(f"Group {group_name} is destroyed.")
    return group._reduce_scatter_out_place(tensor, dim)''',
        '''    group = _lookup_group(group_name)
    assert group is not None, f"Group {group_name} is not found."
    return group._reduce_scatter_out_place(tensor, dim)''',
    ),
    (
        '''    assert group_name in _groups, f"Group {group_name} is not found."
    group = _groups[group_name]()
    if group is None:
        raise ValueError(f"Group {group_name} is destroyed.")
    return group._all_gather_out_place(tensor, dim)''',
        '''    group = _lookup_group(group_name)
    assert group is not None, f"Group {group_name} is not found."
    return group._all_gather_out_place(tensor, dim)''',
    ),
    # 3) Route get_tp_group through the lane when the thread is in a lane
    #    (ReVolta redirects get_tp_group the same way).
    (
        '''def get_tp_group() -> GroupCoordinator:
    assert _TP is not None, "tensor model parallel group is not initialized"
    return _TP''',
        '''def get_tp_group() -> GroupCoordinator:
    lane = _tp_lane.__dict__.get("groups")
    if lane is not None and "tp" in lane:
        return lane["tp"]
    assert _TP is not None, "tensor model parallel group is not initialized"
    return _TP''',
    ),
    # 4) Add _TP_LANE globals, use_tp_lane and init_tp_lane_group right
    #    before the _ETP section (a stable landmark right after get_tp_group).
    (
        '''_ETP: GroupCoordinator | None = None
''',
        '''_TP_LANE: GroupCoordinator | None = None


@contextmanager
def use_tp_lane():
    """Route this thread's TP collectives through the lane communicator."""
    assert _TP is not None and _TP_LANE is not None, (
        "init_tp_lane_group() must run before use_tp_lane()"
    )
    groups = {_TP.unique_name: _TP_LANE}
    _tp_lane.groups = groups
    try:
        yield
    finally:
        del _tp_lane.groups


def init_tp_lane_group() -> GroupCoordinator:
    """Create the lane communicator over the same TP rank set.

    Named exactly "tp_lane" (not "tp"), so the custom all-reduce backends —
    which only engage for the group named "tp" — stay off it and the lane
    only talks NCCL, sharing no buffers with the main TP group.
    (prefill-lane port, from ReVolta; SM80: DCP lane not created — this
    fork's Qwen4 stack runs TP without a separate DCP group.)
    """
    global _TP_LANE
    if _TP_LANE is None:
        tp = get_tp_group()
        world_size = torch.distributed.get_world_size()
        group_ranks = [
            list(range(start, start + tp.world_size))
            for start in range(0, world_size, tp.world_size)
        ]
        assert tp.ranks in group_ranks, "TP must be the innermost dimension"
        _TP_LANE = init_model_parallel_group(
            group_ranks,
            get_world_group().local_rank,
            torch.distributed.get_backend(tp.device_group),
            group_name="tp_lane",
        )
    return _TP_LANE


def abort_tp_lane_collectives() -> None:
    """Abort the lane group's device communicator so a failed or stopping
    lane unblocks the other ranks' lanes too.

    With peer_copy this closes the shared staging region; the peers' waits
    time out (timeout_s). With NCCL it calls abort on the group's NCCL
    communicator, which poisons it: the group is unusable afterwards, which
    matches the fail-stop semantics (a lane job failure stops the engine).
    (prefill-lane port, from ReVolta.)
    """
    lane = _TP_LANE
    if lane is None:
        return
    dc = lane.device_communicator
    if dc is None:
        return
    pc = getattr(dc, "abort", None)
    if pc is not None:
        try:
            pc()
        except Exception:  # noqa: BLE001
            logger.exception("abort_tp_lane_collectives failed")
        return
    nccl = getattr(dc, "nccl_communicator", None)
    if nccl is not None:
        try:
            nccl.abort()
        except Exception:  # noqa: BLE001
            logger.exception("abort_tp_lane_collectives NCCL abort failed")


_ETP: GroupCoordinator | None = None
''',
    ),
]
