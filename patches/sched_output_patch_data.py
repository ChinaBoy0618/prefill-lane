# sched_output_patch_data.py
# SM80 (170HX) prefill-lane port, patch 4a/5
# SchedulerOutput carries lane_jobs (the scheduler's long-prompt handoff).
# LaneJob/LaneReport live in vllm.v1.lane.jobs, which imports NewRequestData
# from this same module — so the field type is quoted and imported lazily to
# avoid a circular import.

ANCHORS = [
    # 1) field mount after free_encoder_mm_hashes.
    (
        '''    # list of mm_hash strings associated with the encoder outputs to be
    # freed from the encoder cache.
    free_encoder_mm_hashes: list[str]''',
        '''    # list of mm_hash strings associated with the encoder outputs to be
    # freed from the encoder cache.
    free_encoder_mm_hashes: list[str]

    # Long prompts the scheduler handed to the prefill lane this step. The
    # lane-held request is NOT scheduled on the main path while its job
    # runs; its blocks were allocated on the normal path before the job
    # started. Defaults to an empty list; on the wire it stays empty unless
    # the engine enables the lane. (prefill-lane port)
    lane_jobs: object | None = None''',
    ),
]
