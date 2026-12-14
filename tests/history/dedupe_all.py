"""Remove duplicated patched blocks that double-apply created.
Targets: request.py enum member, scheduler import block, gpu_worker import,
sched/output lane_jobs field, outputs lane_report field, config mounts,
arg_utils field/cli/ctor."""
from pathlib import Path

BASE = "/usr/local/lib/python3.12/dist-packages/vllm/"


def dedupe(rel, snippet, label):
    p = Path(BASE + rel)
    t = p.read_text()
    first = t.find(snippet)
    if first == -1:
        print("MISSING:", label)
        return
    second = t.find(snippet, first + 1)
    if second == -1:
        print("single:", label)
        return
    t = t[:second] + t[second + len(snippet):]
    p.write_text(t)
    print("deduped:", label)


dedupe("v1/request.py", "    WAITING_FOR_LANE = enum.auto()\n", "request enum")
dedupe(
    "v1/core/sched/scheduler.py",
    "from vllm.v1.core.sched.lane import (\n    LANE_WAIT,\n    PrefillLaneScheduler,\n    lane_block_ids,\n)\n",
    "scheduler import",
)
dedupe(
    "v1/worker/gpu_worker.py",
    "from vllm.v1.lane.prefill import PrefillLane\n",
    "gpu_worker import",
)
dedupe(
    "v1/core/sched/output.py",
    "    lane_jobs: object | None = None\n",
    "sched output field",
)
dedupe(
    "v1/outputs.py",
    "    lane_report: object | None = None\n",
    "outputs field",
)
dedupe(
    "config/vllm.py",
    "    prefill_lane_config: PrefillLaneConfig = Field(default_factory=PrefillLaneConfig)\n",
    "vllm.py field",
)
dedupe(
    "config/__init__.py",
    "from vllm.config.lane import PrefillLaneConfig\n",
    "config import",
)
dedupe(
    "config/__init__.py",
    "    \"PrefillLaneConfig\",\n",
    "config export",
)
dedupe(
    "engine/arg_utils.py",
    "    prefill_lane_config: PrefillLaneConfig = get_field(\n        VllmConfig, \"prefill_lane_config\"\n    )\n",
    "arg field",
)
dedupe(
    "engine/arg_utils.py",
    "            prefill_lane_config=self.prefill_lane_config,\n",
    "arg ctor",
)
dedupe(
    "engine/arg_utils.py",
    "        vllm_kwargs[\"prefill_lane_config\"][\"type\"] = optional_type(json.loads)\n        vllm_group.add_argument(\n            \"--prefill-lane-config\", **vllm_kwargs[\"prefill_lane_config\"]\n        )\n",
    "arg cli",
)
dedupe(
    "models/qwen4_exp/nvidia/ngram_embedding.py",
    "    def _staging(self):\n",
    "ngram staging",
)


def dedupe_block(rel, start_marker, end_marker, label):
    """Remove the SECOND copy of a contiguous block marked by two exact
    lines (block spans [start_marker .. end_marker) in file order).
    Used for hook blocks that simple line-snippet dedupe cannot cover."""
    p = Path(BASE + rel)
    lines = p.read_text().split(chr(10))
    starts = [i for i, ln in enumerate(lines) if ln == start_marker]
    if len(starts) != 2:
        print(f"block single/missing ({len(starts)}):", label)
        return
    a, b = starts
    ends_a = next(
        (i for i in range(a, len(lines)) if lines[i] == end_marker), None
    )
    ends_b = next(
        (i for i in range(b, len(lines)) if lines[i] == end_marker), None
    )
    if ends_a is None or ends_b is None:
        print("block end-marker missing:", label)
        return
    if ends_a != ends_b - (b - a) - 0 and (ends_b - b) != (ends_a - a):
        print("block spans differ; refusing:", label)
        return
    del lines[b:ends_b]
    p.write_text(chr(10).join(lines))
    print("block deduped:", label)


# Phase-3 bring-up: the phase-1/2 patch set left doubled hook definitions
# that shadow the newer ones (Python later-def-wins). The second (older)
# copy must go.
dedupe_block(
    "v1/core/sched/scheduler.py",
    "                # Prefill lane admission (SM80 port): a plain-WAITING request",
    "                encoder_inputs_to_schedule = None",
    "scheduler admit block",
)
dedupe_block(
    "v1/core/sched/scheduler.py",
    "                if lane_end is not None:",
    "                request = request_queue.pop_request()",
    "scheduler issue block",
)
dedupe_block(
    "v1/worker/gpu_worker.py",
    "    def _prefill_lane_submit(self, scheduler_output: \"SchedulerOutput\") -> None:",
    "    def take_draft_token_ids(",
    "gpu_worker submit/poll pair",
)
