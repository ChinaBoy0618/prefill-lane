"""Probe every admit outcome branch.

TL-ADMIT prints the lane_end (or main-path reason) per admission call, plus
the request's computed tokens, so a second-run hang shows whether the lane
admitted the job, deferred, or sent the request to the main path.
"""
import ast
from pathlib import Path

l = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/lane.py")
t = l.read_text()
OLD = """        self._main_path_reason = None
        self.deferred = False
        if self.unsupported_reason is not None:
            return None
        end = self.lane_end(request)
        if end - num_computed_tokens < self.min_prompt_tokens:
            return None
"""
NEW = """        self._main_path_reason = None
        self.deferred = False
        if self.unsupported_reason is not None:
            logger.info(
                "TL-ADMIT req=%s -> unsupported: %s",
                request.request_id[-8:],
                self.unsupported_reason,
            )
            return None
        end = self.lane_end(request)
        if end - num_computed_tokens < self.min_prompt_tokens:
            logger.info(
                "TL-ADMIT req=%s -> below-threshold end=%s computed=%s",
                request.request_id[-8:],
                end,
                num_computed_tokens,
            )
            return None
"""
assert t.count(OLD) == 1, "admit head anchor"
t = t.replace(OLD, NEW, 1)
OLD2 = """        if self._full():
            # Long prompts always take the lane: one waits for a lane slot
            # beside the queue (deferred), so later requests are still
            # admitted while it waits; it keeps its place for the next step.
            self.deferred = True
            return None
        return end
"""
NEW2 = """        if self._full():
            # Long prompts always take the lane: one waits for a lane slot
            # beside the queue (deferred), so later requests are still
            # admitted while it waits; it keeps its place for the next step.
            logger.info(
                "TL-ADMIT req=%s -> DEFERRED (lane busy)",
                request.request_id[-8:],
            )
            self.deferred = True
            return None
        logger.info(
            "TL-ADMIT req=%s -> LANE end=%s",
            request.request_id[-8:],
            end,
        )
        return end
"""
assert t.count(OLD2) == 1, "admit tail anchor"
t = t.replace(OLD2, NEW2, 1)
ast.parse(t)
l.write_text(t)
print("TL-ADMIT probes installed (ast OK)")
