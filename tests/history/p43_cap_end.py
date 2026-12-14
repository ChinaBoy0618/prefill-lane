# -*- coding: utf-8 -*-
"""P43.10: the span cap must cut the END, not the count — start is the
request's num_computed_tokens; update_state_after_alloc must use the same
capped end that get_num_new_matched_tokens advertised (a mismatch put the
lane at [242905, 373977) while the block table covered [0, 131072))."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        num_tokens = end - num_computed_tokens
        if num_tokens < self.min_tokens:
            return 0, False
        # The scheduler allocates the whole span up front (delayed but
        # reserved): a span near the pool size would OOM the allocation.
        # Cap the lane's span; the main path computes the rest chunked.
        if num_tokens > self.lane_max_tokens:
            num_tokens = self.lane_max_tokens
        return num_tokens, True"""
new = """        num_tokens = end - num_computed_tokens
        if num_tokens < self.min_tokens:
            return 0, False
        # The scheduler allocates the whole span up front (delayed but
        # reserved): a span near the pool size would OOM the allocation.
        # Cap the span by cutting the END (start stays num_computed_tokens);
        # the main path computes the rest chunked. The capped end is kept
        # for update_state_after_alloc, which must advertise the same span.
        if num_tokens > self.lane_max_tokens:
            num_tokens = self.lane_max_tokens
        self._span_end = num_computed_tokens + num_tokens
        return num_tokens, True"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)

old2 = """        if num_external_tokens == 0:
            return
        end = self._lane_end(request)
        start = end - num_external_tokens"""
new2 = """        if num_external_tokens == 0:
            return
        end = getattr(self, "_span_end", None)
        if end is None:
            end = self._lane_end(request)
        self._span_end = None
        start = end - num_external_tokens"""

n2 = src.count(old2)
if n2 != 1:
    old2 = old2.replace("\n", "\r\n")
    new2 = new2.replace("\n", "\r\n")
    n2 = src.count(old2)
assert n2 == 1, "anchor2 count: %d" % n2
src = src.replace(old2, new2)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("span cap now cuts the end; alloc uses the same span")
