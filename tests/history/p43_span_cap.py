# -*- coding: utf-8 -*-
"""P43.9: cap the lane span — a prompt whose lane span would exhaust the
KV pool (allocate_external_computed_blocks allocates the whole span up
front) gets the lane on its first lane_max_tokens and the main path
computes the rest chunked. Default cap 128K tokens."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        num_tokens = end - num_computed_tokens
        if num_tokens < self.min_tokens:
            return 0, False
        return num_tokens, True"""
new = """        num_tokens = end - num_computed_tokens
        if num_tokens < self.min_tokens:
            return 0, False
        # The scheduler allocates the whole span up front (delayed but
        # reserved): a span near the pool size would OOM the allocation.
        # Cap the lane's span; the main path computes the rest chunked.
        if num_tokens > self.lane_max_tokens:
            num_tokens = self.lane_max_tokens
        return num_tokens, True"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)

# define lane_max_tokens in __init__
old2 = """        # The minimum span the lane takes (fork: min_prompt_tokens; upstream:
        # two chunks).
        self.min_tokens = lane_cfg.min_prompt_tokens"""
new2 = """        # The minimum span the lane takes (fork: min_prompt_tokens; upstream:
        # two chunks).
        self.min_tokens = lane_cfg.min_prompt_tokens
        # The maximum span the lane takes in one job: the scheduler reserves
        # the whole span's blocks up front, so a span close to the KV pool
        # size would OOM allocation (P43: 374k-token needle, 'Cannot get 343
        # free blocks'). Beyond the cap the main path prefills the rest in
        # its own chunked steps.
        self.lane_max_tokens = 131072"""
n2 = src.count(old2)
if n2 != 1:
    old2 = old2.replace("\n", "\r\n")
    new2 = new2.replace("\n", "\r\n")
    n2 = src.count(old2)
assert n2 == 1, "anchor2 count: %d" % n2
src = src.replace(old2, new2)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("lane span capped at 131072 tokens")
