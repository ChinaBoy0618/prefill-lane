#!/usr/bin/env python3
"""Create the no-prefix-cache variant of the P42 canary start script.
Tests the missing arm: P42 + lane ON + --no-prefix-cache, multi-chunk."""
src = "/tmp/lane-staging/start_p42_gpu5.sh"
dst = "/tmp/lane-staging/start_p42_nopc.sh"
s = open(src).read()
assert '"enabled": true' in s, "lane must be ON in base script"
i = s.find("--disable-custom-all-reduce")
assert i != -1
# Insert --no-prefix-cache right before --disable-custom-all-reduce.
s2 = s[:i] + "--no-prefix-cache \\\n  " + s[i:]
open(dst, "w").write(s2)
print("nopc ok:", "--no-prefix-cache" in s2 and '"enabled": true' in s2)
