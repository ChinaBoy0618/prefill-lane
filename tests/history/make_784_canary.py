#!/usr/bin/env python3
"""Create the 784 connector-mode canary script from the gpu5 cutover script:
image -> 784, lane ON, + kv-transfer PrefillLaneConnector, pc stays ON."""
src = "/tmp/lane-staging/cutover-gpu5-prefill-lane-783.sh"
dst = "/tmp/lane-staging/start_784_gpu5.sh"
s = open(src).read()
s = s.replace("localhost/vllm-sm80-prefill-lane:783", "localhost/vllm-sm80-prefill-lane:784")
s = s.replace('"enabled": false', '"enabled": true')
# add the kv-transfer connector right before the lane config flag
i = s.find("--prefill-lane-config")
assert i != -1
s = s[:i] + '--kv-transfer-config \'{"kv_connector":"PrefillLaneConnector","kv_role":"kv_both"}\' \\\n  ' + s[i:]
open(dst, "w").write(s)
ok = ('PrefillLaneConnector' in s and '"enabled": true' in s
      and 'no-enable-prefix-caching' not in s)
print("784 canary script ok:", ok)
