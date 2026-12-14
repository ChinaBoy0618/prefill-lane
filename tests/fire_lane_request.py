import json
import random
import time
import urllib.request

filler = "".join(random.choices("abcdefghij ", k=60000))
prompt = "请逐段总结以下材料:" + filler
t0 = time.time()
body = json.dumps(
    {
        "model": "qwen4-35b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
    }
).encode()
req = urllib.request.Request(
    "http://localhost:5804/v1/chat/completions",
    data=body,
    headers={"Content-Type": "application/json"},
)
r = urllib.request.urlopen(req, timeout=600)
d = json.load(r)
print(
    "LONG OK",
    d["usage"]["prompt_tokens"],
    "prompt tokens, %.1f s" % (time.time() - t0),
    "cached:",
    d["usage"]["prompt_tokens_details"]["cached_tokens"],
)
