import json, time, urllib.request

BASE = "http://localhost:5804"

def chat(prompt, max_tokens=8, timeout=600):
    body = json.dumps({
        "model": "qwen4-35b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=timeout)
    d = json.load(r)
    return time.time() - t0, d["usage"]

# Warm (short)
dt, usage = chat("你好")
print(f"WARM {dt:.2f}s prompt={usage['prompt_tokens']}")

# Long prompt (~24K tokens Chinese text repeated to cross min_prompt_tokens=4096)
filler = ("这是一段用于测试预填充通道的中文材料。" * 2000)  # ~ long
prompt = "请逐段总结以下材料：" + filler
dt, usage = chat(prompt, max_tokens=8)
print(f"LONG {dt:.2f}s prompt={usage['prompt_tokens']}")
