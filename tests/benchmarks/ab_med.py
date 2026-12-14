import json, random, statistics, time, urllib.request

BASE = "http://localhost:5804"


def completion(prompt, max_tokens=1, timeout=600):
    body = json.dumps({
        "model": "qwen4-35b",
        "prompt": prompt,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=timeout)
    json.load(r)
    return time.time() - t0


random.seed()
times = []
for i in range(4):
    # Unique nonce per run defeats the prefix cache; 24K-token prompt.
    nonce = "".join(random.choices("abcdefghij0123456789", k=40))
    filler = "abcdefghij " * 6000
    prompt = f"summarize-{nonce}: " + filler
    dt = completion(prompt)
    times.append(dt)
    print(f"run{i}: {dt:.2f}s")
print(f"MEDIAN {statistics.median(times[1:]):.2f}s (runs 1-3)")
