import json, random, statistics, threading, time, urllib.request

BASE = "http://localhost:5804"


def post(body, timeout=600):
    req = urllib.request.Request(
        BASE + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=timeout)
    json.load(r)
    return time.time() - t0


results = {"decode": [], "long": None}
done = threading.Event()


def decode_loop():
    # Continuous short decode streams: interleave 8 of them.
    lat = []
    for i in range(24):
        nonce = "".join(random.choices("abcdefghij", k=24))
        dt = post({
            "model": "qwen4-35b",
            "prompt": f"Count from one: {nonce}\nOne, two, three,",
            "max_tokens": 64,
        }, timeout=300)
        lat.append(dt)
    results["decode"] = lat
    done.set()


t = threading.Thread(target=decode_loop)
t.start()
time.sleep(1.0)  # let decode streams establish

# Long prompt arrives mid-stream (the lane should absorb its prefill).
nonce = "".join(random.choices("abcdefghij0123456789", k=40))
filler = "abcdefghij " * 6000
results["long"] = post({
    "model": "qwen4-35b",
    "prompt": f"summarize-{nonce}: " + filler,
    "max_tokens": 1,
})

done.wait(timeout=600)
t.join()
lat = results["decode"]
print(f"LONG TTFT {results['long']:.2f}s")
print(f"DECODE n={len(lat)} median={statistics.median(lat):.2f}s "
      f"p95={sorted(lat)[int(len(lat)*0.95)-1]:.2f}s max={max(lat):.2f}s")
