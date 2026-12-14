import json, random, statistics, threading, time, urllib.request

BASE = "http://localhost:5804"


def post(body, timeout=90):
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
    lat = []
    for i in range(24):
        nonce = "".join(random.choices("abcdefghij", k=24))
        try:
            dt = post({
                "model": "qwen4-35b",
                "prompt": f"Count from one: {nonce}\nOne, two, three,",
                "max_tokens": 64,
            }, timeout=120)
            lat.append(dt)
        except Exception as e:
            lat.append(-1)
    results["decode"] = lat
    done.set()


t = threading.Thread(target=decode_loop)
t.start()
time.sleep(1.0)

nonce = "".join(random.choices("abcdefghij0123456789", k=40))
filler = "abcdefghij " * 6000
try:
    results["long"] = post({
        "model": "qwen4-35b",
        "prompt": f"summarize-{nonce}: " + filler,
        "max_tokens": 1,
    })
except Exception as e:
    results["long"] = repr(e)[:60]

done.wait(timeout=300)
t.join()
lat = results["decode"]
ok = [x for x in lat if x > 0]
print(f"LONG {results['long']}")
print(f"DECODE ok={len(ok)}/24 median={statistics.median(ok) if ok else 0:.2f}s max={max(ok) if ok else 0:.2f}s")
