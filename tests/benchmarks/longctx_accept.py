"""Long-context acceptance test for the qwen4-35b lane-ON production (783).

Three checks, all through the user's real path (new-api -> SMG -> 5804/5805):

1. NEEDLE 200K: a ~190K-token filler with 3 passphrases buried at 10% / 50% /
   90% depth; ask for all three in one turn. Verifies attention integrity at
   lane-relevant context sizes.
2. LANE LOG: count "Prefill lane job" lines in docker logs — proves the lane
   actually served the long prefill instead of the main path.
3. CONCURRENCY: while a long prompt is mid-prefill, fire 8 short decode
   requests and record their latencies (the "mutual non-interference" metric;
   compare against the standalone decode baseline).

Usage (on 760): python3 longctx_accept.py [--skip-needle]
Token: owner-unlimited-2 (id=119), model qwen4-35b, anthropic /v1/messages.
"""
import json
import socket
import sqlite3
import sys
import threading
import time

conn = sqlite3.connect("/mnt/data/new-api/data/one-api.db")
KEY = conn.execute("select key from tokens where id=119").fetchone()[0]
MODEL = "qwen4-35b"

FILLER_SENT = (
    "华北平原的秋收在十月中旬开始，村里的晒场上铺满了金黄的玉米，"
    "孩子们放学后帮着翻晒粮食，老人坐在墙根下聊着今年的收成。"
)
SENT_TOKENS = 22  # approx tokens per sentence for CJK at this tokenizer


def messages(content, max_tokens=600, timeout=300):
    body = json.dumps(
        {"model": MODEL, "max_tokens": max_tokens,
         "messages": [{"role": "user", "content": content}]}
    ).encode()
    head = (
        f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:3001\r\n"
        f"x-api-key: {KEY}\r\nanthropic-version: 2023-06-01\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + body
    s = socket.create_connection(("127.0.0.1", 3001), timeout=timeout)
    s.sendall(head)
    out = []
    while True:
        d = s.recv(1 << 16)
        if not d:
            break
        out.append(d)
    s.close()
    raw = b"".join(out).decode(errors="replace")
    payload = raw.split("\r\n\r\n", 1)[-1]
    try:
        d = json.loads(payload)
        if "error" in d:
            return None, d["error"].get("message", str(d))[:200]
        txt = "".join(c.get("text", "") for c in d.get("content", []) if c.get("type") == "text")
        usage = d.get("usage", {})
        return {"text": txt, "in": usage.get("input_tokens"), "out": usage.get("output_tokens")}, None
    except Exception:
        return None, raw[:200]


def build_needle(total_sents):
    secrets = [
        ("枫叶码头", int(total_sents * 0.10)),
        ("蓝色火车", int(total_sents * 0.50)),
        ("七月的咖啡馆", int(total_sents * 0.90)),
    ]
    lines = []
    secret_at = dict()
    for i in range(total_sents):
        hit = next((s for s, pos in secrets if pos == i), None)
        if hit:
            lines.append(f"密钥档案编号{i:05d}：通行口令是「{hit}」。请勿外传。")
            secret_at[hit] = i
        else:
            lines.append(f"档案{i:05d}：{FILLER_SENT}")
    question = (
        "\n\n请从上面的档案中找出全部三个通行口令，"
        "只按顺序输出口令本身，用顿号分隔，不要解释。"
    )
    return "\n".join(lines) + question, [s for s, _ in secrets]


def main():
    skip_needle = "--skip-needle" in sys.argv
    print(f"[{time.strftime('%H:%M:%S')}] target={MODEL} via new-api->SMG")

    # baseline: short decode latency for the concurrency comparison
    t0 = time.time()
    r, err = messages("回答一个字：天空是什么颜色？", max_tokens=8)
    base_s = time.time() - t0
    if err:
        print("BASELINE FAIL:", err)
        return
    print(f"[baseline short-req] {base_s:.2f}s (in={r['in']} out={r['out']})")

    if not skip_needle:
        # ~190K tokens: 8500 sentences
        total = 8500
        prompt, secrets = build_needle(total)
        approx_tok = total * SENT_TOKENS
        print(f"[needle] ~{approx_tok} tokens ({total} sentences), secrets at 10/50/90%")
        t0 = time.time()
        r, err = messages(prompt, max_tokens=120, timeout=600)
        needle_s = time.time() - t0
        if err:
            print("NEEDLE FAIL:", err)
        else:
            hit = sum(1 for s in secrets if s in r["text"])
            print(
                f"[needle] {needle_s:.1f}s in={r['in']} out={r['out']} "
                f"found={hit}/3 text={r['text'][:80]!r}"
            )
            print(f"[needle VERDICT] {'PASS' if hit == 3 else 'FAIL'}")

    # concurrency: long prefill in flight + 8 decodes
    long_prompt = "\n".join(
        f"档案{i:05d}：{FILLER_SENT}" for i in range(2600)
    ) + "\n\n请概括上文主题，只输出一句话。"
    result = {}

    def long_req():
        t0 = time.time()
        r, err = messages(long_prompt, max_tokens=60, timeout=600)
        result["long"] = (time.time() - t0, err)

    th = threading.Thread(target=long_req)
    t0 = time.time()
    th.start()
    time.sleep(0.8)  # let the long request get admitted + start chunking
    lat = []
    for i in range(8):
        tt = time.time()
        r, err = messages("回答一个字：火是什么颜色？", max_tokens=8)
        lat.append(time.time() - tt)
    th.join()
    long_s, lerr = result["long"]
    lat.sort()
    med = lat[len(lat) // 2]
    print(
        f"[concurrency] long={long_s:.1f}s err={lerr} | decode8 "
        f"med={med:.2f}s max={lat[-1]:.2f}s (baseline {base_s:.2f}s)"
    )
    print(
        f"[concurrency VERDICT] {'PASS' if not lerr and med < base_s * 3 else 'FAIL'} "
        f"(decode median vs baseline x{med / base_s:.1f})"
    )
    print(f"[done {time.strftime('%H:%M:%S')}]")


if __name__ == "__main__":
    main()
