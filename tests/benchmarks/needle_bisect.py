"""Threshold bisection: at what prompt size does lane ON corrupt attention?

Same needle design at 4 scales; secrets at 10/50/90% depth in each.
Run on 760 against 5805 with lane re-enabled. Prints per-scale verdict.
Usage: python3 /tmp/needle_bisect.py <port> [scale1 scale2 ...]
  scale = number of sentences (approx 44 tokens/sentence in this filler).
"""
import json
import socket
import subprocess
import sys
import time

out = subprocess.run(
    ["docker", "inspect", "sglang-gateway", "--format", "{{json .Config.Env}}"],
    capture_output=True, text=True,
).stdout
KEY = [l.split("=", 1)[1] for l in json.loads(out) if l.startswith("SMG_WORKER_API_KEY=")][0]

FILLER = (
    "华北平原的秋收在十月中旬开始，村里的晒场上铺满了金黄的玉米，"
    "孩子们放学后帮着翻晒粮食，老人坐在墙根下聊着今年的收成。"
)


def build(total):
    secrets = [
        ("枫叶码头", int(total * 0.1)),
        ("蓝色火车", int(total * 0.5)),
        ("七月的咖啡馆", int(total * 0.9)),
    ]
    lines = []
    for i in range(total):
        hit = next((s for s, p in secrets if p == i), None)
        lines.append(
            f"密钥档案编号{i:05d}：通行口令是「{hit}」。请勿外传。"
            if hit
            else f"档案{i:05d}：{FILLER}"
        )
    return (
        "\n".join(lines)
        + "\n\n请找出全部三个通行口令，只按顺序输出口令本身，用顿号分隔。直接回答。"
    ), [s for s, _ in secrets]


def probe(port, prompt, max_tokens=400):
    body = json.dumps(
        {
            "model": "qwen4-35b",
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    head = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Authorization: Bearer {KEY}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + body
    t0 = time.time()
    s = socket.create_connection(("127.0.0.1", port), timeout=600)
    s.sendall(head)
    chunks = []
    while True:
        d = s.recv(1 << 16)
        if not d:
            break
        chunks.append(d)
    s.close()
    raw = b"".join(chunks).decode(errors="replace")
    payload = raw.split("\r\n\r\n", 1)[-1]
    try:
        d = json.loads(payload)
        choice = d["choices"][0]
        txt = choice["message"].get("content") or ""
        rc = choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or ""
        usage = d.get("usage", {})
        found = [sec for sec in SECRETS_GLOBAL if sec in txt + rc]
        return (
            time.time() - t0,
            usage.get("prompt_tokens"),
            choice.get("finish_reason"),
            len(found),
            txt[:40],
        )
    except Exception:
        return time.time() - t0, None, "RAWERR", 0, payload[:80]


SECRETS_GLOBAL = ["枫叶码头", "蓝色火车", "七月的咖啡馆"]

if __name__ == "__main__":
    port = int(sys.argv[1])
    scales = [int(x) for x in sys.argv[2:]] or [200, 800, 1500, 3000, 6000, 8500]
    for total in scales:
        prompt, _ = build(total)
        dt, ptok, fr, nfound, head = probe(port, prompt)
        verdict = "PASS" if nfound == 3 else "FAIL"
        print(
            f"sents={total:5d} ~{ptok} tok | {dt:6.1f}s finish={fr} found={nfound}/3 "
            f"{verdict} head={head!r}",
            flush=True,
        )
