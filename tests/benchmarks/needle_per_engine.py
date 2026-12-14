"""Needle round 4: same 8500-sentence prompt directly against each engine
port (5804 / 5805) with SMG_WORKER_API_KEY, thinking disabled.
Determines whether the long-context degeneration is per-card or global.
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
SECRETS = [("枫叶码头", 850), ("蓝色火车", 4250), ("七月的咖啡馆", 7650)]


def build(total=8500):
    lines = []
    for i in range(total):
        hit = next((s for s, p in SECRETS if p == i), None)
        lines.append(
            f"密钥档案编号{i:05d}：通行口令是「{hit}」。请勿外传。"
            if hit
            else f"档案{i:05d}：{FILLER}"
        )
    return (
        "\n".join(lines)
        + "\n\n请找出全部三个通行口令，只按顺序输出口令本身，用顿号分隔。直接回答，不要思考。"
    )


def probe(port, prompt, max_tokens=800):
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
        usage = d.get("usage", {})
        found = [sec for sec, _ in SECRETS if sec in txt]
        return (
            f"{time.time()-t0:.1f}s in={usage.get('prompt_tokens')} "
            f"finish={choice.get('finish_reason')} found={len(found)}/3 "
            f"head={txt[:60]!r}"
        )
    except Exception:
        return f"RAWERR {payload[:200]}"


if __name__ == "__main__":
    prompt = build()
    for port in [int(p) for p in sys.argv[1:]] or [5804, 5805]:
        print(f"port {port}: {probe(port, prompt)}")
