"""Needle round 2: capture the FULL raw response (status, finish_reason,
usage, content/reasoning) from SMG direct; compare prefix-cache behavior by
varying the secret placement run-to-run (nonce line at the top).
"""
import json
import socket
import subprocess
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


def run(total=8500, nonce=""):
    secrets = [
        ("枫叶码头", int(total * 0.1)),
        ("蓝色火车", int(total * 0.5)),
        ("七月的咖啡馆", int(total * 0.9)),
    ]
    lines = [f"校验码nonce={nonce}"] if nonce else []
    for i in range(total):
        hit = next((s for s, p in secrets if p == i), None)
        lines.append(
            f"密钥档案编号{i:05d}：通行口令是「{hit}」。请勿外传。"
            if hit
            else f"档案{i:05d}：{FILLER}"
        )
    prompt = (
        "\n".join(lines)
        + "\n\n请找出全部三个通行口令，只按顺序输出口令本身，用顿号分隔。"
    )
    body = json.dumps(
        {"model": "qwen4-35b", "max_tokens": 300,
         "messages": [{"role": "user", "content": prompt}]}
    ).encode()
    head = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:30010\r\n"
        f"Authorization: Bearer {KEY}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + body
    t0 = time.time()
    s = socket.create_connection(("127.0.0.1", 30010), timeout=600)
    s.sendall(head)
    chunks = []
    while True:
        d = s.recv(1 << 16)
        if not d:
            break
        chunks.append(d)
    s.close()
    raw = b"".join(chunks).decode(errors="replace")
    status = raw.splitlines()[0]
    payload = raw.split("\r\n\r\n", 1)[-1]
    try:
        d = json.loads(payload)
        msg = d["choices"][0]["message"]
        usage = d.get("usage", {})
        fr = d["choices"][0].get("finish_reason")
        txt = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        found = [sec for sec, _ in secrets if sec in (txt + rc)]
        print(
            f"{status.split()[1]} {time.time()-t0:.1f}s in={usage.get('prompt_tokens')} "
            f"out={usage.get('completion_tokens')} finish={fr} found={len(found)}/3 "
            f"text={txt[:60]!r}"
        )
        return found
    except Exception:
        print(status, "RAW:", payload[:300])
        return []


if __name__ == "__main__":
    print("--- run A (cold-ish, nonce A) ---")
    run(nonce="A735")
    print("--- run B (same prefix, nonce B) ---")
    run(nonce="B912")
