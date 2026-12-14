"""Needle round 3: disable thinking (chat_template_kwargs), max_tokens 800,
print every response field. Run on 760.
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
SECRETS = [("枫叶码头", 850), ("蓝色火车", 4250), ("七月的咖啡馆", 7650)]

lines = []
for i in range(8500):
    hit = next((s for s, p in SECRETS if p == i), None)
    lines.append(
        f"密钥档案编号{i:05d}：通行口令是「{hit}」。请勿外传。"
        if hit
        else f"档案{i:05d}：{FILLER}"
    )
prompt = (
    "\n".join(lines)
    + "\n\n请找出全部三个通行口令，只按顺序输出口令本身，用顿号分隔。直接回答，不要思考。"
)

body = json.dumps(
    {
        "model": "qwen4-35b",
        "max_tokens": 800,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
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
payload = raw.split("\r\n\r\n", 1)[-1]
try:
    d = json.loads(payload)
    choice = d["choices"][0]
    msg = choice["message"]
    usage = d.get("usage", {})
    ctd = usage.get("completion_tokens_details", {}) or {}
    print(
        f"{time.time()-t0:.1f}s finish={choice.get('finish_reason')} "
        f"out={usage.get('completion_tokens')} reasoning_tok={ctd.get('reasoning_tokens')}"
    )
    txt = msg.get("content") or ""
    rc = msg.get("reasoning") or msg.get("reasoning_content") or ""
    print("content:", repr(txt[:300]))
    print("reasoning head:", repr(rc[:200]))
    found = [sec for sec, _ in SECRETS if sec in txt + rc]
    print("found:", len(found), found)
    print("VERDICT", "PASS" if len(found) == 3 else "FAIL")
except Exception as e:
    print("ERR", e, payload[:400])
