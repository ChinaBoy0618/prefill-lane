#!/usr/bin/env python3
"""Cold-start needle matrix: each scale uses a DIFFERENT secret set and
offset so no prefix is shared with any earlier request (no prefix-cache
hits at all). One container run, four cold lane jobs.
Usage: python3 /tmp/needle_cold_matrix.py <port> [scales...]
  default scales: 200 500 800 1500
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
# A distinct filler per scale so texts never share a sentence.
FILLERS = [
    "华北平原的秋收在十月中旬开始，村里的晒场上铺满了金黄的玉米，"
    "孩子们放学后帮着翻晒粮食，老人坐在墙根下聊着今年的收成。",
    "岭南的荔枝在六月熟透，山道上的挑夫天不亮就动身，竹篓里码着"
    "还带露水的果串，汗水顺着草帽带子滴进泥土。",
    "东海的渔船在凌晨四点出海，灯塔的光扫过防波堤，卖早市的妇人"
    "把带鱼和海蜇摆上木案，讨价声混着潮水的气味。",
    "塞北的驼队在黄昏抵达驿站，沙粒从驼峰间的皮袋里漏出，脚夫们"
    "围着火堆烤馕，远处的烽燧一点一点暗下去。",
]


def build(total, variant):
    fill = FILLERS[variant % len(FILLERS)]
    secrets = [
        (f"铜锣渡口{variant}", int(total * 0.1)),
        (f"银线风筝{variant}", int(total * 0.5)),
        (f"雾中灯塔{variant}", int(total * 0.9)),
    ]
    lines = []
    for i in range(total):
        hit = next((s for s, p in secrets if p == i), None)
        lines.append(
            f"密钥档案编号{i:05d}：通行口令是「{hit}」。请勿外传。"
            if hit
            else f"档案{i:05d}：{fill}"
        )
    return (
        "\n".join(lines)
        + "\n\n请找出全部三个通行口令，只按顺序输出口令本身，用顿号分隔。直接回答。"
    ), [s for s, _ in secrets]


def probe(port, prompt, max_tokens=500):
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
        return (
            time.time() - t0,
            usage.get("prompt_tokens"),
            choice.get("finish_reason"),
            txt + rc,
            txt[:40],
        )
    except Exception:
        return time.time() - t0, None, "RAWERR", "", payload[:80]


if __name__ == "__main__":
    port = int(sys.argv[1])
    scales = [int(x) for x in sys.argv[2:]] or [200, 500, 800, 1500]
    for v, total in enumerate(scales):
        secrets = [f"铜锣渡口{v}", f"银线风筝{v}", f"雾中灯塔{v}"]
        prompt, _ = build(total, v)
        dt, ptok, fr, alltext, head = probe(port, prompt)
        nfound = sum(1 for sec in secrets if sec in alltext)
        verdict = "PASS" if nfound == 3 else "FAIL"
        print(
            f"v{v} sents={total:5d} ~{ptok} tok | {dt:6.1f}s finish={fr} "
            f"found={nfound}/3 {verdict} head={head!r}",
            flush=True,
        )
