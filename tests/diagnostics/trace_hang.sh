#!/bin/bash
# Fire one long request then snapshot both threads 5 times at 1s intervals.
EPID=$(ps -eo pid,cmd | grep "VLLM::EngineCore" | grep -v grep | awk '{print $1}' | while read p; do
  etime=$(ps -o etimes= -p $p 2>/dev/null | tr -d ' ')
  echo "$etime $p"
done | sort -n | head -1 | awk '{print $2}')
echo "EPID=$EPID"

docker exec qwen4-lane-783-gpu4 python3 -c "
import json, urllib.request
body = json.dumps({'model':'qwen4-35b','prompt':'summarize-' + 'z'*40 + ': ' + 'abcdefghij '*6000, 'max_tokens':1}).encode()
req = urllib.request.Request('http://localhost:5804/v1/completions', data=body, headers={'Content-Type':'application/json'})
import threading
def fire():
    try: urllib.request.urlopen(req, timeout=90)
    except Exception as e: print('req', repr(e)[:40])
t = threading.Thread(target=fire); t.start()
import time; time.sleep(0.3)
print('fired')
" &
FIRER=$!

for i in 1 2 3 4 5; do
  sleep 1
  echo "===T+${i}s==="
  docker run --rm --privileged --pid=host -v /home/i/.local/bin/py-spy:/usr/local/bin/py-spy:ro --entrypoint sh ubuntu:24.04 -c "
    py-spy dump --pid $EPID 2>/dev/null | grep -A3 -E 'MainThread|prefill-lane' | head -12"
done
wait
