"""Probe inside LaneRuntime: queue item flow.

TL-RT-PUT   submit enqueued a job
TL-RT-GET   _serve_jobs pulled an item
TL-RT-TAKE  _take filed the job (jobs length)
TL-RT-STEP  _step begins; waits on ready / creates generator
TL-RT-END   _end called (finished or error repr)
"""
import ast
from pathlib import Path

r = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/lane/runtime.py")
t = r.read_text()

OLD1 = """        with self._cond:
            self._num_pending += 1
        self._queue.put(("job", job_id, run, ready))
"""
NEW1 = """        with self._cond:
            self._num_pending += 1
        print(f"TL-RT-PUT job={job_id}", flush=True)
        self._queue.put(("job", job_id, run, ready))
"""
assert t.count(OLD1) == 1, "put anchor"
t = t.replace(OLD1, NEW1, 1)

OLD2 = """                try:
                    item = self._queue.get(block=not jobs)
                except queue.Empty:
                    pass
"""
NEW2 = """                try:
                    item = self._queue.get(block=not jobs)
                    print(f"TL-RT-GET item={item[0]}", flush=True)
                except queue.Empty:
                    pass
"""
assert t.count(OLD2) == 1, "get anchor"
t = t.replace(OLD2, NEW2, 1)

OLD3 = """        else:
            _, job_id, run, ready = item
            jobs.append(_Job(job_id, run, ready))
            self._received = job_id
"""
NEW3 = """        else:
            _, job_id, run, ready = item
            jobs.append(_Job(job_id, run, ready))
            self._received = job_id
            print(f"TL-RT-TAKE job={job_id} njobs={len(jobs)}", flush=True)
"""
assert t.count(OLD3) == 1, "take anchor"
t = t.replace(OLD3, NEW3, 1)

OLD4 = """        job = jobs.popleft()
        error = None
        try:
            if job.steps is None:
                if self.stream is not None:
                    self.stream.wait_event(job.ready)
                job.steps = job.run()
"""
NEW4 = """        job = jobs.popleft()
        print(f"TL-RT-STEP job={job.job_id}", flush=True)
        error = None
        try:
            if job.steps is None:
                if self.stream is not None:
                    self.stream.wait_event(job.ready)
                    print(
                        f"TL-RT-READY job={job.job_id} wait done",
                        flush=True,
                    )
                job.steps = job.run()
"""
assert t.count(OLD4) == 1, "step anchor"
t = t.replace(OLD4, NEW4, 1)

OLD5 = """        if error is not None:
            if job.steps is not None:
"""
NEW5 = """        print(
            f"TL-RT-END job={job.job_id if hasattr(job, 'job_id') else '?'} "
            f"err={type(error).__name__ if error else None}",
            flush=True,
        )
        if error is not None:
            if job.steps is not None:
"""
assert t.count(OLD5) == 1, "end anchor"
t = t.replace(OLD5, NEW5, 1)
ast.parse(t)
r.write_text(t)
print("runtime probes installed (ast OK)")
