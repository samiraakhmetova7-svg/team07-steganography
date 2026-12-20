"""Tiny helper: run one command, print wall time and the child's own peak RSS.

It is a separate, almost empty Python process on purpose: on Linux a child's
ru_maxrss also contains the RSS its PARENT had at fork time, so measuring from a
large process (pandas, scipy loaded) would hide the real peak of small runs.
"""
import json
import os
import subprocess
import sys
import time

cmd, extra_env = json.loads(sys.argv[1]), json.loads(sys.argv[2])
env = {**os.environ, **extra_env}
t0 = time.perf_counter()
proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
_, status, ru = os.wait4(proc.pid, 0)
print(json.dumps({"seconds": time.perf_counter() - t0, "rss_mb": ru.ru_maxrss / 1024.0,
                  "code": os.waitstatus_to_exitcode(status)}))
