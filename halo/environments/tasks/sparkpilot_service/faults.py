"""Runtime fault injection into one running Spark app (local-cluster mode), for grid.FAULTS.

Runs as a thread in the runner's child process (the driver), from the job's start until it ends:
  kill_executors      SIGKILL each executor JVM of the app once it has been up 2.5 s (so it is running
                      tasks), checked every 0.25 s for 90 s. Spark sees exit code 137, like an OS OOM
                      kill, and fails the running tasks; once one task fails 4 times the job aborts.
  lose_shuffle_files  delete the app's shuffle output files: every 1 s, 30 times. Readers then hit
                      FetchFailed and Spark recomputes the map stage.

  python runner.py run --job agg_skew --config '{"spark.executor.memory":"2g"}' --fault kill_executors
"""

import contextlib
import glob
import os
import signal
import subprocess
import threading
import time

# fault -> (first delay s, interval s, times)
SCHEDULE = {"kill_executors": (0.0, 0.25, 360), "lose_shuffle_files": (1.0, 1.0, 30)}
EXECUTOR_LIFETIME_S = 2.5


def _executor_pids(app_id):
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
    return [
        int(line.split(None, 1)[0])
        for line in out.splitlines()
        if "CoarseGrainedExecutorBackend" in line and app_id in line
    ]


class FaultInjector(threading.Thread):
    """Start before the job's action, stop() after it; `log` lists what was done (into the record)."""

    def __init__(self, fault, app_id, local_dir):
        super().__init__(daemon=True)
        if fault not in SCHEDULE:
            raise ValueError(f"unknown fault {fault!r}; one of {sorted(SCHEDULE)}")
        self.fault, self.app_id, self.local_dir = fault, app_id, local_dir
        self.log = []
        self._first_seen = {}  # executor pid -> when the injector first saw it
        self._stop_event = threading.Event()
        self._t0 = time.perf_counter()

    def _inject(self):
        if self.fault == "kill_executors":
            now = time.perf_counter()
            pids = [
                p
                for p in _executor_pids(self.app_id)
                if now - self._first_seen.setdefault(p, now) >= EXECUTOR_LIFETIME_S
            ]
            for pid in pids:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            return {"killed_executors": len(pids)} if pids else None
        files = glob.glob(os.path.join(self.local_dir, "**", "shuffle_*.data"), recursive=True)
        for f in files:
            with contextlib.suppress(OSError):
                os.remove(f)
        return {"deleted_shuffle_files": len(files)}

    def run(self):
        delay, every, times = SCHEDULE[self.fault]
        if self._stop_event.wait(delay):
            return
        for _ in range(times):
            done = self._inject()
            if done:
                self.log.append({"t_s": round(time.perf_counter() - self._t0, 2), **done})
            if self._stop_event.wait(every):
                return

    def stop(self):
        self._stop_event.set()
        self.join(timeout=10)
