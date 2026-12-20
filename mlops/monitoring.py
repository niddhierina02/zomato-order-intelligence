"""In-process metrics: a counter, a gauge and a latency distribution."""
import threading
from collections import deque

import numpy as np


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        self.total_predictions = 0                 # counter
        self.total_errors = 0                      # counter
        self.recent_flags = deque(maxlen=100)      # backs the gauge
        self.latencies_ms = []                     # distribution

    def record_prediction(self, latency_ms, flagged=None):
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if flagged is not None:
                self.recent_flags.append(int(flagged))

    def record_error(self):
        with self._lock:
            self.total_errors += 1

    @property
    def flagged_share_last_100(self):              # gauge
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50": None, "p95": None, "p99": None}
        a = np.array(self.latencies_ms)
        return {f"p{q}": float(np.percentile(a, q)) for q in (50, 95, 99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100_cancel_predictions": self.flagged_share_last_100,
                "latency_ms": self.latency_percentiles()}


METRICS = Metrics()
