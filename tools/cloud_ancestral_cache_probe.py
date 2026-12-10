"""Linux-compatible isolated CacheProbe; original class extracted unchanged from
system_monitor.py blob 7deec130091d3fe8c62375e32472326887159f42. No Windows, screen, audio or input monitors."""
import threading
import time
import logging
import numpy as np
logger=logging.getLogger("JANUS")
class CacheProbe:
    def __init__(self, interval=60.0, size_mb=50):
        self.interval = interval
        self.size_mb = size_mb
        self.running = True
        self.baseline = None
        self.current_ratio = 1.0
        self.current_elapsed = 0.0
        self.lock = threading.Lock()
        self._thread = threading.Thread(target=self._probe_loop, daemon=True)
        self._thread.start()
        logger.info(f"📦 CacheProbe запущен. Размер: {self.size_mb} MB")

    def _measure_cache(self):
        try:
            arr_size = (self.size_mb * 1024 * 1024) // 4
            arr = np.random.randint(0, 255, arr_size, dtype=np.int32)
            start = time.perf_counter()
            total = 0
            stride = 16
            for i in range(0, len(arr), stride):
                total += arr[i]
            elapsed = time.perf_counter() - start
            return elapsed, total
        except Exception:
            return -1.0, 0

    def _calibrate(self):
        times = []
        for _ in range(5):
            elapsed, _ = self._measure_cache()
            if elapsed > 0:
                times.append(elapsed)
            time.sleep(0.1)
        if len(times) >= 3:
            times.remove(max(times))
            times.remove(min(times))
            self.baseline = np.median(times)
            logger.info(f"✅ Baseline кэша установлен: {self.baseline:.4f} сек")
        else:
            self.baseline = 0.01

    def _probe_loop(self):
        self._calibrate()
        while self.running:
            elapsed, _ = self._measure_cache()
            if elapsed > 0 and self.baseline and self.baseline > 0:
                ratio = elapsed / self.baseline
                with self.lock:
                    self.current_elapsed = elapsed
                    self.current_ratio = ratio
            time.sleep(self.interval)

    def get_metrics(self):
        with self.lock:
            return {
                'elapsed': self.current_elapsed,
                'ratio': self.current_ratio,
                'baseline': self.baseline
            }

    def stop(self):
        self.running = False

