"""Five-millisecond sampling of resident process memory."""
import os
import sys
import threading
from types import SimpleNamespace

class RSSMonitor:
    """Process RSS, including native CPU arrays; workers run in isolated processes."""

    def __init__(self, interval=0.005):
        self._interval = interval
        self._stop = threading.Event()

    def memory_info(self):
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class MemoryCounters(ctypes.Structure):
                pass

            fields = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] \
                + [(name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                    "PrivateUsage",
                )]
            setattr(MemoryCounters, "_fields_", fields)

            counters = MemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if not ctypes.windll.psapi.GetProcessMemoryInfo(
                    wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb):
                raise OSError("Native process-memory query failed.")
            return SimpleNamespace(rss=counters.WorkingSetSize,
                                   peak_wset=counters.PeakWorkingSetSize)
        import resource
        if sys.platform == "darwin":
            import psutil
            return SimpleNamespace(rss=psutil.Process().memory_info().rss,
                                   peak_wset=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with open("/proc/self/statm", encoding="ascii") as stream:
            residentPages = int(stream.read().split()[1])
        return SimpleNamespace(
            rss=residentPages * os.sysconf("SC_PAGE_SIZE"),
            peak_wset=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        )

    def sample(self):
        value = self.memory_info()
        self.peakBytes = max(self.peakBytes, value.rss)
        self.processPeakBytes = max(
            self.processPeakBytes, getattr(value, "peak_wset", value.rss)
        )

    def poll(self):
        while not self._stop.wait(self._interval):
            self.sample()

    def __enter__(self):
        self.baselineBytes = self.memory_info().rss
        self.peakBytes = self.baselineBytes
        self.processPeakBytes = self.baselineBytes
        self.sample()
        self._thread = threading.Thread(target=self.poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *arguments):
        self.sample()
        self._stop.set()
        self._thread.join()

    def record(self):
        return {
            "baselineRSSBytes": self.baselineBytes,
            "peakRSSBytes": self.peakBytes,
            "processLifetimePeakRSSBytes": self.processPeakBytes,
            "incrementalRSSBytes": max(0, self.peakBytes - self.baselineBytes),
            "memoryMeasure": "process RSS, 5ms sampling; native CPU arrays included",
        }
