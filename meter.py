"""Processor package energy from Windows' built-in RAPL counter (no driver, no administrator rights)."""
import ctypes
import time
from ctypes import wintypes

COUNTER = r"\Energy Meter(RAPL_Package0_PKG)\Energy"


class _Raw(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("stamp", wintypes.FILETIME), ("first", ctypes.c_longlong),
                ("second", ctypes.c_longlong), ("multi", wintypes.DWORD)]


class Meter:
    """joules() is cumulative; subtract two readings. The counter counts picowatt-hours."""

    def __init__(self):
        self.pdh, self.q, self.c = ctypes.WinDLL("pdh"), ctypes.c_void_p(), ctypes.c_void_p()
        self._ok(self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.q)))
        self._ok(self.pdh.PdhAddEnglishCounterW(self.q, COUNTER, None, ctypes.byref(self.c)))

    @staticmethod
    def _ok(code):
        if code:
            raise OSError(f"performance counter error {code & 0xffffffff:#x}")

    def joules(self):
        raw = _Raw()
        self._ok(self.pdh.PdhCollectQueryData(self.q))
        self._ok(self.pdh.PdhGetRawCounterValue(self.c, None, ctypes.byref(raw)))
        return raw.first * 1e-12 * 3600

    def watts(self, seconds):
        a, t = self.joules(), time.perf_counter()
        time.sleep(seconds)
        return (self.joules() - a) / (time.perf_counter() - t)


if __name__ == "__main__":
    m = Meter()
    print("package watts over 3 s:", round(m.watts(3), 2))
