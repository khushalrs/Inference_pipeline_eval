"""Log GPU temperature, clocks and power in a separate process while a run is timed."""

import subprocess
import sys
import time
from pathlib import Path

COLUMNS = ('time', 'temperature_c', 'clock_mhz', 'memory_clock_mhz', 'power_w', 'use_percent', 'memory_mb', 'slowdown')
POWER_LIMIT = 0x4
OVERHEATING = 0x20 | 0x40  # software and hardware thermal slowdown


def log_forever(path: str, interval: float = 0.5) -> None:
    """Write one row every `interval` seconds until this process is stopped."""
    import pynvml as nvml

    nvml.nvmlInit()
    gpu = nvml.nvmlDeviceGetHandleByIndex(0)
    with open(path, 'w', buffering=1) as log:  # line buffered, so stopping loses nothing
        log.write(','.join(COLUMNS) + '\n')
        while True:
            row = (
                round(time.time(), 2),
                nvml.nvmlDeviceGetTemperature(gpu, nvml.NVML_TEMPERATURE_GPU),
                nvml.nvmlDeviceGetClockInfo(gpu, nvml.NVML_CLOCK_SM),
                nvml.nvmlDeviceGetClockInfo(gpu, nvml.NVML_CLOCK_MEM),
                nvml.nvmlDeviceGetPowerUsage(gpu) / 1000,
                nvml.nvmlDeviceGetUtilizationRates(gpu).gpu,
                round(nvml.nvmlDeviceGetMemoryInfo(gpu).used / 1e6),
                nvml.nvmlDeviceGetCurrentClocksThrottleReasons(gpu),
            )
            log.write(','.join(map(str, row)) + '\n')
            time.sleep(interval)


class GPUMonitor:
    """Runs the logger while the block runs. Leaves no file on a machine without an NVIDIA GPU."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self._process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), str(self.path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        # Wait for the first row, so starting the logger does not disturb the timing.
        deadline = time.monotonic() + 15
        while self._process.poll() is None and time.monotonic() < deadline:
            if self.path.exists() and self.path.read_text().count('\n') >= 2:
                break
            time.sleep(0.05)
        return self

    def __exit__(self, *args):
        self._process.terminate()
        self._process.wait()

    def summary(self) -> dict:
        return summarize_log(self.path) if self.path.exists() else {}


def summarize_log(path) -> dict:
    import pandas as pd

    log = pd.read_csv(path, on_bad_lines='skip').dropna()  # drops a last line cut off by stopping
    if log.empty:
        return {}
    reasons = log['slowdown'].astype(int)
    return {
        'samples': len(log),
        'temperature_max_c': float(log['temperature_c'].max()),
        'clock_median_mhz': float(log['clock_mhz'].median()),
        'clock_min_mhz': float(log['clock_mhz'].min()),
        'power_median_w': float(log['power_w'].median()),
        'power_limited_share': round(float((reasons & POWER_LIMIT > 0).mean()), 3),
        'overheating_share': round(float((reasons & OVERHEATING > 0).mean()), 3),
    }


if __name__ == '__main__':
    log_forever(sys.argv[1])
