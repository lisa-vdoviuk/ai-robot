"""CPU utilization, firmware flags and optional UPS telemetry."""

from pathlib import Path
import time


class CpuMeter:
    def __init__(self):
        self.previous = None

    def sample(self, line=None):
        v = [
            int(x)
            for x in (line or Path("/proc/stat").read_text().splitlines()[0]).split()[
                1:9
            ]
        ]
        total, idle = sum(v), v[3] + v[4]
        old, self.previous = self.previous, (total, idle)
        if old is None or total <= old[0]:
            return None
        return round(
            max(0, min(100, 100 * (1 - (idle - old[1]) / (total - old[0])))), 1
        )


def read_battery(bus_factory=None):
    if bus_factory is None:
        try:
            from smbus2 import SMBus
        except ImportError:
            from smbus import SMBus
        bus_factory = SMBus
    bus = bus_factory(1)
    try:
        if bus.read_byte_data(0x2D, 0) != 0x0A:
            raise ValueError("UPS HAT E ID mismatch")
        if not bus.read_byte_data(0x2D, 3) & 2:
            raise ValueError("UPS gauge communication error")
        d = bus.read_i2c_block_data(0x2D, 0x20, 6)
        if len(d) != 6:
            raise ValueError("Incomplete UPS data")
        voltage = (d[0] | d[1] << 8) / 1000
        current = d[2] | d[3] << 8
        if current & 0x8000:
            current -= 65536
        percent = d[4] | d[5] << 8
        if not 0 <= percent <= 100 or not 0 < voltage < 25:
            raise ValueError("Invalid UPS reading")
        return dict(
            available=True,
            percent=percent,
            voltage=voltage,
            current_ma=current,
            charging=bool(bus.read_byte_data(0x2D, 2) & 0x80),
            updated=time.monotonic(),
            error="",
        )
    finally:
        bus.close()


def power_status(raw):
    try:
        flags = int(raw, 16)
    except (ValueError, TypeError):
        return "Unavailable"
    labels = [
        text
        for bit, text in [
            (1, "Undervoltage now"),
            (2, "CPU frequency capped"),
            (4, "Throttled now"),
            (8, "Temperature limit active"),
        ]
        if flags & bit
    ]
    return (
        " / ".join(labels)
        if labels
        else "Past power / throttling event"
        if flags & 0xF0000
        else "OK"
    )
