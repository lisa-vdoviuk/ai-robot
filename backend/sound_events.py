"""Experimental impact detector. DSP only: no semantic AI classification.

48 kHz PCM16 mono, fixed 20 ms frames; bounded metadata history, no audio stored.
All durations use captured sample counts, independent of HTTP polling.
"""

from collections import deque
from datetime import datetime, timezone
import math
import numpy as np


class SoundEvents:
    def __init__(self):
        self.margin = 12.0
        self.events = deque(maxlen=200)
        self.total_events = 0
        self.reset()

    def reset(self):
        # Recalibration preserves the session's event log.
        self.pending = b""
        self.calibration = []
        self.background = deque(maxlen=500)
        self.ready = False
        self.noise = -80.0
        self.level = -100.0
        self.previous = -100.0
        self.elapsed = 0.0
        self.last_impact = -10.0
        self.impacts = deque(maxlen=3)
        self.candidate = None
        self.suppressed = False
        self.hold = 0

    def feed(self, pcm, suppressed=False):
        if suppressed:
            self.pending = b""
            self.candidate = None
            self.impacts.clear()
            self.hold = 25  # 500 ms after playback / motors stop
            self.suppressed = True
            if not self.ready:
                self.calibration.clear()
            return
        self.pending += pcm
        while len(self.pending) >= 1920:
            frame, self.pending = self.pending[:1920], self.pending[1920:]
            x = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
            x -= x.mean()
            rms = float(np.sqrt(np.mean(x * x)))
            self.level = 20 * math.log10(max(rms, 1e-5))
            self.elapsed += 0.02
            if self.hold:
                self.hold -= 1
                self.previous = self.level
                continue
            self.suppressed = False
            if not self.ready:
                self.calibration.append(self.level)
                if len(self.calibration) >= 600:
                    self.noise = float(np.percentile(self.calibration, 50))
                    self.background.extend(self.calibration[-500:])
                    self.ready = True
                self.previous = self.level
                continue
            excess = self.level - self.noise
            rise = self.level - self.previous
            crest = 20 * math.log10(
                max(float(np.max(np.abs(x))), 1e-5) / max(rms, 1e-5)
            )
            if self.candidate is None:
                if (
                    excess >= self.margin
                    and rise >= 6
                    and crest >= 5
                    and self.elapsed - self.last_impact >= 0.18
                ):
                    self.candidate = dict(start=self.elapsed, peak=excess, quiet=0)
                elif excess < self.margin - 3:
                    self.background.append(self.level)
                    target = float(np.percentile(self.background, 50))
                    self.noise += max(-0.02, min(0.02, target - self.noise))
            else:
                c = self.candidate
                c["peak"] = max(c["peak"], excess)
                c["quiet"] = c["quiet"] + 1 if excess < self.margin - 3 else 0
                duration = self.elapsed - c["start"]
                if duration > 0.30:
                    self.candidate = None  # sustained speech/noise is not an impact
                elif c["quiet"] >= 2:
                    self.last_impact = self.elapsed
                    self.impacts.append(self.elapsed)
                    repeated = (
                        len(self.impacts) == 3
                        and self.impacts[-1] - self.impacts[0] <= 3
                    )
                    self.total_events += 1
                    self.events.append(
                        dict(
                            id=self.total_events,
                            time=datetime.now(timezone.utc).isoformat(),
                            label="Possible repeated signal"
                            if repeated
                            else "Short impact — possible clap / knock",
                            excess_db=round(c["peak"], 2),
                            noise_dbfs=round(self.noise, 2),
                            margin_db=self.margin,
                            duration_ms=round(duration * 1000),
                            repeated=repeated,
                        )
                    )
                    if repeated:
                        self.impacts.clear()
                    self.candidate = None
            self.previous = self.level

    def snapshot(self):
        return dict(
            engine="Experimental DSP impact rules; no AI sound classifier",
            sample_rate=48000,
            frame_ms=20,
            ready=self.ready,
            calibration_seconds=min(12.0, len(self.calibration) * 0.02),
            level_dbfs=self.level,
            noise_dbfs=self.noise,
            margin_db=self.margin,
            suppressed=self.suppressed,
            total_events=self.total_events,
            retained_events=len(self.events),
            events=list(self.events),
            limitations="Not proof of human presence. No source direction or identity. Last 200 events retained in memory; export before server restart.",
        )
