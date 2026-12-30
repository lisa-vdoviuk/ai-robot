# Development roadmap

[Project overview](../README.md) · [Pilot results](evaluation.md)

| Stage | Delivered | Evidence |
| --- | --- | --- |
| Chassis and control | Printed mounts, motor driver, camera, two sonars and IMU | [Hardware](hardware.md) |
| Local perception | Pretrained person detection, streaming VAD and repeated impacts | [Architecture](architecture.md) |
| Operator workflow | Search, Follow, voice response, optional face memory and calibration | [Dashboard](../dashboard/) |
| Indoor pilot | Four acoustic blocks, eight positive scans and six mission judgements | [Field summary](evidence/field-evaluation.json) |

## Next validation

- Repeat fixed-level signals from marked locations. Randomize crowd playback and measure false alerts per minute.
- Record explicit outcomes for empty scans. Vary posture, lighting, starting angle and participant.
- Compare speech thresholds on the same recordings. Log model and operating system versions.
- Recheck braking margins and pivots on the demonstration surface. Verify a fresh Pi installation.

## Outside the evaluated scope

The route estimate remains experimental. Autonomous return, sound localization, medical assessment and generative mission reporting are outside this release.
