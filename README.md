![Robot Scout — Embedded AI for indoor reconnaissance](docs/assets/banner.svg)

# Robot Scout

A Raspberry Pi rover that helps an operator investigate a sound behind a wall. It listens while stationary, displays acoustic cues in a browser and scans for a person after the operator drives around the corner.

[Interactive project & 3D models](https://yelyzavetavdoviuk.netlify.app/robot-project.html) · [Setup](docs/setup.md) · [Hardware](docs/hardware.md) · [Architecture](docs/architecture.md) · [Evaluation](docs/evaluation.md) · [Roadmap](docs/roadmap.md)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white&style=flat-square)
![Raspberry Pi](https://img.shields.io/badge/Raspberry_Pi_5-A22846?logo=raspberrypi&style=flat-square)
![Flask](https://img.shields.io/badge/Flask-172821?logo=flask&style=flat-square)
![Vision](https://img.shields.io/badge/YOLO11n-NCNN-167856?style=flat-square)
![Speech](https://img.shields.io/badge/Silero-ONNX_Runtime-167856?style=flat-square)

<img src="docs/assets/robot.png" width="100%" alt="CAD rendering of the four-wheel chassis with camera, Raspberry Pi, battery and front sonar">

## A search in three steps

1. **Listen.** At the start position a foam wall hides a seated participant. One microphone feeds a neural speech detector and a separate detector for short impacts. A repeated sound prompts the operator to investigate.
2. **Reposition.** The operator chooses the route using live video and front and rear range readings. A single microphone supplies no bearing.
3. **Scan.** The operator selects **Find person**. The rover turns in steps, waits for the camera to settle and stops on a consistent person detection. The operator reviews the image and can request a spoken reply.

## Indoor pilot

One seated participant, one L-shaped layout, 19 December 2026. Timing starts **after** manual positioning.

| Observation | Result |
| --- | ---: |
| Searches that confirmed the seated participant | 8 of 8 |
| Median scan time (range) | 15.5 s (12–20 s) |
| Attempts with any impact alert | 18 of 20 |
| Attempts with a repeated signal | 17 of 20 |
| Speech checks that triggered | 2 of 3 |
| Missions marked complete by the operator | 6 of 6 |

![Eight scan times in seconds and their median](docs/assets/figures/search-times.svg)

The speech detector missed a voice during crowd playback. Gesture, position and threshold changed during the impact trials. Empty-scene outcomes were incomplete. These counts describe the pilot and cannot establish general detection accuracy or a false alarm rate. [Inspect the trial breakdown and limitations](docs/evaluation.md).

## Engineering decisions

| Component | How it works | Design constraint |
| --- | --- | --- |
| SEE | Pretrained YOLO11n with local NCNN inference | Use the original weights on a 4 GB Pi |
| HEAR | Silero VAD for speech and time-domain rules for impacts | A clap may be audible when speech is unclear |
| Search and follow | Box overlap, normalized image coordinates and relative yaw | Hold on target loss and require fresh evidence |
| Response check | Recorded question, eight-second reply, offline Vosk transcription | Allow the operator to replay uncertain text |
| Face memory | YuNet landmarks, SFace embeddings, local SQLite | Opt-in registration and operator review |
| Mini Map | Motor commands and MPU6050 heading | Approximate path without encoder feedback |
| Mission console | Flask, JavaScript, Web Audio and live camera stream | Local operation without a cloud inference service |

In **Mission**, the operator sees the camera, sensor readings and alerts. The test dashboard exposes calibration, recording and diagnostics. Search and Follow are supervised modes. The prototype cannot determine injuries, identify a sound source or certify that a room is safe.

## Run on a configured Raspberry Pi

Follow the [installation guide](docs/setup.md) first. The Pi needs its camera stack, GPIO access, ALSA devices, local models and a certificate/key pair.

```bash
git clone https://github.com/lisa-vdoviuk/ai-robot.git
cd ai-robot
# After provisioning the Pi and the local assets
python3 backend/server.py
```

Open `https://<pi-ip>:8000` on a trusted network. Verify the camera, sonar orientation and stop controls before moving. The space bar stops motion. The server stop control also ends the application.

## Repository guide

| Path | Purpose |
| --- | --- |
| [backend/](backend/) | Python service, inference, sensing and motion control |
| [dashboard/](dashboard/) | Operator interface, calibration and recording pages |
| [tools/](tools/) | Offline analysis of exported audio sessions |
| [tests/](tests/) | Hardware-independent tests for impact detection and tracking |
| [docs/](docs/) | Setup, wiring, architecture, development history and pilot evidence |

Run the logic tests from the project root without connecting a robot:

```bash
python -m pip install Flask numpy
python -m unittest discover -s tests -v
```

## Data and models

Use face enrollment only with explicit consent. Keep participant recordings, biometric profiles, keys and machine-specific settings outside version control. The bundled audio prompt is a fixed playback asset. The repository excludes model weights. Check the upstream terms for [Ultralytics](https://github.com/ultralytics/ultralytics), [Silero VAD](https://github.com/snakers4/silero-vad), [Vosk](https://alphacephei.com/vosk/models) and [OpenCV Zoo](https://github.com/opencv/opencv_zoo) before redistribution.

## Author

**Yelyzaveta Vdoviuk** · Data Science, AI and Intelligent Systems · Hochschule Düsseldorf

[Portfolio](https://yelyzavetavdoviuk.netlify.app/) · [LinkedIn](https://www.linkedin.com/in/yelyzaveta-vdoviuk-11652b332/) · [GitHub](https://github.com/lisa-vdoviuk)
