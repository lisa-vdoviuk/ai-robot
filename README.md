<div align="center">

<img src="docs/assets/banner.svg" alt="SEE & HEAR — Low-Cost Rescue Recon Robot" width="100%"/>

# SEE & HEAR · Low-Cost Rescue Recon Robot

**A €128.89 Raspberry Pi robot that scouts a hazardous room in place of a person — detecting people with on-device vision and listening for speech — while a human operator stays in control.**

<br/>

![Status](https://img.shields.io/badge/status-working_research_prototype-f59e0b?style=for-the-badge)
![Platform](https://img.shields.io/badge/Raspberry_Pi_5-4_GB-A22846?style=for-the-badge&logo=raspberrypi&logoColor=white)
![Budget](https://img.shields.io/badge/hardware-€128.89-10b981?style=for-the-badge)
![Demo](https://img.shields.io/badge/demo-KI--Con_11_Jan_2027-8b5cf6?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11n-Ultralytics-111F68?style=flat-square)
![NCNN](https://img.shields.io/badge/NCNN-00A98F?style=flat-square)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)
![Silero VAD](https://img.shields.io/badge/Silero_VAD-FF6F00?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![Web Audio](https://img.shields.io/badge/Web_Audio-AudioWorklet-E34F26?style=flat-square&logo=html5&logoColor=white)
![Linux](https://img.shields.io/badge/Linux-FCC624?style=flat-square&logo=linux&logoColor=black)
![Blender](https://img.shields.io/badge/Blender-E87D0D?style=flat-square&logo=blender&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white)

[**Project page**](https://yelyzavetavdoviuk.netlify.app/robot-project) ·
[Highlights](#-highlights) ·
[Architecture](#-architecture) ·
[Results](#-pilot-results) ·
[Engineering stories](#-engineering-stories) ·
[Hardware](#-hardware--budget) ·
[Roadmap](#-roadmap)

</div>

---

> **A robot can be replaced. A human life cannot.**

<!-- Add once you have the photo:
<p align="center"><img src="docs/assets/robot.jpg" alt="The robot" width="720"/></p>
-->

## 🎯 The idea

After an attack or collapse, rescuers often have to enter a damaged building without knowing whether someone is trapped. This project explores **how much useful help a ground robot costing under €150 can give *before* a human has to go in** — and where its limits are.

An operator drives the robot from a browser over local Wi-Fi. On the robot itself, a compact neural network looks for people in the camera image, and a voice-activity detector listens for speech — because in a damaged building people are often **heard before they are seen**. The robot only observes and communicates; every decision stays with the human.

Self-initiated R&D, started January 2026. Designed, built and programmed independently — chassis, wiring, firmware-level control, perception pipeline and operator UI.

## ✨ Highlights

| | |
|---|---|
| 🧠 **Fully on-device perception** | YOLO11n person detection and Silero VAD run on a **Raspberry Pi 5 (4 GB)** — no cloud, no internet needed. |
| 👂 **Measured, not assumed** | Compared two VAD models on recorded audio: **59 false events → 0** on speech-free clips (WebRTC → Silero). |
| ⚡ **Cheap and fast** | Silero inference ≈ **0.6 ms per 32 ms audio frame** on the Pi; pretrained YOLO ≈ **30 FPS** at `imgsz=320` in a pilot. |
| 🛡️ **Safety-minded control** | Directional sonar blocking, STOP, and a connection watchdog stop the robot independently of the neural network. |
| 🎙️ **Reliable operator audio** | Browser-to-robot push-to-talk rebuilt with AudioWorklet, sequenced PCM blocks and duplicate-safe acknowledgements. |
| 🔬 **Reproducible experiments** | Every recording gets a unique ID, metadata, raw inputs, model outputs and an exportable report. |
| 🧾 **Honest scope** | Pilots are labelled as pilots. Limits, known failure cases and non-goals are documented, not hidden. |

## 🧩 Current capabilities

| Component | What works today | Honest boundary |
|---|---|---|
| **SEE** | Pretrained YOLO11n person detection (NCNN or PyTorch), multi-frame confirmation to cut false alarms | No fine-tuned model; lying / partly hidden people and chair-like shapes in dim light remain hard |
| **HEAR** | Continuous Silero VAD with live score, last-speech time and playback hints | Speech activity ≠ proof of a person; no speaker identity or sound localisation |
| **TALK** | Browser microphone → robot speaker over HTTPS | Operator voice, not AI dialogue; speaker loudness is limited |
| **CONTROL** | Manual driving, STOP, front/rear sonar blocking, watchdog | Software safeguards; not a certified safety controller, no autonomy |
| **IMU / map** | MPU6050 calibration, motion calibration, approximate route beta | Relative estimate with drift; **not SLAM** |
| **Recordings** | SEE & HEAR pilot recorder, YOLO dataset tab, metadata + ZIP export, reversible Delete/Restore | Unlabelled data; predictions are not ground truth |
| **Transcription** | *Planned feasibility test* | Not implemented or benchmarked |

## 🏗 Architecture

```mermaid
flowchart LR
    Camera[Pi camera] --> Vision[YOLO11n person detector]
    Mic[USB microphone] --> VAD[Silero VAD · ONNX]
    Vision --> State[Timestamped observation state]
    VAD --> State
    State --> UI[Browser dashboard]
    Operator([Human operator]) --> UI
    UI --> Control[Motor control + watchdog]
    Sonars[Front / rear sonar] --> Control
    IMU[MPU6050] --> Cal[Calibration + route beta]
    Cal --> UI
    UI --> Talk[Sequenced PCM transport]
    Talk --> Speaker[Robot speaker]
    Camera --> Rec[Recordings and reports]
    Mic --> Rec
```

**Design decisions** — each follows from the mission and the budget:

- **Cheap on purpose.** A robot that can be lost must be cheap. The Pi 5 and battery are almost 60% of the cost, so everything else is the simplest part that does the job.
- **Detection runs locally.** A damaged building may have no internet, and latency matters.
- **Half-duplex voice first.** Stop, speak, then listen — the main audio problem on a small robot is motor noise and speaker feedback.
- **Fresh evidence only.** Monotonic timestamps stop an old positive detection from being shown as current.
- **The operator decides.** The robot alerts; a person confirms or rejects.

Details: [`docs/architecture.md`](docs/architecture.md)

## 📊 Pilot results

> These are **development pilots on short clips, not final accuracy benchmarks.** No precision, recall, mAP or word-error-rate claim is made yet. Methods and limitations: [`docs/evaluation.md`](docs/evaluation.md).

### 👂 Speech detection: WebRTC VAD vs Silero VAD

I first tried the lightweight WebRTC VAD. Background noise — motors, knocks, silence — kept triggering it. I then replayed the same recordings through Silero.

| Speech-free condition (2 clips each) | WebRTC events | Silero events |
|---|---:|---:|
| Quiet room | 28 | **0** |
| Motors running | 14 | **0** |
| Knocking | 17 | **0** |
| **Total (90 s)** | **59** | **0** |

Silero detected speech in all four live-voice clips. It missed two clips of speech played through the robot's own speaker — a **known failure case**, reported rather than hidden.

<table>
<tr>
<td width="50%"><img src="docs/assets/vad-webrtc-timeline.png" alt="WebRTC VAD predictions per scene"/><br/><sub><b>WebRTC VAD</b> — raw speech frames and UI-active state per scene; false alarms on silence, motors and knocks.</sub></td>
<td width="50%"><img src="docs/assets/vad-silero-vs-webrtc.png" alt="Silero score versus WebRTC positive frames"/><br/><sub><b>Silero score</b> (blue) vs WebRTC positives (orange) on the same WAVs — Silero stays flat on noise.</sub></td>
</tr>
</table>

### 🍓 Raspberry Pi streaming pilot

| Condition (15 s each) | Speech-positive frames | Speech events |
|---|---:|---:|
| Quiet ×2 | 0 / 0 | 0 / 0 |
| Voice ×2 | 211 / 218 (of 468) | 5 / 3 |
| Voice + motors ×2 | 194 / 196 (of 468) | 6 / 5 |

- Motors do **not** fully mask speech, so listening while driving looks feasible.
- Median Silero call: **≈ 0.55–0.67 ms** per 32 ms frame (p95 ≈ 1–2 ms). Excludes capture, resampling, network and UI latency.
- Full concurrent load (camera + YOLO + Talk + recording + server) still needs a long-run test.

<details>
<summary><b>🎧 HEAR spectrogram study — why low-frequency noise is the core challenge</b></summary>
<br/>

Quiet-room recordings already show strong low-frequency energy, which complicates classification. Comparing scenes on one shared colour scale made the motor, voice, knock and household-noise signatures visible.

<img src="docs/assets/hear-spectrograms.png" alt="Spectrograms: quiet, motors, speaker, voice, knock, background"/>

Motor noise differs from the quiet baseline mainly in narrow low-frequency bands and a broad band around 5 kHz, which suggests it can be handled separately from speech.

<img src="docs/assets/motors-spectrogram.png" alt="Motors: spectrogram, band level and PSD against quiet reference"/>

</details>

### 👁 Baseline YOLO from a floor-level camera

A low camera is a hard viewpoint. Before any fine-tuning I characterised how the **pretrained** model behaves: 30 recordings × 15 s (standing / sitting / occluded / walking / low light, plus empty-room and chair-with-clothes negatives).

- **Speed:** ≈ **30 FPS**, peak RAM **831 MiB**, **63.3 °C** with recording and dashboard running (`imgsz=320`, confidence 0.4, 3-frame confirmation).
- **False positive:** in dim light a chair with clothes was detected as a person at higher median confidence (**0.607**) than a real person in the same light (**0.548**). Raising the threshold would therefore lose the real person first — the fix has to come from better data or additional cues, not a stricter threshold.
- Horizontal positions of the person were difficult for the model even in good light.

<p align="center"><img src="docs/assets/yolo-lowlight-false-positive.png" alt="Left: false person detection in low light. Right: no detection in brighter light." width="85%"/></p>

This is the reason the project treats **audio as a complementary cue** rather than relying on the camera alone.

### 🧭 IMU and motion calibration (frozen beta)

- MPU6050 mounted in a custom 3D-printed case; calibration runs at server start.
- Gyro Z bias ≈ **+0.977 °/s** (would drift ≈ 60° per minute uncorrected); noise std ≈ **0.02 °/s** — stable enough to compensate in software.
- 1 s forward / reverse drive tests: **21.3–23.2 cm** per run. Heading shifts at motor start (≈ +2.0° forward, −4.7° reverse) are logged as a known chassis/motor imbalance.
- The route map is an **approximate path estimate**, not SLAM.

## 🔧 Engineering stories

<details>
<summary><b>Interrupted Talk audio: finding two silent data-loss bugs</b></summary>
<br/>

**Symptom:** operator speech was choppy and the session sometimes dropped.

**Root causes**
1. The browser capture path skipped audio blocks under backlog.
2. The server silently dropped chunks when its queue filled — **while still returning success**.

**Fix**
- AudioWorklet capture with continuous resampling
- 200 ms PCM blocks with per-session sequence numbers
- ≈ 400 ms initial buffer
- Duplicate retries acknowledged without replaying audio
- Bounded queues; overflow and timeouts surface as explicit errors instead of hiding loss

Result: operator-reported continuity improved; a formal end-to-end audio benchmark is still pending.

</details>

<details>
<summary><b>Sonar logic: front and rear sensors swapped</b></summary>
<br/>

The automatic stop at < 20 cm fired in the wrong situations because front and rear sensors were mixed up between backend and dashboard. After correcting the mapping, directional blocking works reliably as a STOP signal. For map testing in a small indoor arena the stop distance was later reduced to 6 cm.

</details>

<details>
<summary><b>Reproducible data collection</b></summary>
<br/>

Unique recording IDs, metadata, raw frames kept separate from detection overlays, per-frame VAD logs, a shared microphone lock, and **reversible** exclusion of bad takes (Delete/Restore) — so experiments can be repeated and audited. A failed detection is *not* a reason to discard a take; only procedural errors are.

</details>

## 🔩 Hardware & budget

Everything is built from low-cost parts; the **target was < €150, actual €128.89** (about 14% under).

| Block | Parts |
|---|---|
| **Compute & power** | Raspberry Pi 5 (4 GB) + cooler · 20 000 mAh 45 W power bank |
| **Perception** | FREENOVE 5 MP camera (low, fixed mount) · USB microphone · 2 × HC-SR04 sonar |
| **Orientation** | MPU6050 IMU in a custom printed case |
| **Voice** | MAX98357A I²S amplifier · 3 W 4 Ω speaker |
| **Drive** | L298N driver · 4 wheels · custom 3D-printed PLA chassis (Blender → Bambu Lab A1 Mini) |

Interfaces: GPIO/PWM · I²C · I²S · USB · CSI. The budget table and full breakdown are on the [project page](https://yelyzavetavdoviuk.netlify.app/robot-project#hardware). The full wiring schematic will be added after final wiring verification.

## 📁 Repository structure

```text
backend/
  server.py            Flask entry point, hardware configuration, routes
  pilot.py             Camera + YOLO pipeline, scene recorder, dataset management
  hear.py              Audio pilot recording and export
  vad_engine.py        Stateful streaming Silero ONNX adapter
  monitor.py           Continuous HEAR and combined SEE/HEAR status
  talk_stream.py       Ordered PCM transport and speaker worker
  imu.py               MPU6050 acquisition and orientation estimates
  imu_calibration.py   Bias / noise calibration
  motion.py            Motion calibration and control integration
dashboard/             HTML, CSS, JavaScript and AudioWorklet operator UI
docs/                  Architecture, evaluation, setup, roadmap
```

## 🚀 Run it on the robot

This is hardware-dependent Raspberry Pi software, not a desktop simulation. Prepare the camera, audio devices, GPIO/I²C access, model files and HTTPS certificates first — see [`docs/setup.md`](docs/setup.md).

```bash
git clone https://github.com/lisa-vdoviuk/ai-robot.git
cd ai-robot
python3 backend/server.py
```

Open `https://<pi-ip>:8000` in a current browser (trusted certificate required for microphone access). Run **one** server instance per robot. First motion checks: wheels off the ground.

Model weights, certificates and recordings are intentionally **not** in the repository; see [data and model handling](#-data-model-and-license-notes).

## 🗺 Roadmap

**Done — working prototype**
- [x] Browser driving, STOP, sonar blocking, connection watchdog
- [x] Camera feed and pretrained person detection
- [x] Continuous streaming Silero HEAR status
- [x] Sequenced push-to-talk transport
- [x] IMU calibration and approximate route beta
- [x] Scene / audio recording, metadata, export, Delete/Restore

**Next — transcription feasibility**
- [ ] Benchmark one small pretrained ASR model on existing voice clips (text quality, time, memory on Pi)
- [ ] Try at most one lighter alternative before deciding scope

**Then — complete the operator workflow and evaluate**
- [ ] Bounded audio events with timestamps and playback of the original audio
- [ ] Non-blocking queue that cannot grow without limit or stall motion control
- [ ] New controlled test set with manual reference labels; camera-only vs camera + speech comparison
- [ ] Concurrency and reconnection checks on hardware
- [ ] KI-Con demo (11 Jan 2027): one partition, one camera-hidden speaker, backup video

**Future upgrades** — pan/tilt camera, long-range link, LiDAR, low-light/thermal camera, full-duplex audio with noise suppression, ruggedised chassis v2. Full list: [`docs/roadmap.md`](docs/roadmap.md).

## ⚠️ Scope and limitations

- Not a field-ready rescue system; tested only in **controlled indoor scenes**.
- Detection can miss lying or partly hidden people and can fire on person-like objects.
- Sonar covers only part of the surroundings: it **stops before obstacles in the sensor field**, it does not guarantee collision-free driving.
- Control needs a local Wi-Fi link; there is no long-range radio yet.
- No injury assessment, evacuation decisions, autonomous navigation, SLAM, speaker counting or generated mission narratives — **by design**.
- Integrates existing models (YOLO, Silero); it does not claim a new architecture or a custom-trained detector.

## 🔐 Data, model and license notes

- Raw participant audio/video, model weights, certificates, credentials and local settings are excluded via `.gitignore`. Public results contain aggregate observations only.
- YOLO, Silero and their runtimes are third-party components under their own licenses; model weights are obtained separately.
- A repository-wide software license has not been selected yet — until then, no reuse rights are granted.

## 👩‍💻 Author

**Yelyzaveta Vdoviuk** — embedded AI & robotics, self-initiated R&D.

[![Portfolio](https://img.shields.io/badge/Portfolio-yelyzavetavdoviuk.netlify.app-0ea5e9?style=for-the-badge&logo=netlify&logoColor=white)](https://yelyzavetavdoviuk.netlify.app/)
[![Project page](https://img.shields.io/badge/Project_page-Rescue_Recon_Robot-10b981?style=for-the-badge)](https://yelyzavetavdoviuk.netlify.app/robot-project)

**Skills demonstrated:** Python · Linux · Raspberry Pi (GPIO / I²C / I²S) · Flask · JavaScript & Web Audio · computer vision · audio signal processing · concurrency and bounded queues · hardware–software integration · 3D design & printing · experimental design and honest evaluation.

<div align="center">
<sub>Snapshot: 29 October 2026 · Hardware nearly complete · Software integration in progress</sub>
</div>
