# Architecture and engineering decisions

[Overview](../README.md) · [Hardware](hardware.md) · [Evaluation](evaluation.md)

```mermaid
flowchart TD
    Camera --> YOLO[YOLO11n / NCNN]
    YOLO --> Search[Search or follow]
    Camera --> Face[YuNet and SFace]
    Face --> DB[(Local SQLite)]
    Mic[USB microphone] --> PCM[48 kHz mono]
    PCM --> Filter[Low-pass and decimate]
    Filter --> Silero[Silero VAD]
    PCM --> Impact[Impact rules]
    PCM --> Reply[Timed reply / Vosk]
    Reply --> API[Flask API]
    Silero --> API
    Impact --> API
    Face --> API
    YOLO --> API
    API <--> Browser[Mission and test views]
    Browser -->|operator selects mode| Search
    Search --> Control[Motor arbitration]
    API -->|manual input| Control
    Sonar --> Control
    IMU --> Search
    IMU --> Map[Route estimate]
    Control --> Map
    Control --> L298N
    Map --> API
```

## Runtime

`server.py` initializes the shared state, GPIO peripherals, IMU and Flask routes. `motion.install`, `person_tracking.install`, `pilot.install`, `hear.install` and `talk_stream.install` extend or replace selected handlers/workers. Read the installation sequence when tracing runtime behavior: the original functions in server.py are not always the active implementation.

Workers run within the Python application. A software watchdog and sonar checks protect the motion path, but this is not an independent hardware safety controller.

## Perception

The camera produces JPEG frames with monotonic timestamps. The vision worker loads a local pretrained YOLO baseline, warms it up and publishes detections. The active baseline targets the person class. Timestamp checks prevent an old positive result from being presented as fresh evidence.

The microphone provides 48 kHz mono PCM16. The VAD adapter keeps resampling and recurrent-model state across chunks, then processes 512-sample frames at 16 kHz (32 ms). A score threshold and event smoothing reduce brief activations. Scores are model outputs, not calibrated probabilities of human presence.

SEE and HEAR are displayed separately and combined with simple rules. An audio event is not associated with a specific visible person, and the system does not localize sound or count people from voices.

## Resource management

- A shared microphone lock prevents competing capture workflows.
- Live monitoring discards completed history/timing samples instead of growing memory indefinitely.
- Talk uses bounded queues and sequenced requests; a retry cannot replay an accepted block.
- Browser polling avoids overlapping requests; hidden embedded pages are unloaded.
- Firmware telemetry is cached instead of invoking slow commands per dashboard request.

## Recording

Scene metadata, frames, prediction logs, telemetry and reports preserve the inputs behind an observation. A unique ID separates repeated scene names. Raw images are retained separately from detection overlays. Dataset exports select dataset-purpose takes; reversible deletion excludes unwanted takes from future archives.

The recording tools do not generate ground-truth annotations. Predicted boxes and speech intervals must not be presented as manual labels.

## Prototype boundaries

The route beta integrates approximate calibrated motion and IMU heading; it is not SLAM or verified localization. Talk improves transport continuity but cannot compensate for limited speaker output. Medical status, autonomous navigation, diarization and generated mission reports are not implemented features of this snapshot.


## Where decisions happen

| File in `backend/` | Responsibility |
| --- | --- |
| `server.py` | Flask entry point, hardware initialization, camera, map and shutdown |
| `motion.py` / `sonar_guard.py` | Command arbitration, timed trials, clearance and restart rules |
| `person_tracking.py` | Search, Follow and target continuity |
| `pilot.py` | Vision inference, scene capture and dataset exports |
| `monitor.py` / `hear.py` | Shared microphone ownership and session recording |
| `vad_engine.py` / `sound_events.py` | Speech inference and transient detection |
| `response_check.py` / `talk_stream.py` | Timed Vosk response and operator audio playback |
| `face_memory.py` | Enrollment, embeddings and similarity comparisons |
| `imu.py` / `imu_calibration.py` | Sampling, gyro bias and relative yaw |
| `power_telemetry.py` | CPU usage, firmware flags and optional battery readings |

### Impact and speech paths

The impact path subtracts the mean of each 960-sample frame. For normalized samples, the level in dBFS and crest factor in dB are

$$R=\sqrt{\frac{1}{N}\sum_i x_i^2},\qquad L=20\log_{10}R,\qquad C=20\log_{10}\frac{\max_i |x_i|}{R}.$$

The implementation floors amplitudes at $10^{-5}$. The first 600 levels establish a median background. A hit must exceed the selected margin, rise by at least 6 dB in 20 ms, reach a crest factor of at least 5 dB and decay within 300 ms. Three hits within three seconds trigger a repeated cue. Motor activity and playback suppress this path for their duration and a further 500 ms.

The speech path uses a 7.2 kHz low-pass filter before decimation. Standard and sensitive modes change the Silero score threshold (0.50 or 0.35). The impact margin changes a level threshold across the full band. Neither control selects a different frequency cutoff.

### Search and identity

Search starts with the largest box and associates subsequent boxes by $IoU(A,B)=|A\cap B|/|A\cup B|$. Three consistent observations with adjacent overlap of at least 0.30 confirm a target. A miss clears the count. Follow uses the horizontal box error and size to steer and hold. It stops driving on loss and allows up to three seconds for reacquisition.

Face memory is separate from target tracking. The operator freezes a candidate, records consent and registers a normalized reference vector. Three recent views must each score at least 0.50 against the reference. With multiple profiles the lead must reach 0.08. Similarity is not an identity probability.

### Browser entry points

`dashboard.html` defines the console. `console.js` binds driving, settings and map controls. `monitor.js` and `tracking.js` poll perception state. `face-memory.js` handles enrollment. `talk.js` and `talk-worklet.js` capture browser audio. The standalone dataset, pilot, HEAR and motion pages remain available for experiments.
