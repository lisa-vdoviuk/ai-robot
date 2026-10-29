# Architecture and engineering decisions

## Runtime

`server.py` initializes the shared state, GPIO peripherals, IMU and Flask routes. `motion.install`, `pilot.install`, `hear.install` and `talk_stream.install` extend or replace selected handlers/workers. Read the installation sequence when tracing runtime behavior: the original functions in server.py are not always the active implementation.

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

The route beta integrates approximate calibrated motion and IMU heading; it is not SLAM or verified localization. Talk improves transport continuity but cannot compensate for limited speaker output. Medical status, autonomous navigation, diarization, transcription and generated mission reports are not implemented features of this snapshot.
