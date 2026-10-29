# Bounded roadmap

Snapshot: 29 October 2026. The proposed scope change from YOLO fine-tuning to complementary audio/transcription evaluation still requires supervisor agreement.

## Working prototype

- [x] Browser driving, STOP, sonar checks and connection watchdog.
- [x] Camera feed and pretrained person detection.
- [x] Streaming Silero HEAR status.
- [x] Sequenced push-to-talk transport; loudness remains limited.
- [x] IMU calibration and approximate route beta (frozen).
- [x] Scene/audio recording, metadata, export and dataset Delete/Restore.

## Next deliverable: transcription feasibility

- [ ] Test one small pretrained ASR model on existing voice clips.
- [ ] Measure text quality, processing time and memory on Pi.
- [ ] Try at most one lighter alternative before deciding scope.
- [ ] If laptop processing is necessary, document it explicitly and agree the architecture change.

## Then: complete the operator workflow

- [ ] A bounded audio event with timestamps and access to the original audio.
- [ ] Transcript display with error/unavailable states, if feasibility is acceptable.
- [ ] A queue that cannot block motion control or grow indefinitely.
- [ ] A new controlled test set, manual reference labels and final comparison.
- [ ] Concurrency/reconnection checks on hardware.

## KI-Con

- [ ] A five-minute demonstration with one partition and one camera-hidden speaker.
- [ ] Poster: question, architecture, measured results and a failure case.
- [ ] Backup video and repeatable setup instructions.

Not part of the committed version: custom YOLO training, LLM dialogue, speaker counting, medical assessment, autonomous navigation, SLAM, and generated mission narratives. A transcription failure narrows the demo to the already working SEE/HEAR core rather than triggering another open-ended feature expansion.
