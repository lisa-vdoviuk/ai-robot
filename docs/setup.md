# Running the current prototype

Status: setup notes derived from source inspection, not a clean-install test or a pinned environment lock. The tested robot uses a Raspberry Pi 5 with 4 GB RAM; confirm the deployed OS/package versions before claiming reproducibility.

## Hardware and system interfaces

- Pi camera through Picamera2/libcamera.
- Two motor channels through gpiozero and a compatible GPIO backend.
- Front/rear ultrasonic sensors; code maps front to sensor index 1 and rear to index 0.
- MPU6050 on I2C bus 1, through smbus or smbus2.
- USB capture device selected by `find_mic()`.
- Speaker playback defaults to `plughw:CARD=MAX98357A,DEV=0`.
- ALSA tools `arecord` and `aplay`, and Pi firmware tool `vcgencmd`.

Inspect pin assignments and audio-device configuration in `backend/server.py` before starting a different robot. Camera and I2C access must already be configured. First motion checks should be performed with wheels clear of the surface.

## Python dependencies

| Area | Dependencies found in source |
|---|---|
| Web and control | Flask, gpiozero |
| Camera | Picamera2 and libcamera Python bindings from the Pi OS environment |
| Vision | Ultralytics, OpenCV, NumPy; compatible NCNN or PyTorch runtime for the chosen model |
| Speech detection | ONNX Runtime, SciPy, NumPy |
| IMU | smbus or smbus2 |

Use an environment that can access Pi OS camera bindings. A generic pip installation is not a substitute for the system camera stack. A tested requirements/OS lock is pending; no arbitrary version pins are presented as verified.

## Local model files

The active detector searches, in order:

1. `models/yolo11n_ncnn_model/`
2. `yolo11n_ncnn_model/`
3. `models/yolo11n.pt`
4. `yolo11n.pt`

It warms up a locally supplied pretrained model. Obtain weights through the upstream distribution and record the selected artifact/version. This guide does not bundle weights.

Silero expects `backend/models/silero_vad.onnx` and verifies its SHA-256:

```text
1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3
```

The adapter references upstream commit `1e261b036686cd0017d500ee96acd1c4ba572a9d`. The model is separate from the source release.

## HTTPS and startup

Place a valid `cert.pem` and `key.pem` pair together at the repository root or in `backend/`, matching `https_context()` in `server.py`. Trust the certificate on the operator device; never commit private keys. Browser microphone capture requires a secure context and microphone permission.

From the repository root:

```bash
python3 backend/server.py
```

Visit `https://<pi-ip>:8000`. Talk requires a current browser with AudioWorklet support. HEAR and audio recording share microphone ownership: disable continuous HEAR before starting a capture test.

## Storage and access

- `data/see_pilot/`: scene recordings, frames, reports and combined exports.
- `recordings/hear/`: audio pilots, per-frame VAD logs and reports.
- Models, calibration/settings and credentials belong to the local deployment.
- Dataset Delete excludes a take reversibly; Restore brings it back. This does not reclaim disk space.

Operate on a trusted local network. HTTPS encrypts transport; it is not user authentication. The current Flask server is a prototype deployment, not an internet-facing service.

## Verification still needed

Record OS, Python and dependency versions from the actual Pi; validate installation on a fresh system; measure long-running concurrent camera/HEAR/Talk behavior; publish a sanitized wiring diagram and hardware bill of materials.
