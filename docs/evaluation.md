# Indoor evaluation

[Project](../README.md) · [Field data](evidence/field-evaluation.json) · [Methods](architecture.md)

On 19 December 2026 a single seated participant was hidden from the initial camera view by two foam walls forming an L. The operator listened at the start, drove around the corner and launched a camera scan. Acoustic blocks, scans and complete missions use separate denominators.

## Can the rover detect a signal behind a wall?

| Block | Background (dBFS) | Miss | Single | Repeated |
| --- | ---: | ---: | ---: | ---: |
| H1 Quiet | −36.0 | 2 | 1 | 2 |
| H2 Crowd playback | −34.0 | 0 | 0 | 5 |
| H3 Crowd playback | −34.1 | 0 | 0 | 5 |
| H4 Quiet | −36.2 | 0 | 0 | 5 |

Any alert occurred in 8/10 quiet and 10/10 playback attempts. Repeated signals occurred in 7/10 and 10/10 respectively. The first block included a change from stomps to claps, a hand position change and adjustment to +18 dB. The two quiet blocks differ despite similar background levels. The data cannot isolate a benefit from noise. Control durations were ambiguous, so false alerts per minute remain unknown.

A separate clap check produced five repeated cues in five attempts. Speech triggered in two of three checks. Crowd playback accompanied the miss. Three separate short transcripts were marked correct by the operator. This is insufficient to estimate word error rate. The sensitive mode was added after the pilot.

## How long does a scan take?

![Time to visual confirmation](assets/figures/search-times.svg)

The eight positive scans took 12–20 seconds (median 15.5 s) from Find person to confirmation. The pilot used 0.30 detection confidence. Four empty-scene entries lack outcome labels, so false stops cannot be estimated. The operator marked six missions complete. Inconsistent intermediate timestamps prevent a reliable total time estimate. Later pivot and braking adjustments require separate validation. Face matching accuracy was not measured.

## Development evidence


This page describes development data used to select and debug components. It is not a held-out evaluation or evidence of operational rescue reliability.

## WebRTC versus Silero: offline development replay

Twelve original 15-second audio clips were replayed. Six clips (two quiet, two motors, two knocks) were confirmed by the operator to contain no speech: 90 seconds in total.

| Speech-free condition | WebRTC events, two clips | Silero events, two clips |
|---|---:|---:|
| Quiet | 28 | 0 |
| Motors | 14 | 0 |
| Knocks | 17 | 0 |
| Total | 59 | 0 |

Silero detected speech in all four live-voice clips. It produced no detections in two clips containing interrupted speech from the robot speaker; this is a known miss, not proof of echo suppression. No frame-level accuracy or recall is reported without manually annotated speech boundaries.

The offline Silero replay used anti-aliased `resample_poly`, a 0.5 threshold, 32 ms frames, and custom three-positive/ten-negative event smoothing. WebRTC used 30 ms frames. Timings from that replay were measured on the Windows analysis computer, not the Pi. The later live pipeline uses a causal streaming FIR, so its results must not be silently pooled with the offline replay.

Source archive: `hear_all_60492360.zip`. Private raw audio is not published.

## On-Pi streaming pilot

Six 15-second recordings from `hear_all_391f785b.zip`:

| Condition | Speech-positive frames / 468 | Speech events |
|---|---:|---:|
| Quiet 1 | 0 | 0 |
| Quiet 2 | 0 | 0 |
| Voice 1 | 211 | 5 |
| Voice 2 | 218 | 3 |
| Voice + motors 1 | 194 | 6 |
| Voice + motors 2 | 196 | 5 |

The operator confirmed that the two H03 motor-labelled clips included speech. The archive manifest listed older recordings that were not present; only the six available clips were analyzed.

Per-recording median ONNX call time: approximately 0.55–0.67 ms. Per-recording p95: approximately 1.06–2.00 ms. Each classified frame spans 32 ms of audio. These timings exclude capture, resampling and network/UI delay. The last incomplete 24 ms of each clip was not classified; the full 15-second WAV was retained.

[Machine-readable aggregate evidence and archive hash](evidence/vad-pilot.json). A fraction of speech-positive frames is not accuracy. These short clips do not establish long-run false-alarm rates or the ability to detect every utterance.

## Visual pilot findings

Floor-level pilot scenes exposed missed detections for lying/partly cropped people and false person detections on confounding objects/animals. Lighting comparisons also changed room/background/geometry, so the effect cannot be attributed to lighting alone. A frame containing at least one predicted person is not a recall measurement. Fine-tuning has not been performed.


### Supporting figures

[Room and impact spectra](assets/figures/hear-spectrograms.png) · [Motor noise](assets/figures/motors-spectrogram.png) · [VAD comparison](assets/figures/vad-silero-vs-webrtc.png) · [WebRTC timeline](assets/figures/vad-webrtc-timeline.png) · [Low-light false positive](assets/figures/yolo-lowlight-false-positive.png)
