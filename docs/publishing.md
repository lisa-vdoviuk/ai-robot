# GitHub presentation and publication checklist

## Suggested repository settings

Name: `see-hear-scout-robot`

About:
> Raspberry Pi scout robot with real-time person detection, speech-activity monitoring, browser control, and reproducible recording workflows. Python, Flask, OpenCV, YOLO and Silero ONNX.

Topics (choose these only; do not add unimplemented technologies):
`robotics`, `raspberry-pi`, `embedded-ai`, `computer-vision`, `yolo`, `opencv`, `voice-activity-detection`, `silero-vad`, `onnxruntime`, `flask`, `python`, `javascript`, `audio-processing`, `human-in-the-loop`.

Pin this repository on the profile after the source and documentation are published. Use a real demonstration clip as the first linked visual when available.

## Media to add

1. `docs/assets/robot.jpg`: landscape three-quarter view, entire robot visible, uncluttered background.
2. `docs/assets/dashboard.png`: real running dashboard with camera, SEE/HEAR status and controls; hide IPs, private names and unrelated tabs.
3. A 30–60 second demo: drive briefly, show a camera-hidden voice cue, then turn toward the participant. Describe any edited pauses.

Obtain permission before publishing identifiable participants or their speech. Do not manufacture a product render as proof of a working robot. The included SVG is explicitly a conceptual workflow, not a screenshot.

After adding the photo, insert below the introduction:

```markdown
![Physical Raspberry Pi scout robot](docs/assets/robot.jpg)
```

After adding the dashboard screenshot, insert near Current capabilities:

```markdown
![Live operator dashboard](docs/assets/dashboard.png)
```

The README intentionally contains no broken photo placeholders.

## Before publishing

- Inspect `git status --short` and the staged diff.
- Check tracked files with `git ls-files`: ignore rules do not untrack existing content.
- Exclude private audio/video, exports, credentials, local settings and certificates.
- Review tracked files/history for any already exposed secrets; ignoring a key is not remediation.
- Do not publish third-party model weights or dataset media without verifying their distribution terms.
- Choose a code license deliberately after reviewing dependencies; no license has been selected automatically.
- Replace budget targets with verified costs only after completing the bill of materials.
- Do not add passing-CI, coverage, accuracy or deployment badges without real backing.

No public repository, push, license decision or external account modification is performed by this documentation package.
