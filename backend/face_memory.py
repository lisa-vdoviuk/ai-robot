"""Opt-in local face memory for the operator console."""

import base64
import re
import sqlite3
from contextlib import closing, contextmanager
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path

from flask import jsonify, request

MODELS = Path(__file__).with_name("models")
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"
THRESHOLD = 0.50  # Conservative pilot setting; measure on the actual camera.
MARGIN = 0.08
SESSION_TIMEOUT = 60


DATABASE = Path.home() / ".local" / "share" / "robot-scout" / "face_memory.sqlite3"


@contextmanager
def database():
    DATABASE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(DATABASE)) as conn, conn:
        conn.execute("PRAGMA secure_delete=ON")
        conn.execute("""CREATE TABLE IF NOT EXISTS people (
            name TEXT PRIMARY KEY, vector BLOB NOT NULL, first TEXT NOT NULL,
            last TEXT NOT NULL, encounters INTEGER NOT NULL, cue TEXT NOT NULL)""")
        yield conn


def load_people():
    import numpy as np

    with database() as conn:
        return {
            name: dict(
                vector=np.frombuffer(raw, dtype="<f4"),
                first=first,
                last=last,
                encounters=count,
                cue=cue,
            )
            for name, raw, first, last, count, cue in conn.execute(
                "SELECT name,vector,first,last,encounters,cue FROM people"
            )
        }


def extract(jpeg, box, detector, encoder):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Camera frame unavailable")
    h, w = image.shape[:2]
    x, y, right, bottom = map(int, box)
    roi = image[max(0, y) : min(h, bottom), max(0, x) : min(w, right)]
    if not roi.size or min(roi.shape[:2]) < 48:
        raise ValueError("Move closer to the camera")
    scale = min(1.0, 320 / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=scale, fy=scale)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None or len(faces) != 1:
        raise ValueError("Show one clear face to the camera")
    face = faces[0].copy()
    face[:14] /= scale
    if min(face[2:4]) < 48:
        raise ValueError("Move closer to the camera")
    aligned = encoder.alignCrop(roi, face)
    emb = encoder.feature(aligned).flatten()
    # YuNet returns eye centres, nose tip and mouth corners in the ROI.
    geometry = face[:14].copy()
    geometry[0] += max(0, x)
    geometry[1] += max(0, y)
    geometry[4:14:2] += max(0, x)
    geometry[5:14:2] += max(0, y)
    return emb / max(float(np.linalg.norm(emb)), 1e-8), geometry


def enrollment_preview(jpeg, geometry):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    x, y, w, h = geometry[:4]
    left, top = max(0, int(x - 0.4 * w)), max(0, int(y - 0.25 * h))
    portrait = image[top : int(y + 1.25 * h), left : int(x + 1.4 * w)].copy()
    points = np.rint(geometry[4:].reshape(5, 2) - [left, top]).astype(int)
    overlay = portrait.copy()
    for a, b in ((0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)):
        cv2.line(
            overlay, tuple(points[a]), tuple(points[b]), (110, 228, 205), 1, cv2.LINE_AA
        )
    cv2.addWeighted(overlay, 0.75, portrait, 0.25, 0, portrait)
    for point in points:
        cv2.circle(portrait, tuple(point), 2, (170, 255, 230), -1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", portrait)
    if not ok:
        raise ValueError("Could not prepare the captured frame.")
    return base64.b64encode(encoded).decode("ascii")


class Gallery:
    def __init__(self):
        self.people = {}
        self.reset_view()

    def reset_view(self):
        self.samples = []
        self.anchor = None
        self.ticket = None
        self.match = None
        self.handled = False
        self.saved_name = None
        self.score = None

    def observe(self, vector):
        if self.anchor is None or float(self.anchor @ vector) < THRESHOLD:
            self.reset_view()
            self.anchor = vector
            self.ticket = secrets.token_hex(12)
        self.samples = (self.samples + [vector])[-3:]
        self.match = self.score = None
        if not self.people or len(self.samples) < 3:
            return
        ranks = sorted(
            (
                (min(float(sample @ p["vector"]) for sample in self.samples), name)
                for name, p in self.people.items()
            ),
            reverse=True,
        )
        self.score, name = ranks[0]
        if self.score >= THRESHOLD and (
            len(ranks) == 1 or self.score - ranks[1][0] >= MARGIN
        ):
            self.match = name

    def save(self, action, data):
        if self.handled or len(self.samples) < 3 or self.ticket != data.get("ticket"):
            raise ValueError("Face changed. Look at the camera and try again.")
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        if action == "confirm":
            if not self.match or data.get("name") != self.match:
                raise ValueError("Match changed. Check the live suggestion.")
            p = self.people[self.match]
            with database() as conn:
                conn.execute(
                    "UPDATE people SET last=?, encounters=encounters+1 WHERE name=?",
                    (now, self.match),
                )
            p.update(last=now, encounters=p["encounters"] + 1)
        else:
            name = data.get("name")
            if not isinstance(name, str) or not re.fullmatch(
                r"[\w -]{1,32}", name.strip()
            ):
                raise ValueError(
                    "Enter a callsign of 1ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œ32 letters, digits, spaces or dashes."
                )
            name = name.strip()
            if len(self.people) >= 20 or any(
                k.casefold() == name.casefold() for k in self.people
            ):
                raise ValueError("Choose a unique callsign (up to 20 participants).")
            if data.get("consent") is not True or data.get("persistent") is not True:
                raise ValueError("Consent to saving on this robot is required.")
            if self.match:
                raise ValueError("Review the existing match before registering.")
            import numpy as np

            mean = np.mean(self.samples, axis=0)
            cue = data.get("cue", "unspecified")
            if cue not in ("camera", "speech", "impact", "unspecified"):
                raise ValueError("Choose a listed first cue.")
            vector = (mean / np.linalg.norm(mean)).astype("<f4")
            with database() as conn:
                conn.execute(
                    "INSERT INTO people VALUES (?,?,?,?,?,?)",
                    (name, vector.tobytes(), now, now, 1, cue),
                )
            self.match = name
            self.people[name] = dict(
                vector=vector, first=now, last=now, encounters=1, cue=cue
            )
        self.saved_name = self.match if action == "confirm" else name
        self.handled = True

    def cards(self):
        return [
            dict(
                name=k,
                first=p["first"],
                last=p["last"],
                encounters=p["encounters"],
                cue=p["cue"],
            )
            for k, p in self.people.items()
        ]


def install(app, state, tracker):
    lock = threading.RLock()
    gallery = Gallery()
    session = latest = detector = encoder = None
    touched = last_frame = last_run = 0.0
    label = observed_track = ready_frame = pending = None
    latency = None
    message = "Waiting for a face"

    def stationary():
        return (
            state["detect"]
            and not state["testing"]
            and not tracker.active
            and not any(state["applied_drive"])
            and not (state["l"] or state["r"])
        )

    def publish(jpeg, boxes, stamp):
        # YOLO publishes a reference only. It never waits for face inference.
        nonlocal latest
        key = session
        if not key or len(boxes) != 1 or not stationary():
            latest = None
            return None
        box = boxes[0]["xyxy"]
        previous = latest
        track = object()
        if previous and 0 <= stamp - previous[0] < 2:
            a, b, c, d = previous[2]
            x, y, r, s = box
            overlap = max(0, min(c, r) - max(a, x)) * max(0, min(d, s) - max(b, y))
            union = (c - a) * (d - b) + (r - x) * (s - y) - overlap
            if union > 0 and overlap / union >= 0.5:
                track = previous[3]
        latest = (stamp, jpeg, box, track)
        current = label
        if (
            current
            and current[0] == key
            and current[1] is track
            and 0 <= time.monotonic() - current[2] < 2
        ):
            return current[3]
        return None

    def clear():
        nonlocal session, latest, detector, encoder, label, observed_track
        nonlocal pending, ready_frame
        pending = ready_frame = label = observed_track = None
        session = latest = detector = encoder = None
        gallery.people.clear()
        gallery.reset_view()

    def expire(key):
        with lock:
            if key != session:
                return
            delay = SESSION_TIMEOUT - (time.monotonic() - touched)
            if delay <= 0:
                clear()
            else:
                timer = threading.Timer(delay, expire, (key,))
                timer.daemon = True
                timer.start()

    @app.post("/api/face-memory/<action>")
    def face_memory(action):
        nonlocal \
            session, \
            detector, \
            encoder, \
            touched, \
            last_frame, \
            last_run, \
            latency, \
            message
        nonlocal label, observed_track, pending, ready_frame
        data = request.get_json(silent=True) or {}
        with lock:
            now = time.monotonic()
            if action == "begin":
                if session:
                    return jsonify(error="A face session is already open."), 409
                if data.get("consent") is not True:
                    return jsonify(error="Confirm consent before starting."), 400
                if not (YUNET.is_file() and SFACE.is_file()):
                    return jsonify(
                        error="Install the YuNet and SFace models on the Pi first."
                    ), 503
                try:
                    import cv2

                    detector = cv2.FaceDetectorYN.create(
                        str(YUNET), "", (320, 320), 0.85
                    )
                    encoder = cv2.FaceRecognizerSF.create(str(SFACE), "")
                    gallery.people = load_people()
                except Exception as exc:
                    clear()
                    return jsonify(
                        error=f"Face memory initialization failed: {exc}"
                    ), 503
                session = secrets.token_urlsafe(24)
                touched = time.monotonic()
                last_frame = last_run = 0.0
                latency = None
                message = "Waiting for a face"
                expire(session)
                return jsonify(session=session)
            if not session or session != data.get("session"):
                return jsonify(error="Face session expired. Start a new session."), 403
            touched = now
            if action == "end":
                clear()
                return jsonify(ok=True)
            if action == "capture":
                if (
                    not ready_frame
                    or data.get("ticket") != gallery.ticket
                    or gallery.ticket != ready_frame[0]
                    or now - ready_frame[1] >= 3
                    or gallery.handled
                    or gallery.match
                    or len(gallery.samples) != 3
                ):
                    return jsonify(
                        error="Face sample expired. Select Remember again."
                    ), 409
                draft = Gallery()
                draft.samples = list(gallery.samples)
                draft.people = gallery.people
                draft.ticket = secrets.token_hex(16)
                preview = enrollment_preview(ready_frame[2], ready_frame[3])
                pending = draft
                response = jsonify(ticket=draft.ticket, preview=preview)
                response.headers["Cache-Control"] = "no-store"
                return response
            if action == "discard":
                if pending and data.get("ticket") == pending.ticket:
                    pending = None
                return jsonify(ok=True)
            frame = latest
            usable = frame and stationary() and now - frame[0] < 2
            if not usable or frame[3] is not observed_track or now - last_frame > 4:
                label = None
                observed_track = frame[3] if usable else None
                gallery.reset_view()
                message = (
                    "Enable YOLO and show one person while the robot is stationary."
                )
            try:
                if action == "scan":
                    if usable and frame[0] != last_frame and now - last_run >= 0.9:
                        last_run = now
                        last_frame = frame[0]
                        vector, geometry = extract(
                            frame[1], frame[2], detector, encoder
                        )
                        latency = round((time.monotonic() - now) * 1000)
                        gallery.observe(vector)
                        ready_frame = (
                            (gallery.ticket, frame[0], frame[1], geometry)
                            if len(gallery.samples) == 3
                            and not gallery.handled
                            and not gallery.match
                            else None
                        )
                        message = (
                            "Encounter saved"
                            if gallery.handled
                            else "Possible match"
                            if gallery.match
                            else "Ready to register"
                            if len(gallery.samples) == 3
                            else "Hold still"
                        )
                elif action == "register":
                    if pending is None or pending.ticket != data.get("ticket"):
                        raise ValueError("Capture a face with Remember before saving.")
                    pending.save(action, data)
                    pending = ready_frame = None
                    gallery.reset_view()
                    message = "Person saved"
                elif action == "confirm":
                    if not usable or now - last_frame >= 2:
                        raise ValueError("Wait for a fresh face observation.")
                    if frame[0] != last_frame:
                        vector, _ = extract(frame[1], frame[2], detector, encoder)
                        gallery.observe(vector)
                        last_frame = frame[0]
                    if not stationary() or time.monotonic() - last_frame >= 2:
                        raise ValueError("Scene changed. Wait for a fresh observation.")
                    gallery.save(action, data)
                    message = "Encounter saved"
                elif action == "forget":
                    with database() as conn:
                        conn.execute(
                            "DELETE FROM people WHERE name=?", (data.get("name"),)
                        )
                    gallery.people.pop(data.get("name"), None)
                    gallery.reset_view()
                    message = "Participant removed"
                else:
                    return jsonify(error="Unknown action"), 404
            except ValueError as exc:
                label = None
                if action != "scan":
                    return jsonify(error=str(exc)), 409
                gallery.reset_view()
                message = str(exc)
            except Exception as exc:
                label = None
                gallery.reset_view()
                return jsonify(error=f"Face processing unavailable: {exc}"), 503
            confirmed = bool(gallery.match and gallery.match == gallery.saved_name)
            label = None
            if gallery.match and usable and latest and latest[3] is frame[3]:
                caption = (
                    gallery.match if confirmed else "Possible match: " + gallery.match
                )
                label = (session, frame[3], last_frame, caption)
            return jsonify(
                message=message,
                cards=gallery.cards(),
                match=gallery.match,
                ticket=gallery.ticket
                if len(gallery.samples) == 3 and not gallery.handled
                else None,
                confirmed=confirmed,
                samples=len(gallery.samples),
                score=gallery.score,
                threshold=THRESHOLD,
                latency_ms=latency,
            )

    return publish
