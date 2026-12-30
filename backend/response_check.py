"""Operator-triggered, local voice check. Retain only the latest reply in RAM."""

import io
import json
import re
import subprocess
import threading
import time
import wave
from pathlib import Path

from flask import abort, jsonify, request, send_file

MODEL = Path(__file__).parent / "models" / "vosk-model-small-en-us-0.15"
PROMPT = Path(__file__).with_name("response_prompt.wav")
RATE = 48000
LIMIT = RATE * 2 * 8


def interpret(text, words, voiced):
    normalized = re.sub(r"[^a-z ]", "", text.lower()).replace("okay", "ok").strip()
    if (
        voiced
        and normalized in {"im ok", "i am ok"}
        and words
        and all(w.get("conf", 0) >= 0.9 for w in words)
    ):
        return "Possible affirmative reply — verify the audio"
    if text or voiced:
        return "Speech detected — operator review"
    return "No response detected — operator check needed"


def install(g, playback_hint):
    app = g["app"]
    lock = threading.RLock()
    state = dict(phase="idle", message="Ready", text="", clip=False)
    buffer = bytearray()
    last_chunk = 0.0
    speech = False
    clip = b""
    busy = False
    cancelled = threading.Event()
    model = None

    def feed(raw, rows):
        nonlocal last_chunk, speech
        with lock:
            last_chunk = time.monotonic()
            if state["phase"] == "listening":
                buffer.extend(raw[: LIMIT - len(buffer)])
                speech |= any(
                    row["speech_raw"] and not row["playback_possible"] for row in rows
                )

    def prompting():
        with lock:
            return state["phase"] == "prompt"

    def run():
        nonlocal model, clip, busy
        try:
            from vosk import Model, KaldiRecognizer
            from scipy.signal import resample_poly
            import numpy as np

            if model is None:
                model = Model(str(MODEL))
            with lock:
                if cancelled.is_set():
                    return
                state.update(phase="prompt", message="Robot speaking")
            with subprocess.Popen(
                ["aplay", "-q", "-D", g["SPK"], str(PROMPT)]
            ) as player:
                deadline = time.monotonic() + 12
                while player.poll() is None:
                    if cancelled.wait(0.05) or time.monotonic() > deadline:
                        player.kill()
                        raise RuntimeError("Prompt interrupted")
                if player.returncode:
                    raise RuntimeError("Speaker playback failed")
            if cancelled.wait(0.6):
                return
            with lock:
                state.update(phase="listening", message="Listening for 8 seconds")
            deadline = time.monotonic() + 9
            while not cancelled.wait(0.05):
                with lock:
                    if len(buffer) == LIMIT:
                        audio = bytes(buffer)
                        voiced = speech
                        state.update(phase="processing", message="Transcribing locally")
                        break
                    if (
                        time.monotonic() - last_chunk > 0.6
                        or time.monotonic() > deadline
                    ):
                        raise RuntimeError("Microphone interrupted — repeat the check")
            else:
                return
            out = io.BytesIO()
            with wave.open(out, "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes(audio)
            with lock:
                if cancelled.is_set():
                    return
                clip = out.getvalue()
                state["clip"] = True
            pcm = (
                resample_poly(np.frombuffer(audio, dtype="<i2").astype(float), 1, 3)
                .round()
                .clip(-32768, 32767)
                .astype("<i2")
                .tobytes()
            )
            rec = KaldiRecognizer(model, 16000)
            rec.SetWords(True)
            segments = []
            for offset in range(0, len(pcm), 8000):
                if cancelled.is_set():
                    return
                if rec.AcceptWaveform(pcm[offset : offset + 8000]):
                    segments.append(json.loads(rec.Result()))
            segments.append(json.loads(rec.FinalResult()))
            transcript = " ".join(s["text"] for s in segments if s.get("text"))
            words = [w for s in segments for w in s.get("result", [])]
            with lock:
                state.update(
                    phase="done",
                    text=transcript,
                    message=interpret(transcript, words, voiced),
                )
        except Exception as exc:
            with lock:
                state.update(phase="error", message=str(exc)[:180])
        finally:
            with g["control_lock"], lock:
                if cancelled.is_set():
                    state.update(phase="idle", message="Cancelled", clip=False, text="")
                    clip = b""
                buffer.clear()
                busy = False
                g["S"]["response_hold"] = False

    @app.before_request
    def guard():
        if request.method != "POST" or not busy:
            return
        if request.path in ("/api/stop", "/api/motion/stop", "/api/response/cancel"):
            cancelled.set()
        elif request.path.startswith(
            (
                "/api/drive",
                "/api/tracking/",
                "/api/motion/start",
                "/api/test/",
                "/api/talk",
                "/api/hear",
                "/api/monitor",
                "/api/imu/",
            )
        ):
            return jsonify(error="Response check active — cancel it first"), 409

    @app.get("/api/response")
    def response_status():
        with lock:
            tracker = g["person_tracker"]
            with tracker.lock:
                seen = tracker.ready() or (
                    tracker.mode == "search" and tracker.search_result == "Person found"
                )
            return jsonify(**state, seen=seen)

    @app.post("/api/response/cancel")
    def response_cancel():
        cancelled.set()
        return jsonify(ok=True)

    @app.get("/api/response/audio")
    def response_audio():
        with lock:
            if not clip:
                abort(404)
            return send_file(io.BytesIO(clip), mimetype="audio/wav", max_age=0)

    @app.post("/api/response")
    def response_start():
        nonlocal busy, speech, clip
        with g["control_lock"], lock:
            tracker = g["person_tracker"]
            with tracker.lock:
                seen = tracker.ready() or (
                    tracker.mode == "search" and tracker.search_result == "Person found"
                )
            if busy or not seen or g["response_test_active"]() or playback_hint():
                return jsonify(
                    error="Finish tests or playback and confirm a person with YOLO"
                ), 409
            if time.monotonic() - last_chunk > 0.6:
                return jsonify(error="Enable live HEAR monitoring first"), 409
            if not MODEL.is_dir():
                return jsonify(
                    error="Install the offline English Vosk model first"
                ), 503
            g["response_stop"](reason="Operator checking response")
            g["S"]["response_hold"] = busy = True
            speech = False
            buffer.clear()
            clip = b""
            cancelled.clear()
            state.update(
                phase="loading",
                message="Preparing local recognizer",
                text="",
                clip=False,
            )
            threading.Thread(target=run, daemon=True).start()
            return jsonify(ok=True), 202

    return feed, prompting
