"""Visual following and IMU-bounded person search; operator-supervised only."""

import math
import threading
import time
from pathlib import Path
from flask import jsonify, request, send_file


def box_iou(a, b):
    """Intersection over union for two valid xyxy rectangles."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-9)


class Follower:
    def __init__(self, g):
        self.g = g
        self.lock = threading.RLock()
        self.active = False
        self.mode = "follow"
        self.search_result = ""
        self.search_phase = "idle"
        self.search_progress = 0.0
        self.search_hits = 0
        self.search_box = None
        self.box = None
        self.count = 0
        self.stamp = 0
        self.hits = 0
        self.lease = 0
        self.lost_since = None
        self.reference_box = None
        self.frame_stamp = 0
        self.holding_close = False
        self.power = 0.51 + 0.49 * 29 / 99
        self.reason = "Enable YOLO and show one person"

    def cancel(self, reason="Stopped"):
        with self.lock:
            if self.active and self.mode == "search":
                self.search_result = reason
            self.active = False
            self.lost_since = None
            self.reference_box = None
            self.holding_close = False
            self.reason = reason

    def invalidate(self):
        with self.lock:
            self.box = None
            self.hits = 0
            self.stamp = 0
            self.cancel("Camera or YOLO unavailable")

    def update(self, boxes, stamp, width=640, height=480):
        with self.lock:
            now = time.monotonic()
            if stamp <= self.frame_stamp:
                return []
            self.frame_stamp = stamp
            if self.active and self.mode == "search":
                self.count = len(boxes)
                self.search_observe(boxes, stamp, width, height)
                return []
            self.count = len(boxes)
            if self.lost_since is not None and now - self.lost_since >= 3:
                self.cancel("Person not found — press Follow again")
            if len(boxes) > 1 or now - stamp > 0.6:
                self.box = None
                self.hits = 0
                self.cancel(
                    "Multiple people — press Follow again"
                    if len(boxes) > 1
                    else "Camera frames delayed"
                )
                return []
            if not boxes:
                if self.active and self.lost_since is None:
                    self.lost_since = now
                    self.reference_box = self.box
                self.box = None
                self.hits = 0
                if self.active:
                    self.reason = "Looking for person — holding position"
                return []
            b = boxes[0]["xyxy"]
            box = [b[0] / width, b[1] / height, b[2] / width, b[3] / height]
            if (
                not all(math.isfinite(v) for v in box)
                or box[2] <= box[0]
                or box[3] <= box[1]
            ):
                self.invalidate()
                return []
            reference = self.reference_box if self.lost_since is not None else self.box
            discontinuity = reference is not None and (
                abs((box[0] + box[2] - reference[0] - reference[2]) / 2) > 0.2
                or abs((box[1] + box[3] - reference[1] - reference[3]) / 2) > 0.2
                or max(box[3] - box[1], reference[3] - reference[1])
                / max(0.01, min(box[3] - box[1], reference[3] - reference[1]))
                > 1.6
            )
            if discontinuity:
                self.hits = 0
                self.cancel("Person position changed abruptly — press Follow again")
            elif self.lost_since is None and self.stamp and stamp - self.stamp > 0.6:
                self.hits = 0
                self.cancel("Camera frames delayed — press Follow again")
            self.box, self.stamp = box, stamp
            self.hits += 1
            if self.lost_since is not None and self.hits >= 3:
                self.lost_since = None
                self.reference_box = None
                self.reason = "Person reacquired"
            return []

    def ready(self):
        return bool(
            self.box
            and self.hits >= 3
            and time.monotonic() - self.stamp <= 0.6
            and self.g["S"].get("detect")
        )

    def obstacle(self):
        s = self.g["S"]
        now = time.monotonic()
        limit = max(30, self.g["guard_limits"](self.g["CFG"]["stop_cm"])[1])
        for distance, stamp in zip(
            s.get("dist", [None, None]), s.get("sonar_ts", [None, None])
        ):
            if (
                stamp is None
                or now - stamp > 0.5
                or distance is None
                or not math.isfinite(distance)
            ):
                return "Sonar unavailable or stale"
            if distance <= limit:
                return "Obstacle too close — clear path and press Follow again"
        return ""

    def unavailable(self):
        s = self.g["S"]
        if (
            s.get("testing")
            or s.get("motion_test_pending")
            or self.g["imu"].is_calibrating()
        ):
            return "Test or IMU calibration active"
        if not self.ready():
            return "One fresh, stable person detection required"
        return self.obstacle()

    def command(self):
        with self.lock:
            if not self.active:
                return 0.0, 0.0
            if self.lost_since is not None:
                now = time.monotonic()
                state = self.g["S"]
                reason = self.obstacle()
                if not state.get("detect") or now - self.frame_stamp > 0.6:
                    reason = "Camera or YOLO unavailable"
                if (
                    state.get("testing")
                    or state.get("motion_test_pending")
                    or self.g["imu"].is_calibrating()
                ):
                    reason = "Test or calibration active"
                if now - self.lease > 0.8:
                    reason = "Operator connection lost"
                if now - self.lost_since >= 3:
                    reason = "Person not found — press Follow again"
                if reason:
                    self.cancel(reason)
                else:
                    self.reason = "Looking for person — holding position"
                return 0.0, 0.0
            if self.mode == "search":
                return self.search_command()
            reason = self.unavailable()
            if time.monotonic() - self.lease > 0.8:
                reason = "Operator connection lost"
            if reason:
                self.cancel(reason)
                return 0.0, 0.0
            x1, y1, x2, y2 = self.box
            error = (x1 + x2) / 2 - 0.5
            size = max(y2 - y1, x2 - x1)
            if size >= 0.85:
                self.holding_close = True
            elif size <= 0.78:
                self.holding_close = False
            if self.holding_close:
                self.reason = "Person close — holding position"
                return 0.0, 0.0
            if abs(error) > 0.12:
                self.reason = "Turning toward person"
                return (
                    (self.power, -self.power)
                    if error > 0
                    else (-self.power, self.power)
                )
            self.reason = "Following person slowly"
            turn = max(-0.06, min(0.06, error * 0.5))
            return min(1.0, max(0.51 + 0.49 * 29 / 99, self.power + turn)), min(
                1.0, max(0.51 + 0.49 * 29 / 99, self.power - turn)
            )

    def search_unavailable(self):
        now = time.monotonic()
        s = self.g["S"]
        if (
            s.get("testing")
            or s.get("motion_test_pending")
            or self.g["imu"].is_calibrating()
        ):
            return "Test or IMU calibration active"
        if not s.get("detect") or now - self.frame_stamp > 1.5:
            return "Enable YOLO and wait for fresh camera results"
        imu = self.g["imu"].snapshot()
        yaw = imu.get("yaw_deg")
        if (
            not imu.get("valid")
            or not imu.get("yaw_valid")
            or not isinstance(yaw, (int, float))
            or not math.isfinite(yaw)
        ):
            return "Calibrate IMU before searching"
        return self.obstacle().replace("press Follow again", "restart search")

    def start_search(self):
        reason = self.search_unavailable()
        if reason:
            return reason
        self.cancel()
        now = time.monotonic()
        self.mode = "search"
        self.search_result = ""
        self.box = None
        self.hits = 0
        self.stamp = 0
        self.active = True
        self.lease = now
        self.search_started = now
        self.search_phase = "observe"
        self.phase_started = now
        self.search_origin = self.g["imu"].snapshot()["yaw_deg"]
        self.step_origin = self.search_origin
        self.search_progress = 0.0
        self.search_hits = 0
        self.search_frames = 0
        self.search_box = None
        self.reason = "Searching — checking view"
        return ""

    def search_observe(self, boxes, stamp, width, height):
        # Only unique frames captured after the chassis has settled count.
        if (
            self.search_phase != "observe"
            or stamp < self.phase_started + 0.35
            or time.monotonic() - stamp > 1.5
        ):
            return
        self.search_frames += 1
        candidates = []
        for b in boxes:
            xy = b.get("xyxy", [])
            if len(xy) != 4 or not all(math.isfinite(v) for v in xy):
                continue
            x1, y1, x2, y2 = xy
            if x2 > x1 and y2 > y1:
                candidates.append([x1 / width, y1 / height, x2 / width, y2 / height])
        if not candidates:
            self.search_hits = 0
            self.search_box = None
            return
        previous = self.search_box

        def overlap(box):
            return box_iou(previous, box) if previous is not None else 0.0

        target = (
            max(candidates, key=overlap)
            if previous is not None
            else max(candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        )
        self.search_hits = (
            self.search_hits + 1
            if previous is not None and overlap(target) >= 0.3
            else 1
        )
        self.search_box = target

    def search_command(self):
        now = time.monotonic()
        reason = self.search_unavailable()
        if now - self.lease > 0.8:
            reason = "Operator connection lost"
        if now - self.search_started > 60:
            reason = "Search time limit reached"
        if reason:
            self.cancel(reason)
            return 0.0, 0.0
        yaw = self.g["imu"].snapshot()["yaw_deg"]
        # IMU yaw is continuous, not wrapped to +/-180 degrees.
        if yaw is None or not math.isfinite(yaw):
            self.cancel("IMU unavailable")
            return 0.0, 0.0
        self.search_progress = min(360.0, abs(yaw - self.search_origin))
        if self.search_phase == "observe":
            if self.search_hits >= 3:
                self.cancel("Person found")
                return 0.0, 0.0
            elapsed = now - self.phase_started
            if elapsed < 1.5 or self.search_frames < 3:
                if elapsed > 4:
                    self.cancel("Too few camera results — search stopped")
                return 0.0, 0.0
            if self.search_progress >= 355:
                self.cancel("No person found — scan complete")
                return 0.0, 0.0
            self.search_phase = "turn"
            self.phase_started = now
            self.step_origin = yaw
            self.step_target = min(25.0, 360.0 - self.search_progress)
            self.reason = "Searching — turning"
        if self.search_phase == "turn":
            turned = abs(yaw - self.step_origin)
            elapsed = now - self.phase_started
            if turned >= self.step_target:
                self.search_phase = "observe"
                self.phase_started = now
                self.search_hits = self.search_frames = 0
                self.search_box = None
                self.reason = "Searching — checking view"
                return 0.0, 0.0
            if elapsed > 1.5 or (elapsed > 0.7 and turned < 3):
                self.cancel("Turn did not reach target — check motion and IMU")
                return 0.0, 0.0
            power = self.g["CFG"].get("turn_power", 0.78)
            # Break static friction only at the beginning of a pivot.
            if elapsed < 0.25 and turned < 4 and self.step_target >= 10:
                power = min(1.0, power + 0.14)
            return power, -power
        return 0.0, 0.0


def install(g):
    f = Follower(g)
    g["person_tracker"] = f
    app = g["app"]

    @app.before_request
    def manual_override():
        if request.method == "POST" and (
            request.path
            in (
                "/api/drive",
                "/api/stop",
                "/api/settings",
                "/api/detect",
                "/api/safety",
                "/api/imu/calibrate",
                "/api/imu/zero",
                "/api/motion/start",
            )
            or request.path.startswith("/api/test/")
        ):
            f.cancel("Manual control or settings override")

    @app.get("/api/tracking")
    def tracking_status():
        with f.lock:
            state = g["S"]
            stamp = state.get("motor_command_at", 0)
            age = time.monotonic() - stamp if stamp else None
            reason = f.unavailable()
            return jsonify(
                active=f.active,
                mode=f.mode,
                search_blocked=f.search_unavailable(),
                search_progress=round(f.search_progress),
                search_result=f.search_result,
                ready=f.ready(),
                count=f.count,
                reason=f.reason,
                start_blocked=reason,
                power=f.power,
                output_fresh=age is not None and age < 0.3,
                motor_command_age_ms=round(age * 1000) if age is not None else None,
                applied_drive=state.get("applied_drive", [0, 0]),
                requested_drive=state.get("follow_requested", [0, 0]),
                max_power=g["CFG"]["max_speed"],
            )

    @app.post("/api/tracking/follow")
    def follow_control():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or body.get("action") not in (
            "start",
            "stop",
            "heartbeat",
        ):
            return jsonify(error="Invalid action"), 400
        with g["control_lock"]:
            with f.lock:
                if body["action"] == "stop":
                    f.cancel("Stopped by operator")
                elif body["action"] == "start":
                    power = body.get("power", 0.51 + 0.49 * 29 / 99)
                    if (
                        type(power) not in (int, float)
                        or not math.isfinite(power)
                        or not (0.51 + 0.49 * 29 / 99) <= power <= 1.0
                    ):
                        return jsonify(error="Invalid follow speed"), 400
                    if f.active and f.mode == "search":
                        return jsonify(error="Stop search before following"), 409
                    f.power = float(power)
                    reason = f.unavailable()
                    if reason:
                        return jsonify(error=reason), 409
                    g["S"].update(l=0.0, r=0.0, t=0.0)
                    g["minimap"].invalidate(
                        "Automatic following uses uncalibrated variable speeds"
                    )
                    f.mode = "follow"
                    f.active = True
                    f.lease = time.monotonic()
                elif f.active and f.mode == "follow":
                    f.lease = time.monotonic()
        return jsonify(ok=True, active=f.active)

    @app.post("/api/tracking/search")
    def search_control():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or body.get("action") not in (
            "start",
            "stop",
            "heartbeat",
        ):
            return jsonify(error="Invalid action"), 400
        with g["control_lock"]:
            with f.lock:
                action = body["action"]
                if action == "start":
                    if f.active:
                        return jsonify(
                            error="Stop current automatic movement first"
                        ), 409
                    reason = f.start_search()
                    if reason:
                        return jsonify(error=reason), 409
                    g["S"].update(l=0.0, r=0.0, t=0.0)
                    g["minimap"].invalidate(
                        "Search turns are not calibrated for the beta map"
                    )
                elif f.mode == "search":
                    if action == "stop":
                        f.cancel("Search stopped by operator")
                    elif f.active:
                        f.lease = time.monotonic()
        return jsonify(ok=True, active=f.active, mode=f.mode)

    @app.get("/tracking.js")
    def tracking_script():
        return send_file(Path(g["HERE"]) / "dashboard/tracking.js")
