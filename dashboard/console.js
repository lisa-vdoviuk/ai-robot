const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

const post = (u, b) =>
  fetch(u, {
    signal: AbortSignal.timeout(2500),
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(b || {}),
  }).then((r) => r.json());

const log = (el, text, className) => {
  const e = document.createElement("div");
  e.className = className || "";
  e.textContent = new Date().toLocaleTimeString() + "  " + text;
  $(el).prepend(e);
  while ($(el).children.length > 100) $(el).lastChild.remove();
};

/* Navigation */
function recordMission(message) {
  if (document.body.dataset.page !== "mission" || document.hidden) return;
  const list = $("#missionEvents");
  const item = document.createElement("li");
  item.textContent = new Date().toLocaleTimeString([], { hour12: false }) + "  " + message;
  list.prepend(item);
  if (list.children.length > 30) list.lastChild.remove();
}
$("#clearMission").onclick = () => {
  $("#missionEvents").replaceChildren();
  $("#missionCapture").hidden = true;
  $("#missionCapture").open = false;
  $("#missionFrame").width = 0;
};
function captureMissionFrame() {
  const img = $("#vidA");
  if (document.body.dataset.page !== "mission" || document.hidden || !img.naturalWidth) return;
  const canvas = $("#missionFrame");
  canvas.width = Math.min(640, img.naturalWidth);
  canvas.height = Math.round((canvas.width * img.naturalHeight) / img.naturalWidth);
  canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  $("#missionCapture").hidden = false;
}
function nav() {
  let page = (location.hash || "#mission").slice(1);
  if (page !== "mission" && !document.getElementById(page)?.classList.contains("page"))
    page = "mission";
  const surface = page === "mission" ? "operate" : page;
  $("#viewLabel").textContent = page === "mission" ? "MISSION" : "TEST DASHBOARD";
  $(".brand small").textContent =
    page === "mission" ? "Mission" : page === "operate" ? "Test dashboard" : "Operator console";
  document.body.dataset.page = page;
  $("#navigation").close();
  $("#menuToggle").setAttribute("aria-expanded", "false");
  if (surface !== "operate") $("#mapOverlay").close();
  if (document.hidden) {
    ["vidA", "vidB"].forEach((id) => $("#" + id).removeAttribute("src"));
    return;
  }
  $$(".page").forEach((x) => x.classList.toggle("on", x.id === surface));
  $$("nav a").forEach((a) => a.classList.toggle("on", a.dataset.p === page));
  for (const [id, active] of [
    ["vidA", surface === "operate"],
    ["vidB", page === "tests"],
  ]) {
    const img = $("#" + id);
    if (active) {
      if (!img.getAttribute("src")) img.src = "/video";
    } else img.removeAttribute("src");
  }
  $$("iframe[data-src]").forEach((f) => {
    const active = f.closest(".page").id === page;
    if (active && !f.getAttribute("src")) f.src = f.dataset.src;
    if (!active) f.removeAttribute("src");
  });
}
addEventListener("hashchange", nav);
nav();

/* Driving */
const keys = new Set();
const map = {
  ArrowUp: "up",
  w: "up",
  ArrowDown: "down",
  s: "down",
  ArrowLeft: "left",
  a: "left",
  ArrowRight: "right",
  d: "right",
};
let speed = 0.3;
const motorPower = (v) =>
  v === 0 ? 0 : Math.sign(v) * (0.51 + (0.49 * (Math.max(30, Math.abs(v) * 100) - 1)) / 99);
let last = "0,0";

const kk = (e) => map[e.key.length > 1 ? e.key : e.key.toLowerCase()];

function vec() {
  const y = keys.has("up") - keys.has("down");
  const x = keys.has("right") - keys.has("left");
  const l = y + x,
    r = y - x;
  const m = Math.max(1, Math.abs(l), Math.abs(r));
  return [motorPower((l / m) * speed), motorPower((r / m) * speed)];
}
const mark = () => {
  $$(".pad button").forEach((b) => {
    b.classList.toggle("on", keys.has(b.dataset.k));
  });
};
const halt = () => {
  keys.clear();
  mark();
  post("/api/stop").catch(() => {});
};

addEventListener("keydown", (e) => {
  if ($("#faceEnroll").open && e.code !== "Space") return;
  if (e.target.matches("input, textarea, select") || e.target.isContentEditable) return;
  if (e.code === "Space") {
    e.preventDefault();
    halt();
    return;
  }
  if (e.key.toLowerCase() === "t" && !e.repeat) {
    talk(true);
    return;
  }
  if (e.target.matches("input, textarea, select") || e.target.isContentEditable) return;
  const k = kk(e);
  if (k) {
    e.preventDefault();
    keys.add(k);
    mark();
  }
});
addEventListener("keyup", (e) => {
  if (e.key.toLowerCase() === "t") {
    talk(false);
    return;
  }
  const k = kk(e);
  if (k) {
    keys.delete(k);
    mark();
  }
});
addEventListener("hashchange", () => {
  halt();
  talk(false);
});
for (const id of ["vidA", "vidB"]) {
  $("#" + id).addEventListener("error", () => {
    $("#" + id).removeAttribute("src");
    setTimeout(nav, 3000);
  });
}
addEventListener("blur", () => {
  halt();
  talk(false);
});
document.addEventListener("visibilitychange", () => {
  nav();
  if (document.hidden) {
    halt();
    talk(false);
  }
});

$$(".pad button").forEach((b) => {
  b.addEventListener("pointerdown", () => {
    keys.add(b.dataset.k);
    mark();
  });
  ["pointerup", "pointerleave", "pointercancel"].forEach((event) => {
    b.addEventListener(event, () => {
      keys.delete(b.dataset.k);
      mark();
    });
  });
});

let drivePending = false;
setInterval(() => {
  if (drivePending) return;
  const [l, r] = vec();
  const value = l + "," + r;
  if (l || r || value !== last) {
    drivePending = true;
    post("/api/drive", { l, r })
      .catch(() => {
        keys.clear();
        mark();
      })
      .finally(() => {
        drivePending = false;
      });
    last = value;
  }
}, 100);

$$(".stop").forEach(
  (b) =>
    (b.onclick = async () => {
      keys.clear();
      mark();
      b.textContent = "Stopping...";
      try {
        const res = await fetch("/api/shutdown", {
          method: "POST",
          headers: { "X-Robot-Action": "shutdown" },
        });
        if (!res.ok) throw Error();
        b.textContent = "Shutdown requested";
      } catch {
        halt();
        b.textContent = "STOP server (retry)";
      }
    }),
);
$$(".speed").forEach((slider) => {
  slider.oninput = (e) => {
    speed = e.target.value / 100;
    $$(".speed").forEach((x) => (x.value = e.target.value));
    $$("[data-f=spv]").forEach((x) => (x.textContent = e.target.value));
  };
});
$$(".safety").forEach((c) => {
  c.onchange = (e) => post("/api/safety", { on: e.target.checked });
});
$("#det").onchange = async (e) => {
  const r = await post("/api/detect", { on: e.target.checked });
  if (!r.ok) log("#elog", r.msg, "bad");
  poll();
};

/* Module tests */
$$("[data-t]").forEach((b) => {
  b.onclick = async () => {
    log("#tlog", "Test: " + b.textContent + " ...");
    b.disabled = true;
    try {
      const r = await post("/api/test/" + b.dataset.t);
      log("#tlog", r.msg, r.ok ? "ok" : "bad");
    } catch (e) {
      log("#tlog", "no connection to the robot", "bad");
    }
    b.disabled = false;
  };
});

/* IMU */
let imuBusy = false;
$$("[data-imu]").forEach((b) => {
  b.onclick = async () => {
    if (imuBusy) return;
    imuBusy = true;
    const fromMap = b.id === "mapCalibrate";
    if (fromMap) {
      b.disabled = true;
      $("#mapImuStatus").textContent = "Starting calibration. Keep the robot still.";
    }
    keys.clear();
    mark();
    try {
      if (fromMap) {
        const stop = await post("/api/stop");
        if (!stop.ok) throw Error(stop.msg || "Could not stop the robot");
      }
      const r = await post("/api/imu/" + b.dataset.imu);
      if (fromMap) $("#mapImuStatus").textContent = r.msg || r.error || "Calibration unavailable";
      log("#elog", r.msg, r.ok ? "ok" : "bad");
      log("#tlog", r.msg, r.ok ? "ok" : "bad");
    } catch (e) {
      if (fromMap)
        $("#mapImuStatus").textContent =
          "Could not confirm calibration. Check the connection and IMU status.";
      log("#elog", "IMU: no connection", "bad");
    } finally {
      imuBusy = false;
      poll();
    }
  };
});

function renderCalibration(m) {
  m = m || {};
  const running = m.calibration === "running";
  const mapStatus = $("#mapImuStatus");
  if (running) {
    mapStatus.textContent = "Calibrating " + m.progress + "% — keep the robot still.";
  } else if (m.calibration === "failed") {
    mapStatus.textContent =
      m.calibration_error || "Calibration failed. Keep the robot still and retry.";
  } else if (mapStatus.dataset.previous === "running" && m.calibration === "ready" && m.yaw_valid) {
    mapStatus.textContent = "IMU calibrated. Heading zeroed. Select Reset map to start a new path.";
  }
  if (m.calibration) mapStatus.dataset.previous = m.calibration;
  if (running) {
    keys.clear();
    mark();
  }
  const vector = (v) => (Array.isArray(v) ? v.map((x) => Number(x).toFixed(4)).join(" / ") : "-");

  const fields = {
    imu_cal: (m.calibration || "unavailable") + (running ? " " + m.progress + "%" : ""),
    imu_bias: vector(m.bias_dps),
    imu_corrected: m.valid ? vector(m.corrected_dps) : "-",
    imu_std: vector(m.gyro_std_dps),
    imu_cal_info:
      (m.sample_count || 0) +
      " / " +
      (m.calibration_temp_c == null ? "-" : m.calibration_temp_c.toFixed(1) + " °C"),
    imu_yaw: m.valid && m.yaw_valid ? m.yaw_deg.toFixed(2) + "° / " + m.yaw_elapsed_s + " s" : "-",
    imu_cal_error: m.calibration_error || "",
  };
  for (const k in fields) {
    $$("[data-f=" + k + "]").forEach((e) => (e.textContent = fields[k]));
  }
  $$("[data-imu]").forEach((b) => {
    b.disabled = imuBusy || running || !m.valid || (b.dataset.imu === "zero" && !m.bias_dps);
  });
}

function renderImu(m) {
  renderCalibration(m);
  m = m || {};
  const valid = !!m.valid;
  const vector = (v) =>
    valid && Array.isArray(v) ? v.map((x) => Number(x).toFixed(3)).join(" / ") : "-";

  const fields = {
    imu_state: m.status || "unavailable",
    imu_address: m.address ? m.bus + " / " + m.address : "-",
    imu_accel: vector(m.accel_g),
    imu_gyro: vector(m.gyro_dps),
    imu_norm: valid ? Number(m.accel_norm_g).toFixed(3) : "-",
    imu_temp: valid ? Number(m.temp_c).toFixed(1) + " °C" : "-",
    imu_age: m.age_ms == null ? "-" : m.age_ms + " ms",
    imu_error: m.error || "",
  };
  for (const k in fields) {
    $$("[data-f=" + k + "]").forEach((e) => (e.textContent = fields[k]));
  }
}

/* Live status */
let prevAlert = "";
let prevBlocked = "";
let prevErr = "";

let statusPolling = false;
async function poll() {
  if (statusPolling || document.hidden) return;
  statusPolling = true;
  try {
    const response = await fetch("/api/status", {
      signal: AbortSignal.timeout(2500),
      cache: "no-store",
    });
    if (!response.ok) throw Error("HTTP " + response.status);
    const s = await response.json();
    renderImu(s.imu);
    $("#link").textContent = "Connected";
    document.body.dataset.connection = "online";
    $("#link").className = "";

    const fields = {
      fps: s.cam ? s.fps : "off",
      det_fps: s.detect ? s.det_fps : "-",
      infer_ms: s.detect ? s.infer_ms : "-",
      det_state: s.det_state,
      temp: s.temp ? s.temp + " °C" : "-",
      cpu: s.cpu == null ? "Measuring…" : s.cpu + " %",
      battery: s.battery?.available
        ? `Battery ${s.battery.percent}%${s.battery.charging ? " · charging" : ""}`
        : "Battery unavailable",
      battery_detail: s.battery?.available
        ? `${s.battery.voltage.toFixed(2)} V · ${s.battery.current_ma} mA`
        : s.battery?.error || "Waiting for UPS",
      mem: s.mem + " %",
      thr: s.power_status || s.throttled || "-",
      drv: s.testing ? "test running" : s.applied_drive.map((v) => v.toFixed(1)).join(" / "),
      voice: s.talking ? "transmitting" : "idle",
      front_cm: s.front_cm ?? "-",
      rear_cm: s.rear_cm ?? "-",
      sc: s.brake_cm,
      startClear: s.start_cm,
    };
    for (const k in fields) {
      $$("[data-f=" + k + "]").forEach((e) => (e.textContent = fields[k]));
    }

    [
      ["front", s.front_cm],
      ["rear", s.rear_cm],
    ].forEach(([side, distance]) => {
      const bar = $('[data-b="' + side + '"]');
      bar.style.width = Math.min(distance || 0, 100) + "%";
      bar.className = distance != null && distance <= s.brake_cm ? "near" : "";
    });

    $("#warn").style.display = s.blocked ? "block" : "none";
    const blockedKey = s.blocked ? (s.blocked_by || []).join(",") : "";
    const blockedText =
      blockedKey === "front"
        ? "Forward blocked. Release controls and check front clearance."
        : blockedKey === "rear"
          ? "Reverse blocked. Release controls and check rear clearance."
          : "Front and rear obstacles: movement blocked";
    $("#warn").textContent = blockedText;

    const alertText = s.alert.join(" + ");
    $("#alert").style.display = alertText ? "block" : "none";
    $("#alert").textContent = alertText.toUpperCase() + " DETECTED";

    if (alertText !== prevAlert) {
      if (alertText) log("#elog", "Detected: " + alertText, "warn");
      prevAlert = alertText;
    }
    if (s.talk_err && s.talk_err !== prevErr) {
      log("#elog", "Speaker error: " + s.talk_err, "bad");
      prevErr = s.talk_err;
    }
    if (blockedKey && blockedKey !== prevBlocked) {
      log("#elog", blockedText, "warn");
    }
    prevBlocked = blockedKey;
    $("#det").checked = s.detect;
    $$(".safety").forEach((c) => (c.checked = s.safety));
  } catch (e) {
    $("#link").textContent = "Connection lost";
    $$("[data-f=battery]").forEach((e) => (e.textContent = "Battery unavailable"));
    document.body.dataset.connection = "offline";
    $("#link").className = "off";
    renderImu({
      status: "connection lost",
      error: "No current server data",
    });
    keys.clear();
    mark();
  } finally {
    statusPolling = false;
  }
}
setInterval(poll, 500);
poll();

/* Settings */
const SPEC = [
  [
    "stop_cm",
    "Desired clearance (cm)",
    5,
    100,
    1,
    "Brake at clearance + 10 cm (minimum 20 cm). Start needs 5 cm more. Release controls after a block.",
  ],
  [
    "watchdog",
    "Lost-connection stop (s)",
    0.2,
    2,
    0.1,
    "Motors stop if no command arrives for this long.",
  ],
  ["max_speed", "Maximum motor speed", 0.6, 1, 0.05, "Caps the motor power for all driving."],
  [
    "turn_power",
    "Find person turn power",
    0.6,
    1,
    0.01,
    "Starts up to 0.14 higher for the first 4° or 250 ms, capped by maximum motor speed.",
  ],
  [
    "trim_l",
    "Left motor trim",
    0.5,
    1.5,
    0.01,
    "Tune left and right trim until the robot drives straight.",
  ],
  ["trim_r", "Right motor trim", 0.5, 1.5, 0.01, ""],
  [
    "det_conf",
    "Detection confidence",
    0.1,
    0.9,
    0.05,
    "Lower finds more people but gives more false alarms.",
  ],
  [
    "confirm",
    "Frames to confirm a detection",
    1,
    10,
    1,
    "Consecutive frames needed before an alert is raised.",
  ],
  [
    "imgsz",
    "Detector input size (px)",
    160,
    640,
    32,
    "Smaller is faster, larger sees small or distant objects better.",
  ],
  [
    "talk_gain",
    "Talk volume gain",
    0.5,
    4,
    0.1,
    "Amplifies your voice before it plays on the robot.",
  ],
  ["swap", "Swap left and right motors", null, null, null, "Use if steering is mirrored."],
  [
    "flip_camera",
    "Rotate camera 180 degrees",
    null,
    null,
    null,
    "Applies after restarting the server.",
  ],
];

async function loadSettings() {
  const { cfg, defaults } = await (await fetch("/api/settings")).json();
  gain = +cfg.talk_gain || 1;
  $("#sform").innerHTML = "";

  SPEC.forEach(([key, label, min, max, step, help]) => {
    const row = document.createElement("label");
    row.style.margin = "14px 0";
    row.innerHTML =
      min === null
        ? `<input type="checkbox" ${cfg[key] ? "checked" : ""}>
         ${label}<br><small>${help}</small>`
        : `${label}: <b>${cfg[key]}</b>
         <small>(default ${defaults[key]})</small>
         <input type="range" min="${min}" max="${max}"
                step="${step}" value="${cfg[key]}" style="width:100%">
         <small>${help}</small>`;

    const input = row.querySelector("input");
    if (key === "imgsz") {
      input.value = 320;
      input.disabled = true;
      row.querySelector("b").textContent = "320 (baseline fixed)";
    }
    input.oninput = () => {
      if (min !== null) row.querySelector("b").textContent = input.value;
    };
    input.onchange = async () => {
      const result = await post("/api/settings", {
        [key]: min === null ? input.checked : +input.value,
      });
      gain = +result.cfg.talk_gain || 1;
      $("#saved").textContent = "Saved " + new Date().toLocaleTimeString();
    };
    $("#sform").append(row);
  });
}
$("#reset").onclick = async () => {
  await post("/api/settings", { reset: true });
  loadSettings();
};
loadSettings();

/* Mini Map: drawing never sends motor commands. */
let mapPolling = false;

function drawMap(m) {
  const canvas = $("#mapCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width,
    h = canvas.height,
    pad = 38;
  const pts = m.points.length ? m.points : [[0, 0, "start"]];
  let xmin = -50,
    xmax = 50,
    ymin = -50,
    ymax = 50;

  pts.forEach((p) => {
    xmin = Math.min(xmin, p[0]);
    xmax = Math.max(xmax, p[0]);
    ymin = Math.min(ymin, p[1]);
    ymax = Math.max(ymax, p[1]);
  });

  const scale = Math.min((w - pad * 2) / (xmax - xmin), (h - pad * 2) / (ymax - ymin));
  const X = (x) => w / 2 + (x - (xmin + xmax) / 2) * scale;
  const Y = (y) => h / 2 - (y - (ymin + ymax) / 2) * scale;

  ctx.clearRect(0, 0, w, h);

  const grid = Math.pow(10, Math.floor(Math.log10(55 / scale)));
  const step = grid * (grid * scale < 25 ? 5 : 1);
  ctx.strokeStyle = "#242424";
  ctx.lineWidth = 1;

  for (let x = Math.ceil(xmin / step) * step; x <= xmax; x += step) {
    ctx.beginPath();
    ctx.moveTo(X(x), pad);
    ctx.lineTo(X(x), h - pad);
    ctx.stroke();
  }
  for (let y = Math.ceil(ymin / step) * step; y <= ymax; y += step) {
    ctx.beginPath();
    ctx.moveTo(pad, Y(y));
    ctx.lineTo(w - pad, Y(y));
    ctx.stroke();
  }

  ctx.lineWidth = 2.5;
  for (let i = 1; i < pts.length; i++) {
    ctx.strokeStyle = pts[i][2] === "reverse" ? "#f5b82e" : "#35d07f";
    ctx.beginPath();
    ctx.moveTo(X(pts[i - 1][0]), Y(pts[i - 1][1]));
    ctx.lineTo(X(pts[i][0]), Y(pts[i][1]));
    ctx.stroke();
  }

  ctx.fillStyle = "#ececec";
  ctx.font = "13px system-ui";
  ctx.fillText("0", X(0) + 7, Y(0) - 7);
  ctx.fillRect(X(0) - 3, Y(0) - 3, 6, 6);
  ctx.fillText("Grid: " + step.toFixed(0) + " cm · X → · Y ↑", 12, h - 10);

  ctx.save();
  ctx.translate(X(m.x_cm), Y(m.y_cm));
  ctx.rotate((-m.heading_deg * Math.PI) / 180);
  ctx.fillStyle = m.valid ? "#ff6a1a" : "#ff4545";
  ctx.beginPath();
  ctx.moveTo(13, 0);
  ctx.lineTo(-9, -8);
  ctx.lineTo(-5, 0);
  ctx.lineTo(-9, 8);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  $("#mapPose").textContent =
    `X ${m.x_cm.toFixed(1)} cm · Y ${m.y_cm.toFixed(1)} cm · ` +
    `angle ${m.heading_deg.toFixed(1)}° · path ${m.distance_cm.toFixed(1)} cm`;

  $("#mapMessage").textContent = m.reason;
  $("#mapMessage").style.color = m.valid ? "var(--go)" : "var(--amb)";
}

async function pollMap() {
  if (mapPolling || document.hidden || !$("#mapOverlay").open) return;
  mapPolling = true;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 2000);

  try {
    const response = await fetch("/api/map/status", {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!response.ok) throw Error("HTTP " + response.status);
    drawMap(await response.json());
  } catch (error) {
    $("#mapMessage").textContent = "No fresh map data. Showing the last received path.";
    $("#mapMessage").style.color = "var(--bad)";
  } finally {
    clearTimeout(timeout);
    mapPolling = false;
  }
}

$("#mapReset").onclick = async () => {
  keys.clear();
  mark();
  $("#mapReset").disabled = true;
  try {
    await post("/api/stop");
    const result = await post("/api/map/reset");
    if (!result.ok) throw Error(result.msg);
    await pollMap();
  } catch (error) {
    $("#mapMessage").textContent = error.message;
  } finally {
    $("#mapReset").disabled = false;
  }
};

setInterval(pollMap, 1000);
pollMap();

/* Presentation shell: keep existing controls and endpoints. */
const drawer = $("#navigation"),
  mapWindow = $("#mapOverlay");
$("#menuToggle").onclick = () => {
  halt();
  talk(false);
  drawer.showModal();
  $("#menuToggle").setAttribute("aria-expanded", "true");
};
$("#closeMenu").onclick = () => drawer.close();
drawer.addEventListener("close", () => {
  $("#menuToggle").setAttribute("aria-expanded", "false");
  $("#menuToggle").focus();
});
drawer.addEventListener("click", (e) => {
  if (e.target === drawer) {
    const r = drawer.getBoundingClientRect();
    if (e.clientX > r.right || e.clientY > r.bottom) drawer.close();
  }
});
$("#openMap").onclick = () => {
  if (mapWindow.open) {
    mapWindow.close();
    return;
  }
  mapWindow.show();
  pollMap();
};
$("#closeMap").onclick = () => {
  mapWindow.close();
  $("#openMap").focus();
};
addEventListener(
  "keydown",
  (e) => {
    if (e.key === "Escape" && mapWindow.open) {
      mapWindow.close();
      $("#openMap").focus();
    }
    if (drawer.open && e.code !== "Space" && e.key !== "Escape") {
      e.stopImmediatePropagation();
    }
  },
  true,
);
$$(".pad button").forEach((b) => {
  b.setAttribute(
    "aria-label",
    { up: "Drive forward", down: "Drive backward", left: "Turn left", right: "Turn right" }[
      b.dataset.k
    ],
  );
});
