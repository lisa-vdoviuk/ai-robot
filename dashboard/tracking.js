(() => {
  const host = document.getElementById("speechHost");
  if (!host) return;
  const panel = document.createElement("section");
  panel.className = "mission";
  panel.innerHTML = `<h2>Person search</h2><button id="searchStart" disabled>Find person</button><p id="searchStatus" role="status"></p><small>Search turns in place, pauses and checks the camera. Clear space around the entire robot is required; front/rear sonars cannot see side obstacles.</small><div class="test-follow"><hr><button id="followStart" disabled>Follow person</button> <button id="followStop">Stop following</button><label>Follow speed <input id="followPower" type="range" min="30" max="100" value="30"><b id="followSpeedValue">30%</b></label><p id="followOutput"></p><p id="followStatus" role="status">Connecting…</p><small>One person only. Slow, supervised movement in a clear area. Brief target loss: stop and look for up to 3 seconds. Resume after three matching detections. Multiple people or timeout require Follow again.</small></div>`;
  host.appendChild(panel);
  const start = panel.querySelector("#followStart"),
    stop = panel.querySelector("#followStop"),
    status = panel.querySelector("#followStatus");
  const power = panel.querySelector("#followPower"),
    output = panel.querySelector("#followOutput");
  power.oninput = () => {
    panel.querySelector("#followSpeedValue").textContent = power.value + "%";
  };
  const searchStart = panel.querySelector("#searchStart"),
    searchStatus = panel.querySelector("#searchStatus");
  let active = false,
    busy = false,
    mode = "follow";
  stop.textContent = "Stop automatic movement";
  async function api(action, target = mode) {
    const ctrl = new AbortController(),
      timer = setTimeout(() => ctrl.abort(), 1500);
    try {
      const response = await fetch(action ? `/api/tracking/${target}` : "/api/tracking", {
        method: action ? "POST" : "GET",
        cache: "no-store",
        signal: ctrl.signal,
        ...(action
          ? {
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(
                action === "start"
                  ? { action, power: 0.51 + (0.49 * (Number(power.value) - 1)) / 99 }
                  : { action },
              ),
            }
          : {}),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Automatic movement request failed");
      return data;
    } finally {
      clearTimeout(timer);
    }
  }
  async function change(action, target = mode) {
    busy = true;
    start.disabled = true;
    searchStart.disabled = true;
    try {
      const s = await api(action, target);
      active = s.active;
      mode = s.mode || target;
    } catch (e) {
      active = false;
      status.textContent = e.message;
      if (target === "search") {
        searchStatus.textContent = e.message;
        recordMission(e.message);
      }
    } finally {
      busy = false;
    }
  }
  searchStart.onclick = () => change("start", "search");
  start.onclick = () => change("start", "follow");
  stop.onclick = () => change("stop");
  function leave() {
    active = false;
    fetch(`/api/tracking/${mode}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "stop" }),
      keepalive: true,
    }).catch(() => {});
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) leave();
  });
  window.addEventListener("pagehide", leave);
  let searchWasActive = false;
  async function poll() {
    try {
      if (active && !document.hidden && !busy) await api("heartbeat");
      const s = await api();
      if (!busy) {
        active = s.active;
        mode = s.mode || "follow";
        const searching = active && mode === "search";
        if (searching && !searchWasActive) recordMission("Search started");
        if (!searching && searchWasActive) recordMission(s.search_result || "Search stopped");
        searchWasActive = searching;
        searchStart.disabled = active || !!s.search_blocked || document.hidden;
        searchStatus.textContent =
          mode === "search"
            ? `${s.active ? s.reason : s.search_result || s.reason} · Scan ${s.search_progress}° / 360°`
            : s.search_blocked || "Ready to search";
        start.disabled = active || !s.ready || !!s.start_blocked || document.hidden;
        power.disabled = active;
        status.textContent =
          mode === "search"
            ? "Follow can be started separately after search stops."
            : active
              ? s.reason
              : s.start_blocked || `${s.reason}. Press Follow to start.`;
        const percent = (values) =>
          values
            .map(
              (v) =>
                `${v === 0 ? 0 : Math.sign(v) * Math.max(1, Math.round(1 + ((Math.abs(v) - 0.51) / 0.49) * 99))}%`,
            )
            .join(" / ");
        output.textContent = s.output_fresh
          ? `Drive L/R: ${percent(s.applied_drive)} · Requested: ${percent(s.requested_drive)}`
          : "Motor control updates unavailable";
      }
    } catch (e) {
      active = false;
      start.disabled = true;
      searchStart.disabled = true;
      searchStatus.textContent = "Connection unavailable — search will stop";
      status.textContent = "Connection unavailable — following will stop";
      output.textContent = "Motor command unknown";
    } finally {
      setTimeout(poll, 200);
    }
  }
  poll();
})();

(() => {
  const host = document.getElementById("speechHost");
  if (!host) return;
  const panel = document.createElement("section");
  panel.className = "mission";
  panel.innerHTML =
    '<h2>Voice response</h2><button class="ask" disabled>Check for response</button> <button class="cancel" disabled>Cancel</button><p role="status">Connecting…</p><p class="transcript"></p><audio controls hidden></audio>';
  host.appendChild(panel);
  const ask = panel.querySelector(".ask"),
    cancel = panel.querySelector(".cancel");
  const message = panel.querySelector("[role=status]"),
    audio = panel.querySelector("audio");
  let error = "",
    pending = false,
    lastPhase = null;
  async function action(path) {
    if (pending) return;
    pending = true;
    ask.disabled = true;
    error = "";
    try {
      const res = await fetch("/api/response" + path, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw Error(data.error || "Request failed");
      if (!path) {
        audio.pause();
        audio.removeAttribute("src");
        audio.hidden = true;
      }
    } catch (e) {
      error = e.message;
    } finally {
      pending = false;
    }
  }
  ask.onclick = () => action("");
  cancel.onclick = () => action("/cancel");
  async function refresh() {
    try {
      if (document.hidden) return;
      const res = await fetch("/api/response", { cache: "no-store" });
      if (!res.ok) throw Error();
      const s = await res.json();
      if (lastPhase !== null && s.phase !== lastPhase) {
        if (s.phase === "done" || s.phase === "error") recordMission(s.message);
        if (s.phase === "listening") recordMission("Listening for reply");
      }
      lastPhase = s.phase;
      const busy = ["loading", "prompt", "listening", "processing"].includes(s.phase);
      ask.disabled = busy || pending || !s.seen;
      cancel.disabled = !busy;
      message.textContent =
        error || (s.phase === "idle" && !s.seen ? "Confirm a person with YOLO first" : s.message);
      panel.querySelector(".transcript").textContent = s.text ? "Transcript: " + s.text : "";
      audio.hidden = !s.clip;
      if (s.clip && !audio.getAttribute("src")) audio.src = "/api/response/audio?t=" + Date.now();
      if (!s.clip && audio.hasAttribute("src")) {
        audio.pause();
        audio.removeAttribute("src");
      }
    } catch (_) {
      ask.disabled = true;
      message.textContent = "Response check unavailable";
    } finally {
      setTimeout(refresh, 800);
    }
  }
  refresh();
})();
