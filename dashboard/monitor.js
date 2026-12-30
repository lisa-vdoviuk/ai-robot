/* No microphone audio is stored by this monitor. */
(() => {
  const host = document.querySelector("#speechHost");
  const card = document.createElement("section");
  card.className = "mission";

  card.innerHTML = `
    <h2>Sound & speech</h2>

    <div class="row">
      <button id="hearToggle">Enable HEAR</button>
      <span id="hearMode">Connecting…</span>
    </div>

    <p id="missionSignal" role="status">
      Waiting for fresh data
    </p>

    <div class="kv">
      <span>Vision</span>
      <b id="seeEvidence">—</b>

      <span>Last speech</span>
      <b id="hearLast">—</b>
    </div>

    <div id="soundCue" role="status" aria-live="polite" style="padding:10px 12px;border:1px solid #455461;border-radius:8px;margin:10px 0;background:#16212b">
      <strong id="soundCueTitle">Sound monitoring off</strong>
      <div id="soundCueDetail" style="font-size:12px;margin-top:4px;color:#bdcbd6">Enable HEAR to listen for speech and impacts.</div>
    </div>
    <details class="sound-panel"><summary>Audio settings &amp; diagnostics</summary>
      <div class="kv"><span>Speech model score</span><b id="hearScore">—</b></div>
      <label>Speech sensitivity
        <select id="voiceThreshold" disabled>
          <option value="0.5">Standard (0.50)</option>
          <option value="0.35">Sensitive (0.35)</option>
        </select>
      </label>
      <small>Sensitive mode may pick up background voices. Resets on server restart.</small>
      <p id="soundStatus" role="status">Enable HEAR to calibrate ambient noise.</p>
      <div class="kv"><span>Level / background (dBFS)</span><b id="soundLevels">—</b></div>
      <button id="soundCalibrate">Calibrate noise (12 s)</button>
      <label>Noise threshold above background
        <select id="soundMargin"><option value="6">6 dB — sensitive</option>
        <option value="12" selected>12 dB — normal</option>
        <option value="18">18 dB — selective</option><option value="24">24 dB — selective</option></select>
      </label>
      <p><small>Experimental acoustic rules, not an AI sound classifier. Three short impacts
      within 3 seconds suggest a possible repeated signal, not confirmed human presence.
      Detection pauses during motor movement and Talk. Keep still during calibration.
      Crowd speech cannot be removed by a threshold. No audio is saved.</small></p>
      <p id="soundLast">No impact events</p>
      <button id="soundExport">Export sound event log (JSON)</button><p id="soundExportStatus" role="status"></p><details id="soundExportPreview" hidden><summary>Report JSON — copy if download is blocked</summary><textarea id="soundExportText" readonly rows="10" style="width:100%;box-sizing:border-box" aria-label="Sound event report JSON"></textarea></details>
    </details>
    <details class="speech-help"><summary>About this signal</summary><small>
      Speech is a cue for operator inspection,
      not confirmed human presence.
      Disable HEAR before microphone tests or pilot recordings.
      Talk playback is flagged approximately;
      echo cancellation is not available.
    </small></details>

    <div id="hearError" role="alert"></div>
  `;

  host.prepend(card);

  const el = (id) => document.getElementById(id);
  let enabled = false;
  let changing = false;
  let lastSoundKey = null;
  let personVisible = false,
    speechActive = false;
  let cueUntil = 0;
  let repeatedCue = false;

  function soundCue(title, detail, highlight = false) {
    el("soundCueTitle").textContent = title;
    el("soundCueDetail").textContent = detail;
    el("soundCue").style.borderColor = highlight ? "#e4b65c" : "#455461";
    el("soundCue").style.background = highlight ? "#33291a" : "#16212b";
  }

  function renderSound(s) {
    const a = s.sound;
    const events = a && Array.isArray(a.events) ? a.events : [];
    const last = events[events.length - 1];
    const key = last ? `${last.id}:${last.time}` : "";
    const changed = lastSoundKey !== null && key !== lastSoundKey;
    const previousIndex = events.findIndex((e) => `${e.id}:${e.time}` === lastSoundKey);
    const newEvents = previousIndex >= 0 ? events.slice(previousIndex + 1) : last ? [last] : [];
    lastSoundKey = key;
    if (!s.fresh || !a) {
      cueUntil = 0;
      soundCue(
        s.mode === "off" ? "Sound monitoring off" : "Sound monitoring unavailable",
        s.mode === "off"
          ? "Enable HEAR to listen for speech and impacts."
          : "Waiting for fresh microphone data.",
      );
      return;
    }
    if (a.suppressed || !a.ready) {
      cueUntil = 0;
      soundCue(
        a.suppressed ? "Impact detection paused" : "Calibrating ambient noise",
        a.suppressed
          ? "Motors or Talk are active, or have just stopped."
          : `${a.calibration_seconds.toFixed(0)} / 12 seconds — keep the robot still.`,
      );
      return;
    }
    const now = performance.now();
    if (changed && last) {
      const repeated = newEvents.some((e) => e.repeated);
      recordMission(repeated ? "Repeated impacts heard" : "Possible knock or clap");
      // Keep a repeated-signal notice visible when a further impact follows.
      repeatedCue = repeated || (now < cueUntil && repeatedCue);
      cueUntil = now + 8000;
    }
    if (now < cueUntil) {
      soundCue(
        repeatedCue ? "Repeated impacts heard" : "Impact heard — possible knock or clap",
        "Possible human-made signal. Inspect the scene; presence is not confirmed.",
        true,
      );
    } else {
      repeatedCue = false;
      soundCue(
        "Listening for knocks and claps",
        "No recent impact signal. This does not rule out a person.",
      );
    }
  }

  const labels = {
    both: "Person visible + speech detected",
    person: "Person visible",
    voice: "Speech detected — inspect the scene",
    none: "No current person / speech cue",
  };

  async function api(options) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 2500);

    try {
      const response = await fetch("/api/monitor", {
        ...options,
        signal: ctrl.signal,
        cache: "no-store",
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Monitor request failed");
      }

      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  el("hearToggle").onclick = async () => {
    changing = true;
    el("hearToggle").disabled = true;

    try {
      await api({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !enabled }),
      });

      el("hearError").textContent = "";
    } catch (e) {
      el("hearError").textContent = e.message;
    } finally {
      changing = false;
    }
  };

  el("soundExport").onclick = async () => {
    const button = el("soundExport");
    button.disabled = true;
    el("soundExportStatus").textContent = "Fetching report from Raspberry Pi…";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 10000);
    try {
      const response = await fetch("/api/monitor/sound/export", {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(`Report request failed (HTTP ${response.status})`);
      const report = await response.json();
      const json = JSON.stringify(report, null, 2);
      el("soundExportText").value = json;
      el("soundExportPreview").hidden = false;
      const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = `sound_events_${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      el("soundExportStatus").textContent =
        "Report received; download requested. If blocked, expand Report JSON and copy the text.";
    } catch (error) {
      el("soundExportStatus").textContent =
        error.name === "AbortError"
          ? "Report request timed out. Check the connection to Raspberry Pi and retry."
          : `Could not fetch report: ${error.message}. Check the Pi connection and HTTPS certificate.`;
    } finally {
      clearTimeout(timer);
      button.disabled = false;
    }
  };
  async function soundAction(body) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 2500);
    try {
      const r = await fetch("/api/monitor/sound", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "Sound request failed");
      el("hearError").textContent = "";
    } catch (e) {
      el("hearError").textContent = e.message;
    } finally {
      clearTimeout(timer);
    }
  }
  el("soundCalibrate").onclick = () => soundAction({ action: "calibrate" });
  el("voiceThreshold").onchange = (e) =>
    soundAction({ action: "speech_threshold", threshold: Number(e.target.value) });
  el("soundMargin").onchange = (e) =>
    soundAction({ action: "sensitivity", margin_db: Number(e.target.value) });

  async function poll() {
    try {
      const s = await api();

      renderSound(s);
      const a = s.sound;
      el("soundCalibrate").disabled = !s.fresh;
      el("voiceThreshold").disabled = !s.fresh;
      if (s.fresh) el("voiceThreshold").value = String(s.speech_threshold ?? 0.5);
      el("soundMargin").disabled = !s.fresh;
      if (a && s.fresh) {
        el("soundStatus").textContent = a.suppressed
          ? "Paused: motors / Talk; calibration restarts if interrupted"
          : !a.ready
            ? `Calibrating background: ${a.calibration_seconds.toFixed(1)} / 12 s`
            : "Listening for short impacts and repeated signals";
        el("soundLevels").textContent = `${a.level_dbfs.toFixed(1)} / ${a.noise_dbfs.toFixed(1)}`;
        el("soundMargin").value = String(a.margin_db);
        const last = a.events[a.events.length - 1];
        el("soundLast").textContent = last
          ? `${last.time}: ${last.label} (${last.excess_db.toFixed(1)} dB above background)`
          : "No impact events";
      } else {
        el("soundStatus").textContent = "Sound monitoring inactive / stale";
        el("soundLevels").textContent = "—";
      }
      enabled = ["starting", "listening", "stopping"].includes(s.mode);

      el("hearToggle").textContent = enabled ? "Disable HEAR" : "Enable HEAR";

      el("hearToggle").disabled = changing || s.mode === "stopping";

      el("hearMode").textContent =
        s.mode === "listening" && !s.fresh ? "Waiting for fresh audio" : s.mode;

      el("hearScore").textContent = s.fresh && s.score !== null ? s.score.toFixed(3) : "—";

      el("hearLast").textContent = s.last_voice ? new Date(s.last_voice).toLocaleTimeString() : "—";

      el("seeEvidence").textContent = !s.see_fresh
        ? "Off / stale"
        : s.person
          ? "Person detected"
          : "No person detected";

      el("missionSignal").textContent =
        labels[s.signal] + (s.playback && s.fresh ? " · Robot playback possible" : "");

      const person = s.see_fresh && s.person;
      const voice = s.fresh && s.speech && !s.playback;
      if (person && !personVisible) {
        recordMission("Person detected");
        captureMissionFrame();
      }
      if (voice && !speechActive) recordMission("Speech detected");
      personVisible = person;
      speechActive = voice;
      card.dataset.signal = s.signal;

      if (s.error) {
        el("hearError").textContent = s.error;
      }
    } catch (e) {
      lastSoundKey = null;
      cueUntil = 0;
      soundCue("Sound monitoring unavailable", "Connection to Raspberry Pi lost.");
      el("soundStatus").textContent = "Sound monitoring unavailable";
      el("soundCalibrate").disabled = true;
      el("soundMargin").disabled = true;
      el("soundLevels").textContent = "—";
      el("hearMode").textContent = "Connection unavailable";
      el("missionSignal").textContent = "Live status unavailable";
      el("seeEvidence").textContent = "Unknown";
      el("hearScore").textContent = "—";
      el("hearToggle").disabled = true;
      card.dataset.signal = "none";
    } finally {
      setTimeout(poll, 500);
    }
  }

  poll();
})();
