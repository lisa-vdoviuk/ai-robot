(() => {
  const panel = $("#facePanel");
  const status = $("#faceStatus");
  let enrollTicket = "",
    toastTimer;
  const form = $("#faceEnroll");
  let session = "",
    busy = false,
    sample = {},
    timer = 0,
    generation = 0;
  function refresh() {
    $("#faceConsentLabel").hidden = !!session;
    $("#faceConsent").disabled = !!session || busy;
    $("#faceBegin").hidden = !!session;
    $("#faceBegin").disabled = busy || !$("#faceConsent").checked;
    $("#faceActions").hidden = !session;
    $("#faceRegister").disabled =
      busy || !enrollTicket || !$("#faceSaveConsent").checked || !$("#faceName").value.trim();
    $("#faceConfirm").disabled = busy || !sample.ticket || !sample.match;
    $("#faceConfirm").hidden = !sample.match || sample.confirmed;
    $("#faceConfirm").textContent = "Confirm " + (sample.match || "match");
    $("#faceRemember").hidden = !session || !sample.ticket || !!sample.match || form.open;
    $("#faceProgress").hidden =
      !session || !sample.samples || !!sample.ticket || !!sample.match || form.open;
    $("#faceProgress progress").value = sample.samples || 0;
    $("#faceRemember").disabled = busy;
  }
  function showSaved(name) {
    const toast = $("#faceToast");
    toast.textContent = name + " saved on this robot";
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (toast.hidden = true), 5000);
  }
  function forgetLocal() {
    clearTimeout(timer);
    clearTimeout(toastTimer);
    $("#faceToast").hidden = true;
    form.close();
    session = "";
    sample = {};
    $("#faceCards").replaceChildren();
    $("#faceScore").textContent = "";
    $("#faceConsent").checked = $("#faceSaveConsent").checked = false;
    $("#faceName").value = "";
    $("#faceCue").value = "unspecified";
    refresh();
  }
  function erase(key) {
    return fetch("/api/face-memory/end", {
      method: "POST",
      keepalive: true,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session: key }),
    });
  }
  function leave() {
    generation++;
    if (session) erase(session).catch(() => {});
    forgetLocal();
    status.textContent = "Face memory off. Saved people stay on this robot.";
  }
  function render(data) {
    sample = data;
    status.textContent = data.message;
    $("#faceScore").textContent =
      "Cosine similarity: " +
      (data.score == null ? "—" : data.score.toFixed(2)) +
      " · Threshold: " +
      data.threshold +
      " · Face processing: " +
      (data.latency_ms ?? "—") +
      " ms";
    $("#faceCount").textContent = "Saved people (" + data.cards.length + ")";
    const list = $("#faceCards");
    const cardKey = JSON.stringify(data.cards);
    if (list.dataset.key === cardKey && list.children.length === data.cards.length) return;
    list.dataset.key = cardKey;
    list.replaceChildren();
    for (const card of data.cards) {
      const row = document.createElement("li"),
        remove = document.createElement("button");
      row.textContent =
        card.name +
        " · First cue: " +
        card.cue +
        " · " +
        card.encounters +
        " encounter(s) · First " +
        new Date(card.first).toLocaleTimeString() +
        " · Last " +
        new Date(card.last).toLocaleTimeString() +
        " ";
      remove.textContent = "Forget";
      remove.onclick = () => {
        if (confirm("Delete " + card.name + " and their face template from this robot?"))
          run("forget", { name: card.name });
      };
      row.append(remove);
      list.append(row);
    }
  }
  async function run(action, extra = {}) {
    if (busy) return;
    busy = true;
    clearTimeout(timer);
    refresh();
    const version = generation;
    try {
      const r = await fetch("/api/face-memory/" + action, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(12000),
        body: JSON.stringify({ session, ...extra }),
      });
      const data = await r.json();
      if (version !== generation) {
        if (data.session) await erase(data.session);
        return;
      }
      if (!r.ok) {
        if (r.status === 403) forgetLocal();
        throw Error(data.error || "Face request failed");
      }
      if (action === "begin") {
        session = data.session;
        status.textContent = "Waiting for a clear face";
      } else if (action === "capture") {
        enrollTicket = data.ticket;
        $("#facePortrait").src = "data:image/jpeg;base64," + data.preview;
        $("#faceName").value = "";
        $("#faceSaveConsent").checked = false;
        $("#enrollState").textContent = "Face captured. The participant can look away.";
        form.showModal();
        $("#faceName").focus();
      } else {
        render(data);
        if (action === "register") {
          enrollTicket = "";
          form.close();
          showSaved(extra.name.trim());
          $("#faceSaveConsent").checked = false;
          $("#faceName").value = "";
          $("#faceCue").value = "unspecified";
        }
      }
    } catch (e) {
      if (version === generation) {
        sample = {};
        status.textContent = e.message;
        if (form.open) $("#enrollState").textContent = e.message;
      }
    } finally {
      busy = false;
      refresh();
      if (session) timer = setTimeout(() => run("scan"), 1000);
    }
  }
  panel.oninput = form.oninput = refresh;
  $("#faceRemember").onclick = () => {
    if (sample.ticket && !sample.match) run("capture", { ticket: sample.ticket });
  };
  $("#faceCancel").onclick = () => form.close();
  form.addEventListener("close", () => {
    if (enrollTicket && session) {
      fetch("/api/face-memory/discard", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session, ticket: enrollTicket }),
      }).catch(() => {});
    }
    enrollTicket = "";
    $("#facePortrait").removeAttribute("src");
    refresh();
  });
  $("#faceBegin").onclick = () => run("begin", { consent: $("#faceConsent").checked });
  $("#faceRegister").onclick = () =>
    run("register", {
      persistent: true,
      ticket: enrollTicket,
      name: $("#faceName").value,
      cue: $("#faceCue").value,
      consent: $("#faceSaveConsent").checked,
    });
  $("#faceConfirm").onclick = () => run("confirm", { ticket: sample.ticket, name: sample.match });
  $("#faceEnd").onclick = leave;
  addEventListener("hashchange", () => {
    if (form.open) form.close();
  });
  addEventListener("pagehide", leave);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && (session || busy)) leave();
  });
})();
