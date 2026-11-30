"""The Hibiki page: setup wizard and runner. One HTML string, no build step,
nothing loaded from the internet. Dynamic text goes through esc() or
textContent, never straight into HTML."""

from __future__ import annotations

import html

PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="hibiki-token" content="__TOKEN__">
<meta name="hibiki-boot" content="__BOOT__">
<title>Hibiki</title>
<style>
  :root { --bg:#f6f5f2; --panel:#fff; --ink:#1c1c1c; --muted:#666; --line:#e2e0db;
          --ok:#1d6b2c; --okbg:#e3f4e6; --err:#9b1c1c; --errbg:#fbe4e4; --wait:#8a6d1f;
          --accent:#2d5bd7; --logbg:#1e1e1e; --logink:#e4e4e4; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#17181a; --panel:#202225; --ink:#e8e8e8; --muted:#9a9a9a; --line:#32343a;
            --ok:#5fd07d; --okbg:#1c2f21; --err:#ef6b6b; --errbg:#33201f; --wait:#e0c060;
            --accent:#6b8ef0; --logbg:#121314; --logink:#d8d8d8; }
  }
  * { box-sizing:border-box; }
  [hidden] { display:none !important; }
  body { margin:0; background:var(--bg); color:var(--ink); padding:0 16px 48px;
         font:16px/1.55 system-ui,-apple-system,sans-serif; }
  .wrap { max-width:620px; margin:0 auto; }
  header { display:flex; align-items:baseline; justify-content:space-between; gap:12px; margin:28px 0 2px; }
  h1 { font-size:24px; margin:0; }
  header button { margin:0; }
  .sub { color:var(--muted); margin:0 0 18px; font-size:14px; }
  .steps { display:flex; gap:6px; margin:0 0 18px; padding:0; list-style:none; flex-wrap:wrap; }
  .steps li { font-size:13px; padding:4px 10px; border-radius:20px; background:var(--panel);
              border:1px solid var(--line); color:var(--muted); }
  .steps li.now { border-color:var(--accent); color:var(--ink); font-weight:600; }
  .steps li.done { color:var(--ok); }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px;
          padding:20px; margin-bottom:16px; }
  h2 { font-size:18px; margin:0 0 8px; }
  p { margin:0 0 12px; }
  .muted { color:var(--muted); font-size:14px; }
  ul.checks { list-style:none; padding:0; margin:0 0 12px; }
  ul.checks li { padding:6px 0; border-bottom:1px solid var(--line); }
  ul.checks li:last-child { border-bottom:0; }
  .pass::before { content:"\2713  "; color:var(--ok); font-weight:700; }
  .fail::before { content:"\2717  "; color:var(--err); font-weight:700; }
  .warn::before { content:"\2013  "; color:var(--wait); font-weight:700; }
  .bar { height:10px; background:var(--line); border-radius:5px; overflow:hidden; margin:8px 0 6px; }
  .bar div { height:100%; background:var(--accent); width:0; transition:width .4s; }
  .msg { padding:10px 12px; border-radius:6px; margin:10px 0; }
  .msg.ok { background:var(--okbg); color:var(--ok); }
  .msg.err { background:var(--errbg); color:var(--err); }
  button, a.button { display:inline-block; font:inherit; font-weight:600; padding:9px 16px;
          border:0; border-radius:6px; background:var(--accent); color:#fff; cursor:pointer;
          text-decoration:none; margin:6px 6px 0 0; }
  button.quiet { background:transparent; color:var(--accent); border:1px solid var(--line); font-weight:500; }
  button:disabled { opacity:.5; cursor:default; }
  a { color:var(--accent); }
  select { font:inherit; padding:8px; max-width:100%; background:var(--bg); color:var(--ink);
           border:1px solid var(--line); border-radius:6px; }
  #settings-flow label { display:block; margin:12px 0; }
  #settings-flow select { display:block; margin-top:6px; }
  .voice-info { margin:6px 0 10px; }
  .voice-info p { margin:0 0 2px; }
  input[type=password] { width:100%; padding:10px; font:inherit; color:var(--ink);
          background:var(--bg); border:1px solid var(--line); border-radius:6px; margin-top:8px; }
  pre { background:var(--logbg); color:var(--logink); padding:12px; border-radius:6px; margin:0;
        font:12.5px/1.5 ui-monospace,Menlo,monospace; max-height:40vh; overflow:auto;
        white-space:pre-wrap; word-break:break-word; }
  textarea { width:100%; min-height:220px; font:12.5px/1.5 ui-monospace,Menlo,monospace;
             background:var(--bg); color:var(--ink); border:1px solid var(--line);
             border-radius:6px; padding:10px; }
  .part { display:flex; align-items:center; justify-content:space-between; gap:8px;
          padding:10px 0; border-bottom:1px solid var(--line); flex-wrap:wrap; }
  .part:last-child { border-bottom:0; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; }
  .up { background:var(--ok); } .down { background:var(--err); } .wait { background:var(--wait); }
  .hidden { display:none; }
  details { margin-top:14px; }
  .saved-video { border-top:1px solid var(--line); padding:12px 0; }
  .saved-video-head { display:flex; justify-content:space-between; gap:12px; align-items:flex-start; }
  .saved-video-actions { display:flex; flex:none; align-items:center; }
  .saved-video-actions button { margin:0 0 0 6px; }
  .saved-video-when { font-size:12.5px; margin-top:2px; }
  .saved-video-player video { width:100%; margin-top:10px; border-radius:6px; background:#000; }
  button.danger { color:var(--err); }
</style>
<div class="wrap">
  <header><h1>Hibiki</h1><button class="quiet" data-settings="1">Settings</button></header>
  <p class="sub">Talk with a person from history, in their own words.</p>
  <ol class="steps" id="steps"></ol>
  <div id="notice" class="msg err" role="alert" hidden></div>
  <div id="main" class="card"><p>Loading&hellip;</p></div>
  <button id="closePersona" class="quiet" hidden>Back to Hibiki</button>
  __PERSONA_PANEL__
  __SETTINGS_PANEL__
  __VIDEOS_PANEL__
  <div id="details" class="card hidden"><h2>Details</h2><pre id="log"></pre></div>
  <div id="reportbox" class="card hidden">
    <h2>Problem report</h2>
    <p class="muted">Your OpenAI key and your user name have been removed. Copy it and paste
       it into an email to the Hibiki team.</p>
    <textarea id="report" readonly></textarea>
    <button id="copy">Copy</button>
    <button class="quiet" id="closereport">Close</button>
  </div>
</div>
<script>
const TOKEN = document.querySelector('meta[name="hibiki-token"]').content;
// Which launch served this page. After a restart the server has a new one (and a
// new token), so an old tab reloads instead of pressing buttons that are refused.
const BOOT = document.querySelector('meta[name="hibiki-boot"]').content;
const STEPS = ["Computer", "Install", "API key", "Persona", "Chat"];
const STEP_OF = {checking: 0, computer: 0, install: 1, installing: 1, install_failed: 1, key: 2, persona: 3, persona_build: 3, ready: 4, running: 4};
let snap = null, showLog = false, keyMsg = null, why = null, note = "", keyOpen = false, keyProvider = "openai";
let personaOpen = globalThis.location?.hash === '#persona';
let settingsOpen = globalThis.location?.hash === '#settings';
let videosOpen = globalThis.location?.hash === '#videos';
keyOpen = globalThis.location?.hash === '#key';
globalThis.refreshSetup = poll;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g,
    c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}

async function post(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Hibiki-Token": TOKEN},
    body: JSON.stringify(body || {}),
  });
  try { return await res.json(); } catch (e) { return {ok: false, error: "Hibiki didn't answer that. Try again."}; }
}

function notice(text) {
  const box = document.getElementById("notice");
  box.textContent = text || "";
  box.hidden = !text;
}

async function act(path, body) {
  const result = await post(path, body);
  notice(result.error || (result.ok === false && result.message) || "");
  await poll();
}

async function poll() {
  try {
    const res = await fetch("/api/status", {cache: "no-store"});
    snap = await res.json();
    if (BOOT && snap.boot && snap.boot !== BOOT) return globalThis.location.reload();
  } catch (e) {
    document.getElementById("steps").innerHTML = "";
    document.getElementById("main").innerHTML =
      "<h2>Hibiki has stopped</h2><p>Double-click <b>Start Hibiki</b> to start it again.</p>";
    return;
  }
  render();
}

function checkList(rows) {
  return '<ul class="checks">' + rows.map(r =>
    `<li class="${esc(r.status)}">${esc(r.message || r.name)}</li>`).join("") + "</ul>";
}

function reportButton(about) {
  return `<button class="quiet" data-report="${esc(about)}">Copy problem report</button>`;
}

function detailsButton() {
  return `<button class="quiet" data-toggle-log="1">${showLog ? "Hide details" : "Show details"}</button>`;
}

// Answers can be written by OpenAI, Anthropic or Gemini (hibiki/keys.py PROVIDERS).
function keyForm(label) {
  const key = snap.key || {};
  const providers = (key.providers || [{id: "openai", name: "OpenAI", masked: ""}]).map(p => `<option value="${esc(p.id)}" ${p.id === keyProvider ? "selected" : ""}>
      ${esc(p.name)}${p.masked ? ` (saved ${esc(p.masked)})` : ""}</option>`).join("");
  return `<label class="muted" for="provider">Key for</label>
    <select id="provider">${providers}</select>
    <input type="password" id="key" placeholder="Paste your key here" autocomplete="off">
    <button id="savekey">${esc(label)}</button>
    <p class="muted">Checking sends one small request to the provider (for OpenAI, a fraction of a cent).
       The key is kept on this computer only.
       ${key.answering ? `Answers are written by ${esc(key.answering)}.` : ""}
       Building a new persona and checking hosted videos still need an OpenAI key.</p>
    <div id="keymsg">${keyMsg ? `<div class="msg ${keyMsg.ok ? "ok" : "err"}">${esc(keyMsg.message)}</div>` : ""}</div>`;
}

function renderSteps() {
  const el = document.getElementById("steps");
  if (!(snap.phase in STEP_OF)) { el.innerHTML = ""; return; }
  const now = STEP_OF[snap.phase];
  el.innerHTML = STEPS.map((label, i) =>
    `<li class="${i < now ? "done" : i === now ? "now" : ""}">${i + 1}. ${esc(label)}</li>`).join("");
}

function computerView() {
  const rows = snap.checks.filter(r => r.group === "computer");
  const longPaths = rows.some(r => r.name === "Windows long paths enabled" && r.status === "fail");
  return `<h2>This computer needs attention</h2>${checkList(rows)}
    <button data-post="/api/check">Check again</button>
    ${longPaths ? '<button data-fix-long-paths="1">Fix (Windows will ask for permission)</button>' : ""}
    ${note ? `<p class="muted">${esc(note)}</p>` : ""}
    ${reportButton("computer")}`;
}

function installView() {
  const i = snap.install;
  const pct = i.total ? Math.round(100 * Math.max(0, i.index - 1) / i.total) : 0;
  const computerNotes = snap.checks.filter(r => r.group === "computer" && r.status === "warn");
  return `<h2>Installing</h2>
    <p>${esc(i.title || "Getting ready\u2026")}</p>
    <div class="bar"><div style="width:${pct}%"></div></div>
    <p class="muted">Step ${i.index || 1} of ${i.total || "\u2026"}.
       ${snap.download_gb ? `About ${esc(snap.download_gb)} GB to download. ` : ""}This can take a while;
       you can leave this page open.</p>
    ${i.gb_done !== null && i.gb_total ? `<p class="muted">${esc(i.gb_done)} of about ${esc(i.gb_total)} GB downloaded</p>` : ""}
    ${computerNotes.length ? checkList(computerNotes) : ""}
    ${detailsButton()}`;
}

function failedView() {
  const f = snap.install.failed;
  const rows = snap.checks.filter(r => r.group === "install" && r.status === "fail");
  const body = f
    ? `<p>It stopped at: <b>${esc(f.title)}</b></p><div class="msg err">${esc(f.message)}</div>
       ${f.hints.map(h => `<p>${esc(h)}</p>`).join("")}`
    : `<p>Setup finished, but something is still missing:</p>${checkList(rows)}`;
  return `<h2>Setup stopped</h2>${body}
    <button data-post="/api/install">Try again</button>
    ${detailsButton()} ${reportButton("install")}`;
}

function keyView() {
  return `<h2>Your OpenAI key</h2>
    <p>Hibiki's answers are written by OpenAI, so it needs a key from your
       OpenAI account. OpenAI bills that account for each question
       (<a href="${esc(snap.links.pricing)}" target="_blank" rel="noopener">see OpenAI's prices</a>).
       Anthropic or Gemini can write the answers instead: choose one below.</p>
    <ol class="muted">
      <li>Sign in on <a href="${esc(snap.links.keys)}" target="_blank" rel="noopener">OpenAI's API keys page</a>
          (make an account if you don't have one).</li>
      <li>Add some credit under <a href="${esc(snap.links.billing)}" target="_blank" rel="noopener">Billing</a>.</li>
      <li>Press <b>Create new secret key</b>, then copy the key.</li>
    </ol>
    ${keyForm("Check key")}`;
}

function readyView() {
  // A hosted run holds the ports on purpose: say so instead of listing them as taken.
  const hosted = snap.hosted_run;
  const ports = hosted ? [] : snap.checks.filter(r => r.group === "ports" && r.status === "fail");
  return `<h2>Everything is ready</h2>
    ${keyMsg && keyMsg.ok ? `<div class="msg ok">${esc(keyMsg.message)}</div>` : ""}
    ${hosted ? `<p>Hibiki is running for the public (hosted mode) at
        <a href="${esc(hosted.url)}" target="_blank" rel="noopener">${esc(hosted.url)}</a>.
        To start it here instead, stop that run first: press Ctrl+C where it's running.</p>` : ""}
    ${ports.length ? checkList(ports) : ""}
    ${snap.leftovers.length ? `<p>An older Hibiki is still running in the background.</p>
        <button data-post="/api/stop-leftovers">Stop the old Hibiki</button>` : ""}
    <button data-post="/api/start" ${ports.length || hosted ? "disabled" : ""}>Start Hibiki</button>
    <button class="quiet" data-personas="1">Change persona or video settings</button>
    <button class="quiet" data-videos="1">Saved videos</button>
    <details id="keybox" ${keyOpen ? "open" : ""}><summary>Change API key</summary>${keyForm("Save key")}</details>`;
}

function runnerView() {
  const parts = {};
  for (const s of snap.services) (parts[s.part] = parts[s.part] || []).push(s);
  const rows = Object.entries(parts).map(([part, list]) => {
    const down = list.filter(s => !s.running);
    const waiting = list.filter(s => s.running && s.port && !s.ready);
    const [cls, text] = down.length ? ["down", "stopped"] : waiting.length ? ["wait", "starting\u2026"] : ["up", "working"];
    const actions = down.length
      ? `<span><button class="quiet" data-restart="${esc(part)}">Restart</button>
         <button class="quiet" data-why="${esc(part)}">What happened?</button></span>` : "";
    return `<div class="part"><span><span class="dot ${cls}"></span><b>${esc(part)}</b>
      <span class="muted">${text}</span></span>${actions}</div>`;
  }).join("");
  const allUp = snap.services.length && snap.services.every(s => s.running && (!s.port || s.ready));
  const whyBox = why ? `<div class="msg err">${why.hints.map(esc).join("<br>") || "This part stopped."}</div>
      ${reportButton(why.service)} ${detailsButton()}` : "";
  return `<h2>${esc(snap.persona)}</h2>
    ${allUp ? `<a class="button" href="${esc(snap.chat_url)}" target="_blank" rel="noopener">Open chat</a>`
            : '<p class="muted">Starting\u2026 the chat opens by itself when everything is ready.</p>'}
    <div style="margin-top:14px">${rows}</div>
    ${whyBox}
    <button class="quiet" data-post="/api/stop">Stop Hibiki</button>
    <button class="quiet" data-personas="1">Change persona or video settings</button>
    <button class="quiet" data-videos="1">Saved videos</button>
    <details id="keybox" ${keyOpen ? "open" : ""}><summary>Change API key</summary>${keyForm("Save key")}</details>`;
}

function render() {
  renderSteps();
  const main = document.getElementById("main");
  const p = snap.phase;
  document.getElementById('settings-flow').hidden = !settingsOpen;
  // The videos panel isn't redrawn by polls, so a video plays through.
  document.getElementById('videos-flow').hidden = !videosOpen || settingsOpen;
  const showPersona = !settingsOpen && !videosOpen && (p === 'persona' || p === 'persona_build' || (personaOpen && (p === 'ready' || p === 'running')));
  document.getElementById('persona-flow').hidden = !showPersona;
  document.getElementById('closePersona').hidden = !personaOpen || p === 'persona' || p === 'persona_build';
  main.hidden = showPersona || settingsOpen || videosOpen;
  if (videosOpen && !settingsOpen) return renderLog();
  if (settingsOpen) {
    if (globalThis.refreshSettings) globalThis.refreshSettings();
    return renderLog();
  }
  if (showPersona) {
    if (globalThis.refreshPersonas) globalThis.refreshPersonas();
    return renderLog();
  }
  // Don't wipe a key that's being typed, or the provider list while it's open.
  const typing = document.activeElement && ["key", "provider"].includes(document.activeElement.id);
  if (typing && main.dataset.phase === p) return renderLog();
  const views = {
    checking: () => '<h2>Checking this computer\u2026</h2><p class="muted">This takes a few seconds.</p>',
    computer: computerView, install: installView, installing: installView,
    install_failed: failedView, key: keyView, ready: readyView, running: runnerView,
    stopping: () => "<h2>Stopping\u2026</h2>",
  };
  main.innerHTML = (views[p] || views.checking)();
  main.dataset.phase = p;
  renderLog();
}

function renderLog() {
  const box = document.getElementById("details");
  box.classList.toggle("hidden", !showLog);
  if (!showLog) return;
  const lines = snap.phase === "running" && why ? why.lines : snap.install.lines;
  document.getElementById("log").textContent = lines.join("\n");
}

async function showReport(about) {
  const res = await fetch("/api/report?about=" + encodeURIComponent(about), {cache: "no-store"});
  document.getElementById("report").value = (await res.json()).text;
  document.getElementById("reportbox").classList.remove("hidden");
  document.getElementById("reportbox").scrollIntoView({behavior: "smooth"});
}

async function saveKey() {
  const input = document.getElementById("key");
  const button = document.getElementById("savekey");
  button.disabled = true;
  button.textContent = "Checking\u2026";
  keyMsg = await post("/api/key", {key: input.value, provider: keyProvider});
  input.blur();
  await poll();
}

async function showWhy(part) {
  const names = snap.services.filter(s => s.part === part && !s.running).map(s => s.name);
  const res = await fetch("/api/logs?service=" + encodeURIComponent(names[0]), {cache: "no-store"});
  why = await res.json();
  render();
}

document.addEventListener("click", async (event) => {
  const t = event.target.closest("button");
  if (!t) return;
  if (t.dataset.settings) { settingsOpen = true; personaOpen = false; videosOpen = false; return render(); }
  if (t.id === 'closeSettings') { settingsOpen = false; return render(); }
  if (t.dataset.personas) { settingsOpen = false; videosOpen = false; personaOpen = true; return render(); }
  if (t.dataset.videos) { settingsOpen = false; personaOpen = false; videosOpen = true; globalThis.refreshVideos?.(); return render(); }
  if (t.id === 'closeVideos') { videosOpen = false; return render(); }
  if (t.id === 'closePersona') { personaOpen = false; return render(); }
  if (t.id === "savekey") return saveKey();
  if (t.id === "copy") {
    const text = document.getElementById("report");
    try { await navigator.clipboard.writeText(text.value); } catch (e) { text.select(); document.execCommand("copy"); }
    t.textContent = "Copied";
    return;
  }
  if (t.id === "closereport") return document.getElementById("reportbox").classList.add("hidden");
  if (t.dataset.post) { why = null; return act(t.dataset.post); }
  if (t.dataset.report) return showReport(t.dataset.report);
  if (t.dataset.toggleLog) { showLog = !showLog; return render(); }
  if (t.dataset.why) return showWhy(t.dataset.why);
  if (t.dataset.restart) {
    for (const s of snap.services.filter(s => s.part === t.dataset.restart)) {
      await post("/api/action", {service: s.name, action: "restart"});
    }
    why = null;
    return poll();
  }
  if (t.dataset.fixLongPaths) {
    note = "If you said yes, restart the computer, then double-click Start Hibiki again.";
    return act("/api/fix-long-paths");
  }
});

// The runner redraws every poll: remember whether the key section is open,
// and which provider the key is for.
document.addEventListener("toggle", (event) => {
  if (event.target.id === "keybox") keyOpen = event.target.open;
}, true);
document.addEventListener("change", (event) => {
  if (event.target.id === "provider") keyProvider = event.target.value;
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && document.activeElement && document.activeElement.id === "key") saveKey();
});

globalThis.addEventListener?.('hashchange', () => {
  personaOpen = globalThis.location.hash === '#persona';
  settingsOpen = globalThis.location.hash === '#settings';
  const openingVideos = !videosOpen && globalThis.location.hash === '#videos';
  videosOpen = globalThis.location.hash === '#videos';
  if (openingVideos) globalThis.refreshVideos?.();
  if (globalThis.location.hash === '#key') keyOpen = true;
  if (snap) render();
});

poll();
setInterval(poll, 1500);
</script>
__PERSONA_SCRIPT__
__SETTINGS_SCRIPT__
__VIDEOS_SCRIPT__
</html>
"""


def render(token: str, boot: str = "") -> str:
    from . import persona_page, settings_page, videos_page
    return (PAGE.replace("__PERSONA_PANEL__", persona_page.PANEL)
            .replace("__PERSONA_SCRIPT__", persona_page.SCRIPT)
            .replace("__SETTINGS_PANEL__", settings_page.PANEL)
            .replace("__SETTINGS_SCRIPT__", settings_page.SCRIPT)
            .replace("__VIDEOS_PANEL__", videos_page.PANEL)
            .replace("__VIDEOS_SCRIPT__", videos_page.SCRIPT)
            .replace("__TOKEN__", html.escape(token, quote=True))
            .replace("__BOOT__", html.escape(boot, quote=True)))
