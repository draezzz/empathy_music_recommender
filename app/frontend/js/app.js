// Attune: the EMPATHY Study 2 participant app.
// Flow: consent -> participant ID -> onboarding ratings -> [pre-session -> listening (+ fit probes) -> post-session] x 3
// The UI is identical across conditions A/B/C except the mood chip (C only), so the condition is not revealed.
import { api, localHour, tzOffsetMin } from "./api.js";
import { logger } from "./logger.js";
import { Player } from "./player.js";
import { YTAudio } from "./yt-audio.js";
import { NEED_ICONS, artStyle, icon, shell } from "./ui.js";

const $app = document.getElementById("app");
const player = new Player(document.getElementById("audio"), new YTAudio());
const params = new URLSearchParams(location.search);
const PILOT = params.get("pilot") === "1";
const UID_KEY = "empathy_uid";
const VOL_KEY = "empathy_volume";          // volume chosen in onboarding/player, reused next time
const savedVolume = () => { const v = parseFloat(localStorage.getItem(VOL_KEY)); return Number.isFinite(v) ? v : 1; };
const RING = 2 * Math.PI * 40;
const BRAND = `<span class="logo-mark"><img src="img/logo-mark.svg" alt=""></span>`;

const st = {
  cfg: null, userId: null, status: null, session: null, play: null,
  listenedDone: 0, busy: false, errors: 0, probeTimer: null, chip: null, ending: false,
};

// ---------------------------------------------------------------- utilities
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (sec) => { sec = Math.max(0, Math.floor(sec || 0)); return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`; };
const qs = (sel, root = $app) => root.querySelector(sel);
const qsa = (sel, root = $app) => [...root.querySelectorAll(sel)];
const art = (id, cls = "art") => `<div class="${cls}" style="${artStyle(id)}"></div>`;

let onLeave = null;          // cleanup for the current view (e.g. stop a preview), run on the next render
function render(html) {
  if (onLeave) { const f = onLeave; onLeave = null; f(); }
  $app.innerHTML = `<div class="view">${html}</div>`; window.scrollTo(0, 0);
}

/** Short previews (onboarding, "Your music"): <audio> for local files, a floating YouTube embed otherwise.
 *  YouTube requires the embed to be visible and at least 200x200 px, hence the small corner card. */
function makePreview() {
  const audio = new Audio();
  let yt = null, box = null, vol = savedVolume();
  const p = {
    onended: null,
    setVolume(v) { vol = v; audio.volume = v; if (yt) yt.volume = v; },
    play(t, startSec = 0) {
      p.stop();
      if (t.youtube_id) {
        box = document.createElement("div");
        box.className = "yt-preview";
        box.innerHTML = `<div class="yt-frame"></div><div class="yt-cap">${esc(t.title)} · ${esc(t.artist)}</div>`;
        document.body.append(box);
        yt = new YTAudio();
        yt.volume = vol;
        yt.start = startSec;
        yt.onended = () => p.onended && p.onended();
        yt.attach(box.querySelector(".yt-frame")).catch(() => {});
        yt.src = t.youtube_id;
        yt.play().catch(() => {});        // if blocked, the visible embed can be tapped
      } else {
        audio.volume = vol;
        audio.src = t.audio_url;
        audio.onloadedmetadata = () => { if (startSec) audio.currentTime = Math.min(startSec, Math.max(0, audio.duration - 1)); };
        audio.onended = () => p.onended && p.onended();
        audio.play().catch(() => {});
      }
    },
    stop() {
      audio.pause();
      if (yt) { yt.destroy(); yt = null; }
      if (box) { box.remove(); box = null; }
    },
  };
  return p;
}

function musicUnlocked() {
  const s = st.status;
  return !!s && s.sessions_done >= s.sessions_total;    // same rule for pilots; they preview via the Home link
}

/** Update sidebar / tab bar / top bar. mode: hidden | locked | free */
function frame(active, mode, title) {
  st.view = "other";                                 // viewPre / viewPlayer / viewPost set their own name after this
  shell({
    active, mode, title, userId: mode === "hidden" ? null : st.userId, musicUnlocked: musicUnlocked(),
    onSignOut: signOut,
    onNav: (id, locked) => {
      if (locked) {
        if (mode === "locked") return toast("Please finish this step first.");
        if (id === "music") return toast("Unlocks after your last session 🎁");
        return;
      }
      if (id === active) return;
      if (id === "home") routeUser(true);
      else if (id === "music") viewDone();
      else if (id === "about") viewAbout();
    },
  });
}

/** Save the session in progress so the participant can continue it later (sign out, reload, closed tab). */
function suspendSession(viaBeacon) {
  if (!st.session || !["pre", "player"].includes(st.view) || st.ending) return null;
  const finished = st.view === "player" && player.m && !player.m.closing ? player.summary("suspend") : null;
  const url = `/api/sessions/${st.session.session_id}/suspend`;
  logger.log("session_suspend", { view: st.view, via: viaBeacon ? "page_close" : "sign_out" }, player.snap());
  if (viaBeacon) {
    if (navigator.sendBeacon) navigator.sendBeacon(url, new Blob([JSON.stringify({ finished })], { type: "text/plain" }));
    return null;
  }
  return api(url, { finished }).catch(() => {
    if (navigator.sendBeacon) navigator.sendBeacon(url, new Blob([JSON.stringify({ finished })], { type: "text/plain" }));
  });
}
// Reload / closed tab mid-session: save the song playing now, so coming back continues the session.
addEventListener("pagehide", () => { if (st.view === "player" || st.view === "pre") suspendSession(true); });

/** Forget this browser's participant (their data stays on the server) and go back to the start screen. */
async function signOut() {
  if (!st.userId) return viewConsent();
  const mins = st.cfg?.resume_window_minutes || 30;
  const inSession = ["pre", "player"].includes(st.view);
  const msg = inSession
    ? `Sign out of ${st.userId}?

Your progress in this session is saved. Sign back in with your ID within ${mins} minutes to continue where you left off.`
    : st.view === "post"
      ? `Sign out of ${st.userId}?

Your listening is saved. Sign back in with your ID to answer the questions about this session.`
      : `Sign out of ${st.userId}?

Write this ID down first. You can continue later by entering it on the start screen.`;
  if (!confirm(msg)) return;
  if (inSession) {
    clearTimeout(st.probeTimer);
    await suspendSession(false);
    if (player.m || player.play) player.stop();
  }
  st.ending = false;
  logger.log("sign_out", { view: st.view });
  logger.flush();                                     // events already carry this ID, so they still upload
  localStorage.removeItem(UID_KEY);
  st.userId = null; st.status = null; st.session = null; st.play = null;
  logger.setContext({ user_id: null, session_id: null, condition: null, track_id: null, queue_position: null });
  viewConsent();
}

/** "c9wyr9", "P C9WYR9", "pc9wyr9" -> "P-C9WYR9" */
function normalizeId(raw) {
  let v = String(raw || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  if (v.length === 7 && v[0] === "P") v = v.slice(1);
  return v ? `P-${v}` : "";
}

function showError(msg, retry) {
  const box = document.createElement("div");
  box.className = "error";
  box.innerHTML = `<span>${esc(msg)}</span>`;
  if (retry) {
    const b = document.createElement("button");
    b.className = "btn small"; b.textContent = "Try again";
    b.onclick = () => { box.remove(); retry(); };
    box.append(b);
  }
  (qs(".view") || $app).prepend(box);
}

function toast(msg) {
  document.querySelectorAll(".toast").forEach((t) => t.remove());
  const t = document.createElement("div");
  t.className = "toast"; t.textContent = msg;
  document.body.append(t);
  setTimeout(() => t.remove(), 2600);
}

/** Valence-arousal grid. Returns {el, value()} ; value is null until the participant taps. */
function vaGrid(name) {
  const wrap = document.createElement("div");
  wrap.className = "va";
  wrap.innerHTML = `
    <div class="va-label">⚡ Energetic / tense</div>
    <div class="va-row">
      <div class="va-label side">Unpleasant</div>
      <div class="va-grid" tabindex="0" role="slider" aria-label="${esc(name)}: tap where you are right now">
        <div class="va-axis h"></div><div class="va-axis v"></div><div class="va-dot" hidden></div>
      </div>
      <div class="va-label side">Pleasant</div>
    </div>
    <div class="va-label">🌙 Calm / sleepy</div>`;
  const grid = wrap.querySelector(".va-grid"), dot = wrap.querySelector(".va-dot");
  let val = null;
  const set = (v, a) => {
    val = { valence: Math.max(-1, Math.min(1, v)), arousal: Math.max(-1, Math.min(1, a)) };
    dot.hidden = false;
    dot.style.left = `${(val.valence + 1) * 50}%`;
    dot.style.top = `${(1 - val.arousal) * 50}%`;
    wrap.dispatchEvent(new Event("change"));
  };
  grid.addEventListener("pointerdown", (e) => {
    const r = grid.getBoundingClientRect();
    set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
  });
  grid.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
    if (!d) return;
    e.preventDefault();
    const c = val || { valence: 0, arousal: 0 };
    set(c.valence + d[0], c.arousal + d[1]);
  });
  return { el: wrap, value: () => val && { valence: +val.valence.toFixed(3), arousal: +val.arousal.toFixed(3) },
           restore: (v) => { if (v && Number.isFinite(v.valence) && Number.isFinite(v.arousal)) set(v.valence, v.arousal); } };
}

function needOptions(name) {
  return `<div class="need-tiles">${Object.entries(st.cfg.need_states).map(([k, label]) => `
    <label class="choice"><input type="radio" name="${name}" value="${k}">
      <span class="need-tile"><span class="emo">${NEED_ICONS[k] || "🎵"}</span><b>${esc(label)}</b></span></label>`).join("")}</div>`;
}

const qLabel = (n, text) => `<div class="q-label"><span class="q-step">${n}</span><h3>${esc(text)}</h3></div>`;

/** Track tile for onboarding and "Your music". */
function tile(t, extra = "") {
  return `
    <div class="tile" data-id="${t.track_id}">
      <div class="art-wrap">${art(t.track_id)}
        <button class="play-fab" data-id="${t.track_id}" aria-label="Preview ${esc(t.title)}">${icon("play")}</button>
      </div>
      <div><div class="title" title="${esc(t.title)}">${esc(t.title)}</div>
        <div class="sub">${esc(t.artist)}${t.genre ? " · " + esc(t.genre) : ""}</div></div>
      ${extra}
    </div>`;
}

// ---------------------------------------------------------------- boot
async function boot() {
  try { st.cfg = await api("/api/config"); }
  catch (e) {
    frame(null, "hidden", "");
    render(`<div class="card id-card center"><h2>Cannot reach the study server</h2><p class="muted">${esc(e.message)}</p></div>`);
    return;
  }
  st.userId = localStorage.getItem(UID_KEY);
  if (!st.userId) return viewConsent();
  await routeUser();
}

/** toHome: the Home button was pressed, so show Home even when every session is finished. */
async function routeUser(toHome = false) {
  let s;
  try { s = await api(`/api/users/${encodeURIComponent(st.userId)}`); }
  catch (e) {
    if (e.status === 404) { localStorage.removeItem(UID_KEY); st.userId = null; return viewConsent("That participant ID was not found."); }
    return showError(e.message, () => routeUser(toHome));
  }
  st.status = s;
  logger.setContext({ user_id: st.userId, session_id: null, condition: null, track_id: null, queue_position: null });
  if (!s.onboarding_done) return viewOnboarding();
  if (s.open_session && s.open_session.status === "post") {
    st.session = { session_id: s.open_session.session_id };
    logger.setContext({ session_id: st.session.session_id });
    return viewPost();
  }
  if (s.open_session) {                               // signed out / reloaded mid-session: continue it if recent
    const info = await api(`/api/sessions/${s.open_session.session_id}`).catch(() => null);
    if (info && info.resumable) return resumeSession(info);
  }
  if (s.sessions_done >= s.sessions_total && !s.is_pilot && !toHome) return viewDone();
  viewHome(s);
}

async function resumeSession(info) {
  st.session = info;
  logger.setContext({ session_id: info.session_id, condition: info.condition, track_id: null, queue_position: null });
  logger.log("session_resume", { status: info.status, idle_minutes: info.idle_minutes });
  if (info.status === "pre") return viewPre();
  st.chip = info.show_mood_chip ? (info.current_mood || info.pre_need_state) : null;
  st.listenedDone = info.listened_sec || 0;
  st.errors = 0; st.ending = false; st.busy = false;
  viewPlayer();
  try {
    const next = await api(`/api/sessions/${info.session_id}/resume`, { local_hour: localHour() });
    await startPlay(next);
    toast(player.a.paused ? "Welcome back! Press ▶ to continue your session." : "Welcome back! Continuing your session.");
  } catch (e) {
    if (e.status === 409) { toast(e.message); return routeUser(true); }
    showError(e.message, () => resumeSession(info));
  }
}

// ---------------------------------------------------------------- consent + ID
function viewConsent(note) {
  frame(null, "hidden", "");
  render(`
    <div class="card split">
      <section class="hero">
        <div class="brand-row">${BRAND}<span>attune</span></div>
        <div class="stack">${art(11)}${art(23)}${art(37)}</div>
        <span class="eyebrow">Research study · 3 short sessions</span>
        <h1>What kind of music would help you right now?</h1>
        <p>A study on music recommendations that respond to how you feel.</p>
        ${PILOT ? `<span class="pill warn">Pilot mode</span>` : ""}
      </section>
      <div class="pane">
        <h2>Before you join</h2>
        ${note ? `<p class="error-inline">${esc(note)}</p>` : ""}
        <div class="consent">${st.cfg.consent_text.map((p) => `<p>${esc(p)}</p>`).join("")}</div>
        <label class="check"><input type="checkbox" id="agree"> I am 18 or older, I have read the information above, and I agree to take part.</label>
        <button class="btn primary block" id="go" disabled>I agree, let's start ${icon("arrow")}</button>
        <section class="returning-box" aria-labelledby="ret-h">
          <h3 id="ret-h">Already taking part?</h3>
          <p class="muted">Enter your participant ID to continue where you left off.</p>
          <div class="row">
            <input id="pid" placeholder="P-XXXXXX" autocomplete="off" autocapitalize="characters" spellcheck="false" maxlength="12" aria-label="Participant ID">
            <button class="btn primary" id="resume">Continue ${icon("arrow")}</button>
          </div>
        </section>
      </div>
    </div>`);
  qs("#agree").onchange = (e) => (qs("#go").disabled = !e.target.checked);
  qs("#go").onclick = async () => {
    qs("#go").disabled = true;
    try {
      const r = await api("/api/users", { consent: true, consent_version: st.cfg.consent_version, pilot: PILOT });
      st.userId = r.user_id;
      localStorage.setItem(UID_KEY, st.userId);
      logger.setContext({ user_id: st.userId });
      logger.log("consent_given", { consent_version: st.cfg.consent_version, pilot: PILOT });
      viewId();
    } catch (e) { qs("#go").disabled = false; showError(e.message); }
  };
  const resume = () => {
    const v = normalizeId(qs("#pid").value);
    if (!v) return qs("#pid").focus();
    st.userId = v; localStorage.setItem(UID_KEY, v); routeUser();
  };
  qs("#resume").onclick = resume;
  qs("#pid").onkeydown = (e) => { if (e.key === "Enter") resume(); };
}

function viewId() {
  frame(null, "hidden", "");
  render(`
    <div class="card id-card center">
      <div class="brand-row">${BRAND}<span>attune</span></div>
      <span class="dim">Your participant ID</span>
      <div class="pid-big grad-text">${esc(st.userId)}</div>
      <p class="muted">Please write this down. You need it to continue on another device or to ask us to delete
         your data. It is not linked to your name or email.</p>
      <button class="btn primary block" id="ok">I've noted it ${icon("arrow")}</button>
    </div>`);
  qs("#ok").onclick = viewOnboarding;
}

// ---------------------------------------------------------------- onboarding ratings
async function viewOnboarding() {
  frame("home", "locked", "Build your taste profile");
  let data;
  try { data = await api(`/api/users/${st.userId}/onboarding`); } catch (e) { return showError(e.message, viewOnboarding); }
  const ratings = new Map(), listened = new Map();
  const byId = new Map(data.tracks.map((t) => [t.track_id, t]));
  const preview = makePreview();
  let current = null, started = 0, stopTimer = null;
  const n = data.tracks.length;
  const need = Math.min(n, st.cfg.onboarding_min_ratings || 10);

  const stopPreview = () => {
    if (current !== null) listened.set(current, (listened.get(current) || 0) + (performance.now() - started) / 1000);
    preview.stop(); clearTimeout(stopTimer);
    qsa(".play-fab").forEach((b) => { b.innerHTML = icon("play"); b.classList.remove("playing"); });
    current = null;
  };

  render(`
    <section class="hero">
      <span class="eyebrow">Step 1 · Your taste</span>
      <h1>Tell us what you like</h1>
      <p>Tap ▶ for a short preview, then mark songs <b>Like</b> or <b>Nope</b>. Rate <b>at least ${need}</b>; more ratings give you better music. This sets your starting taste profile.</p>
    </section>
    <div class="tiles">
      ${data.tracks.map((t) => tile(t, `
        <div class="rate-btns">
          <button class="btn like" data-v="1" aria-label="Like">${icon("heart")} Like</button>
          <button class="btn dislike" data-v="-1" aria-label="Not for me">${icon("x")} Nope</button>
        </div>`)).join("")}
    </div>
    <div class="sticky-bar">
      <span class="rate-label" id="ratelabel"><b id="count">0</b> rated · at least ${need}</span>
      <div class="progress"><div id="prog"></div></div>
      <label class="sticky-vol" title="Preview volume">${icon("vol")}<input type="range" id="pvol" min="0" max="1" step="0.01" aria-label="Preview volume"></label>
      <button class="btn primary" id="done" disabled>Continue ${icon("arrow")}</button>
    </div>`);
  const pvol = qs("#pvol");
  pvol.value = savedVolume();
  pvol.style.setProperty("--fill", `${pvol.value * 100}%`);
  pvol.oninput = () => {
    const v = +pvol.value;
    preview.setVolume(v);
    localStorage.setItem(VOL_KEY, v);
    pvol.style.setProperty("--fill", `${v * 100}%`);
  };

  onLeave = stopPreview;
  qsa(".play-fab").forEach((b) => (b.onclick = () => {
    const id = +b.dataset.id;
    if (current === id) { stopPreview(); return; }
    stopPreview();
    current = id; started = performance.now();
    const t = byId.get(id), d = t.duration || 0;
    preview.play(t, Math.min(d * 0.3, Math.max(0, d - data.preview_sec)));
    b.innerHTML = icon("pause"); b.classList.add("playing");
    logger.log("onboarding_preview", { track_id: id });
    stopTimer = setTimeout(stopPreview, data.preview_sec * 1000);
  }));
  const showRating = (item, v) => {
    const id = +item.dataset.id;
    ratings.set(id, v);
    const b = item.querySelector(v > 0 ? ".like" : ".dislike");
    item.querySelectorAll(".rate-btns .btn").forEach((x) => x.classList.toggle("on", x === b));
    item.classList.toggle("rated-like", v > 0);
    item.classList.toggle("rated-dislike", v < 0);
    qs("#prog").style.width = `${Math.min(100, (100 * ratings.size) / need)}%`;
    qs("#done").disabled = ratings.size < need;
    qs("#ratelabel").classList.toggle("ready", ratings.size >= need);
    qs("#ratelabel").innerHTML = ratings.size >= need
      ? `${icon("check")} <b>${ratings.size}</b> rated · you can continue`
      : `<b id="count">${ratings.size}</b> rated · at least ${need}`;
  };
  // Ratings saved earlier (signed out / reloaded mid-onboarding) come back already marked.
  for (const [id, v] of Object.entries(data.ratings || {})) {
    const item = qs(`.tile[data-id="${id}"]`);
    if (item) showRating(item, v);
  }
  qsa(".rate-btns .btn").forEach((b) => (b.onclick = () => {
    const item = b.closest(".tile"), id = +item.dataset.id, v = +b.dataset.v;
    showRating(item, v);
    // Saved right away, so nothing is lost if the participant signs out before pressing Continue.
    api(`/api/users/${st.userId}/rate`, { track_id: id, rating: v, preview_listened_sec: +(listened.get(id) || 0).toFixed(1) })
      .catch(() => {});
  }));
  qs("#done").onclick = async () => {
    stopPreview();
    qs("#done").disabled = true;
    const body = { ratings: [...ratings].map(([track_id, rating]) => ({ track_id, rating, preview_listened_sec: +(listened.get(track_id) || 0).toFixed(1) })) };
    try {
      await api(`/api/users/${st.userId}/ratings`, body);
      logger.log("onboarding_done", { n_like: body.ratings.filter((r) => r.rating > 0).length });
      routeUser();
    } catch (e) { qs("#done").disabled = false; showError(e.message); }
  };
}

// ---------------------------------------------------------------- home
function viewHome(s) {
  frame("home", "free", "Home");
  const done = s.sessions_done, total = s.sessions_total, n = Math.min(done + 1, total);
  const allDone = done >= total;
  const finished = allDone && !s.is_pilot;          // real participant with every session done: nothing to start
  const mins = st.cfg.session_minutes_target;
  const sessions = Array.from({ length: total }, (_, i) => {
    const cls = i < done ? "done" : i === done ? "next" : "later";
    const label = i < done ? "Completed" : i === done ? "Up next" : "Later";
    return `<div class="card sess-card ${cls}"><div class="sess-num">${i < done ? icon("check") : i + 1}</div>
      <div><h3>Session ${i + 1}</h3><div class="dim">${label}</div></div></div>`;
  }).join("");

  render(`
    <section class="hero">
      ${finished ? `
      <span class="eyebrow">All ${total} sessions done</span>
      <h1>You've finished the study 🎉</h1>
      <p>Thank you for taking part! Your songs from the study are waiting in <b>Your music</b>.</p>
      <div class="hero-actions">
        <button class="btn white" id="seemusic">${icon("music")} See your music</button>
      </div>` : `
      <span class="eyebrow">${allDone ? "Pilot · extra session" : `Session ${n} of ${total}`}</span>
      <h1>${done === 0 ? "Ready for your first listening session?" : "Ready for your next listening session?"}</h1>
      <p>Start when you'd normally have music on: studying, commuting, winding down. Keep doing your thing; we'll handle the music.</p>
      <div class="hero-actions">
        <button class="btn white" id="start">${icon("play")} Start session</button>
        <span class="pill">${icon("clock")} about ${mins} min</span>
      </div>`}
      <div class="hero-art">${art(101)}${art(202)}</div>
    </section>
    <div class="grid-3">${sessions}</div>
    ${finished ? "" : `<section class="card">
      <div class="card-h"><h3>How it works</h3></div>
      <div class="grid-3">
        <div class="tip"><span class="ic-box">${icon("listen")}</span><div><b>Use it like any music app</b><p class="dim">Pause, skip, replay or change the volume whenever you like.</p></div></div>
        <div class="tip"><span class="ic-box">${icon("sliders")}</span><div><b>Quick check-ins</b><p class="dim">A one-tap 1–5 question every few songs, plus short questions before and after.</p></div></div>
        <div class="tip"><span class="ic-box">${icon("clock")}</span><div><b>Different moments</b><p class="dim">${done > 0 ? "If you can, do this session at a different time or day than the last one." : "Each session works best at a real listening moment of your day."}</p></div></div>
      </div>
    </section>`}
    ${PILOT ? `<section class="card pilot-card"><span class="pill warn">Pilot</span>
        <label>Condition <select id="cond"><option value="">assigned</option><option>A</option><option>B</option><option>C</option></select></label>
        ${done > 0 ? `<button class="link" id="enddemo">Preview the end-of-study screen</button>` : ""}</section>` : ""}`);

  if (qs("#enddemo")) qs("#enddemo").onclick = () => viewDone(true);
  if (finished) { qs("#seemusic").onclick = () => viewDone(); return; }
  qs("#start").onclick = async () => {
    qs("#start").disabled = true;
    try {
      const body = { user_id: st.userId, local_hour: localHour(), tz_offset_min: tzOffsetMin() };
      const c = PILOT && qs("#cond").value; if (c) body.condition_override = c;
      st.session = await api("/api/sessions", body);
      logger.setContext({ session_id: st.session.session_id, condition: st.session.condition, track_id: null, queue_position: null });
      logger.log("session_created", { session_index: st.session.session_index });
      viewPre();
    } catch (e) { qs("#start").disabled = false; showError(e.message); }
  };
}

// ---------------------------------------------------------------- study info
function viewAbout() {
  frame("about", "free", "Study info");
  render(`
    <div class="grid-2">
      <section class="card">
        <span class="dim">Your participant ID</span>
        <div class="pid-big grad-text">${esc(st.userId)}</div>
        <p class="muted">Use it to continue on another device, or send it to the research team to ask questions or have your data deleted.</p>
      </section>
      <section class="card">
        <div class="card-h"><h3>${icon("about")} What we record</h3></div>
        <p class="muted">${esc(st.cfg.consent_text[1] || "")}</p>
      </section>
    </div>
    <section class="card">
      <div class="card-h"><h3>About this study</h3></div>
      ${st.cfg.consent_text.map((p) => `<p class="muted">${esc(p)}</p>`).join("")}
    </section>
    <section class="card signout-card">
      <div><h3>${icon("logout")} Sign out</h3>
        <p class="muted">Leave this participant on this device. Your answers stay saved; enter your ID on the start screen to continue later.</p></div>
      <button class="btn" id="signout-about">${icon("logout")} Sign out</button>
    </section>`);
  qs("#signout-about").onclick = signOut;
}

// ---------------------------------------------------------------- end of study + "Your music"
async function viewDone(isPreview = false) {
  frame(isPreview ? "home" : "music", "free", isPreview ? "End-of-study screen (pilot preview)" : "Your music");
  logger.setContext({ session_id: null, condition: null, track_id: null, queue_position: null });
  const left = st.status ? st.status.sessions_total - st.status.sessions_done : 0;
  render(`
    ${isPreview ? `<div class="note">${icon("about")}<span><b>Pilot preview.</b> Participants see this only after their last session.
      ${left > 0 ? `You still have ${left} session${left > 1 ? "s" : ""} to go.` : ""}</span>
      <button class="btn small" id="backhome" style="margin-left:auto">${icon("home")} Back to Home</button></div>` : ""}
    <section class="hero">
      <span class="eyebrow">Study complete</span>
      <h1>Thank you! 💜</h1>
      <p>You finished all listening sessions. Your participant ID is <b>${esc(st.userId)}</b>.</p>
      <div class="hero-art">${art(303)}${art(404)}</div>
    </section>
    <section class="card">
      <div class="card-h"><h3>Debrief</h3></div>
      <p class="muted">The study compared three ways of choosing songs: by your taste only, by signals from how you
      listened (skips, volume, time of day), and by the mood you selected. Contact the research team with your
      participant ID if you have questions or want your data removed.</p>
    </section>
    <div id="mymusic"><section class="card"><p class="muted">Loading your music…</p></section></div>`);

  if (qs("#backhome")) qs("#backhome").onclick = routeUser;
  let data;
  try { data = await api(`/api/users/${st.userId}/my-music`); }
  catch (e) { qs("#mymusic").remove(); return; }

  const all = [...data.enjoyed, ...data.new];
  const where = all.some((t) => t.youtube_id) ? "Find them on YouTube or your usual music app." : "Find them on freemusicarchive.org.";
  const lic = (t) => t.youtube_id ? (t.origin === "opm" ? "OPM" : "") : t.license;
  const block = (title, sub, tracks) => !tracks.length ? "" : `
    <section class="card"><div class="card-h"><div><h2>${title}</h2><p class="dim">${sub}</p></div></div>
      <div class="tiles">${tracks.map((t) => tile(t, `<div class="lic">${esc(lic(t))}</div>`)).join("")}</div></section>`;
  qs("#mymusic").outerHTML = `<div id="mymusic" class="view">
    ${block("Songs you enjoyed", "Tracks you played through or rated highly during the study.", data.enjoyed)}
    ${block("You might also like", `New picks based on everything you told us. ${where}`, data.new)}</div>`;

  const byId = new Map(all.map((t) => [String(t.track_id), t]));
  const preview = makePreview();
  let playing = null;
  const reset = () => qsa(".play-fab").forEach((b) => { b.innerHTML = icon("play"); b.classList.remove("playing"); });
  preview.onended = () => { preview.stop(); reset(); playing = null; };
  onLeave = () => preview.stop();
  qsa(".play-fab").forEach((b) => (b.onclick = () => {
    reset();
    if (playing === b.dataset.id) { preview.stop(); playing = null; return; }
    playing = b.dataset.id;
    preview.play(byId.get(b.dataset.id));
    b.innerHTML = icon("pause"); b.classList.add("playing");
    logger.log("my_music_play", { track_id: +b.dataset.id });
  }));
}

// ---------------------------------------------------------------- pre-session
function viewPre() {
  frame("listen", "locked", "Before you start");
  st.view = "pre";
  const ps = st.cfg.pre_session;
  render(`
    <section class="card">
      <div class="q-section">${qLabel(1, ps.need_question)}${needOptions("need")}</div>
      <div class="q-section">${qLabel(2, ps.activity_question)}
        <div class="chips">${ps.activities.map((a) => `<label class="choice"><input type="radio" name="act" value="${esc(a)}"><span class="chip-l">${esc(a)}</span></label>`).join("")}</div></div>
      <div class="q-section">${qLabel(3, "How do you feel right now?")}
        <div class="grid-2"><p class="muted">Tap the spot on the square that matches you best. Left to right goes from unpleasant to pleasant, bottom to top from calm to energetic.</p><div id="va"></div></div></div>
      <div class="q-section"><button class="btn primary block" id="go" disabled>${icon("play")} Start listening</button></div>
    </section>`);
  const grid = vaGrid("Pre-session feeling");
  qs("#va").append(grid.el);
  // Draft kept in this browser, so signing out / reloading before "Start listening" keeps the answers.
  const DRAFT = `empathy_pre_${st.session.session_id}`;
  const draft = JSON.parse(localStorage.getItem(DRAFT) || "null");
  if (draft) {
    if (draft.need) { const r = qs(`input[name=need][value="${draft.need}"]`); if (r) r.checked = true; }
    if (draft.act) { const r = [...qsa("input[name=act]")].find((x) => x.value === draft.act); if (r) r.checked = true; }
    grid.restore(draft.va);
  }
  const saveDraft = () => localStorage.setItem(DRAFT, JSON.stringify({
    need: qs("input[name=need]:checked")?.value || null, act: qs("input[name=act]:checked")?.value || null, va: grid.value() }));
  qs(".view").addEventListener("change", saveDraft);
  grid.el.addEventListener("change", saveDraft);
  const check = () => (qs("#go").disabled = !(qs("input[name=need]:checked") && grid.value()));
  qs(".view").addEventListener("change", check);
  grid.el.addEventListener("change", check);
  check();                                           // a restored draft may already be complete
  qs("#go").onclick = async () => {
    qs("#go").disabled = true;
    const body = {
      need_state: qs("input[name=need]:checked").value, activity: qs("input[name=act]:checked")?.value || null,
      ...grid.value(), client_ts_ms: Date.now(), local_hour: localHour(),
    };
    try {
      const first = await api(`/api/sessions/${st.session.session_id}/pre`, body);
      logger.log("pre_submit", body);
      localStorage.removeItem(DRAFT);
      st.chip = st.session.show_mood_chip ? body.need_state : null;
      st.listenedDone = 0; st.errors = 0; st.ending = false;
      viewPlayer();
      await startPlay(first);
    } catch (e) { qs("#go").disabled = false; showError(e.message); }
  };
}

// ---------------------------------------------------------------- player
function viewPlayer() {
  const s = st.session;
  frame("listen", "locked", `Now playing <span class="dim">· Session ${s.session_index + 1} of ${s.sessions_total}</span>`);
  st.view = "player";
  render(`
    <div class="player-grid">
      <section class="card now-card">
        <div class="now-bg" id="nowbg"></div>
        <div class="now-art spin" id="art">♪</div>
        <div class="now-video" id="video" hidden></div>
        <div><div class="now-title" id="title">Loading…</div><div class="now-artist" id="artist"></div><div class="license" id="license"></div></div>
        <div class="seek-wrap"><div class="seek" id="seek" role="slider" aria-label="Seek"><div id="seekfill"></div></div>
          <div class="times"><span id="pos">0:00</span><span id="dur">0:00</span></div></div>
        <div class="controls">
          <button class="ctl" id="replay" title="Play again from the start" aria-label="Replay">${icon("replay")}</button>
          <button class="ctl big" id="pp" aria-label="Play or pause">${icon("pause")}</button>
          <button class="ctl" id="next" title="Next song" aria-label="Next">${icon("next")}</button>
        </div>
        <div class="volume">
          <button class="ctl small" id="mute" aria-label="Mute">${icon("vol")}</button>
          <input type="range" id="vol" min="0" max="1" step="0.01" aria-label="Volume">
        </div>
      </section>

      <div class="side-stack">
        <div id="probe"></div>
        <div id="banner"></div>
        <section class="card ring-card">
          <div class="ring">
            <svg viewBox="0 0 100 100"><defs><linearGradient id="ringGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stop-color="#ff4fa3"/><stop offset=".5" stop-color="#a855f7"/><stop offset="1" stop-color="#4f8cff"/></linearGradient></defs>
              <circle class="track" cx="50" cy="50" r="40" fill="none" stroke-width="10"/>
              <circle class="bar" id="ringbar" cx="50" cy="50" r="40" fill="none" stroke-width="10" stroke-linecap="round"
                stroke-dasharray="${RING}" stroke-dashoffset="${RING}"/></svg>
            <div class="ring-txt" id="ringpct">0%</div>
          </div>
          <div class="ring-info"><span class="dim">Listening time</span>
            <span class="big" id="elapsed">0:00</span>
            <span class="dim">of about ${st.cfg.session_minutes_target} minutes</span></div>
        </section>

        ${s.show_mood_chip ? `
          <section class="card"><div class="card-h"><h3>What do you need now?</h3></div>
            <div class="mood-chips">${Object.entries(st.cfg.need_states).map(([k, l]) => `<button class="chip ${k === st.chip ? "on" : ""}" data-mood="${k}">${NEED_ICONS[k] || ""} ${esc(l)}</button>`).join("")}</div>
            <p class="dim" style="margin-top:.6rem">Applies from the next song.</p></section>` : ""}

        <section class="card queue-card">
          <div class="card-h"><h3>${icon("list")} Up next</h3>
            <button class="btn small" id="qtoggle" aria-expanded="false" aria-controls="upnext">Show</button></div>
          <ol class="upnext" id="upnext" hidden></ol>
        </section>

        <div class="end-row">
          <button class="btn" id="finish" disabled>${icon("check")} Finish session</button>
          <button class="link" id="early">Stop early</button>
        </div>
      </div>
    </div>`);

  const a = player.a;
  if (player.yt) player.yt.destroy();               // the previous session's embed went away with the old view
  const v0 = savedVolume();                          // start at the volume chosen during onboarding / last session
  player.html.volume = v0;
  if (player.yt) player.yt.volume = v0;
  qs("#vol").value = a.volume;
  // Up Next is hidden by default. If it is open (or was closed only seconds ago) when the track changes, the app
  // plays exactly the list the participant saw; otherwise it re-ranks first (see onTrackEnded).
  st.queueOpen = false;
  st.queueClosedAt = -Infinity;
  const setQueue = async (open) => {
    // Reopened after a while (or first time this song): re-rank first, so the list reflects what happened since.
    // Within the keep window (just closed and reopened) the participant sees the same list.
    const stale = open && performance.now() - st.queueClosedAt > (st.cfg.queue_keep_seconds || 10) * 1000;
    st.queueOpen = open;
    if (!open) st.queueClosedAt = performance.now();
    qs("#upnext").hidden = !open;
    qs("#qtoggle").textContent = open ? "Hide" : "Show";
    qs("#qtoggle").setAttribute("aria-expanded", String(open));
    if (open && stale && !st.busy) await refreshQueue();
    if (!st.queueOpen) return;                         // closed again while refreshing
    logger.log(open ? "queue_open" : "queue_close",
      open ? { shown: (st.play?.up_next || []).map((t) => t.track_id) } : null, player.snap());
  };
  qs("#qtoggle").onclick = () => setQueue(!st.queueOpen);
  qs("#pp").onclick = () => player.togglePause();
  qs("#next").onclick = () => player.next();
  qs("#replay").onclick = () => player.replay();
  qs("#vol").oninput = (e) => { player.setVolume(+e.target.value); localStorage.setItem(VOL_KEY, e.target.value); };
  qs("#mute").onclick = () => player.toggleMute();
  qs("#seek").onclick = (e) => { const r = e.currentTarget.getBoundingClientRect(); player.seekTo((e.clientX - r.left) / r.width); };
  qs("#finish").onclick = () => endSession("user_finished");
  qs("#early").onclick = () => { if (confirm("Stop this session now? You'll still answer a few short questions.")) endSession("user_early"); };
  qsa(".mood-chips .chip").forEach((b) => (b.onclick = async () => {
    const mood = b.dataset.mood;
    try {
      await api(`/api/sessions/${st.session.session_id}/mood`, { mood });
      st.chip = mood;
      qsa(".mood-chips .chip").forEach((x) => x.classList.toggle("on", x === b));
      logger.log("mood_chip", { mood }, player.snap());
      toast("Got it. The next songs will follow this.");
    } catch (e) { toast(e.message); }
  }));

  player.onControls = updateControls;
  player.onTick = updateProgress;
  player.onEnded = onTrackEnded;
  updateControls();
}

function updateControls() {
  const a = player.a, pp = qs("#pp"); if (!pp) return;
  pp.innerHTML = icon(a.paused ? "play" : "pause");
  qs("#art").classList.toggle("spin", !a.paused);
  qs("#mute").innerHTML = icon(a.muted || a.volume === 0 ? "mute" : "vol");
  const vol = qs("#vol");
  if (+vol.value !== a.volume) vol.value = a.volume;
  vol.style.setProperty("--fill", `${(a.muted ? 0 : a.volume) * 100}%`);
}

function updateProgress() {
  if (!qs("#pos")) return;
  const a = player.a, d = player.duration();
  qs("#pos").textContent = fmt(a.currentTime);
  qs("#dur").textContent = fmt(d);
  qs("#seekfill").style.width = `${d ? (100 * a.currentTime) / d : 0}%`;
  const total = st.listenedDone + (player.m ? player.m.listened : 0);
  const target = st.cfg.session_minutes_target * 60;
  const frac = Math.min(1, total / target);
  qs("#elapsed").textContent = fmt(total);
  qs("#ringbar").setAttribute("stroke-dashoffset", RING * (1 - frac));
  qs("#ringpct").textContent = `${Math.round(frac * 100)}%`;
  qs("#finish").disabled = total < st.cfg.session_minutes_min * 60;
  if (total >= target && !qs("#banner").textContent) {
    qs("#banner").innerHTML = `<div class="note">${icon("clock")} Almost done. The session finishes after this song, or press “Finish session”.</div>`;
  }
}

function renderTrack(play) {
  const t = play.track;
  qs("#title").textContent = t.title;
  qs("#artist").textContent = t.artist + (t.genre ? " · " + t.genre : "");
  qs("#license").textContent = t.youtube_id ? "Streaming via YouTube" : t.license ? `Free Music Archive · ${t.license}` : "";
  qs("#art").hidden = !!t.youtube_id;
  qs("#video").hidden = !t.youtube_id;
  if (t.youtube_id && player.yt && !player.yt.attached) player.yt.attach(qs("#video")).catch((e) => toast(e.message));
  qs("#art").setAttribute("style", artStyle(t.track_id));
  qs("#art").textContent = "";
  qs("#nowbg").setAttribute("style", artStyle(t.track_id));
  renderUpNext(play.up_next);
  updateProgress();
}

function renderUpNext(list) {
  qs("#upnext").innerHTML = list.map((u, i) => `
    <li><span class="n">${i + 1}</span>${art(u.track_id)}
      <div class="meta"><div class="title">${esc(u.title)}</div><div class="sub">${esc(u.artist)}</div></div></li>`).join("");
}

/** Mid-song re-rank of Up Next (the playing song is not affected). */
async function refreshQueue() {
  const play = st.play;
  if (!play || !qs("#upnext")) return;
  const before = play.up_next.map((t) => t.track_id);
  qs("#upnext").classList.add("updating");
  qs("#qtoggle").disabled = true;
  try {
    const r = await api(`/api/sessions/${st.session.session_id}/queue`, {
      local_hour: localHour(),
      vol_start: player.m ? player.m.vol_start : null,
      vol_now: player.m ? player.effVol() : null,
    });
    if (st.play !== play) return;                      // the song changed meanwhile: that list is already newer
    play.up_next = r.up_next;
    renderUpNext(r.up_next);
    logger.log("queue_refresh", { before, after: r.up_next.map((t) => t.track_id), changed: r.changed,
      target_state: r.target_state ?? null, lambda_used: r.lambda_used ?? null }, player.snap());
  } catch (_) { /* keep the current list */ } finally {
    if (qs("#upnext")) { qs("#upnext").classList.remove("updating"); qs("#qtoggle").disabled = false; }
  }
}

async function startPlay(play) {
  st.play = play;
  renderTrack(play);
  await player.load(play);
  updateControls();
}

async function onTrackEnded(reason) {
  if (st.busy || st.ending) return;
  st.busy = true;
  const fin = player.summary(reason);
  const prev = st.play;
  st.listenedDone += fin.listened_sec || 0;
  st.errors = reason === "error" ? st.errors + 1 : 0;
  if (st.errors >= 3) {
    st.busy = false;
    showError("Songs are not loading. Please check your connection.", () => { st.errors = 0; onTrackEnded("error"); });
    return;
  }
  if (st.listenedDone >= st.cfg.session_minutes_target * 60) { st.busy = false; return endSession("target_reached", fin); }
  try {
    const keepMs = (st.cfg.queue_keep_seconds || 10) * 1000;
    const keep = st.queueOpen || performance.now() - st.queueClosedAt < keepMs;   // participant saw the list
    const next = await api(`/api/sessions/${st.session.session_id}/advance`,
      { finished: fin, local_hour: localHour(), keep_queue: keep });
    await startPlay(next);
    if (next.probe_due) showProbe(prev);
  } catch (e) {
    st.listenedDone -= fin.listened_sec || 0;
    showError(e.message, () => { player.m.closing = false; onTrackEnded(reason); });
  } finally { st.busy = false; }
}

// ---------------------------------------------------------------- in-session fit probe
function showProbe(prev) {
  const p = st.cfg.fit_probe, box = qs("#probe");
  if (!box) return;
  const meta = { queue_position: prev.queue_position, track_id: prev.track.track_id };
  box.innerHTML = `
    <section class="card probe">
      <div class="card-h"><h3>${icon("sliders")} Quick check-in</h3><button class="link" id="probe-skip">Skip</button></div>
      <p>${esc(p.question)}</p>
      <div class="likert">${[1, 2, 3, 4, 5].map((v) => `<button class="lk" data-v="${v}">${v}</button>`).join("")}</div>
      <div class="likert-ends"><span>${esc(p.low)}</span><span>${esc(p.high)}</span></div>
    </section>`;
  logger.log("probe_shown", meta, player.snap());
  const close = async (rating) => {
    clearTimeout(st.probeTimer);
    box.innerHTML = "";
    const body = { ...meta, fit_rating: rating, skipped: rating === null, client_ts_ms: Date.now() };
    logger.log(rating === null ? "probe_skip" : "probe_answer", body, player.snap());
    if (rating !== null) toast("Thanks!");
    api(`/api/sessions/${st.session.session_id}/probe`, body).catch(() => {});
  };
  qsa(".lk", box).forEach((b) => (b.onclick = () => close(+b.dataset.v)));
  qs("#probe-skip", box).onclick = () => close(null);
  st.probeTimer = setTimeout(() => close(null), 60000);
}

// ---------------------------------------------------------------- end + post-session
async function endSession(reason, finished) {
  if (st.ending) return;
  st.ending = true;
  clearTimeout(st.probeTimer);
  const fin = finished || (player.m ? player.summary("session_end") : null);
  logger.log("session_end", { reason }, player.snap());
  player.stop();
  try {
    await api(`/api/sessions/${st.session.session_id}/end`, { finished: fin, reason });
  } catch (e) {
    st.ending = false;
    return showError(e.message, () => endSession(reason, fin));
  }
  logger.setContext({ track_id: null, queue_position: null });
  logger.flush();
  viewPost();
}

function viewPost() {
  frame("listen", "locked", "About this session");
  st.view = "post";
  const ps = st.cfg.post_session, sc = ps.scale;
  render(`
    <section class="hero">
      <span class="eyebrow">Session finished</span>
      <h1>Nice listening! 🎧</h1>
      <p>A few quick questions about this session, then you're done for now.</p>
    </section>
    <section class="card">
      <div class="q-section">${qLabel(1, "How do you feel right now?")}
        <div class="grid-2"><p class="muted">Tap the spot that matches you best now.</p><div id="va"></div></div></div>
      <div class="q-section">${qLabel(2, "How much do you agree?")}
        <div class="items">${ps.items.map((it) => `
          <fieldset class="item" data-id="${it.id}">
            <legend>${esc(it.text)}</legend>
            <div class="likert-row">
              <span class="lk-end lk-low">${esc(sc.low)}</span>
              <div class="likert">${Array.from({ length: sc.max - sc.min + 1 }, (_, i) => sc.min + i).map((v) => `
                <label class="lk-radio"><input type="radio" name="${it.id}" value="${v}"><span>${v}</span></label>`).join("")}</div>
              <span class="lk-end">${esc(sc.high)}</span>
            </div>
          </fieldset>`).join("")}</div></div>
      <div class="q-section">${qLabel(3, ps.open_question)}<textarea id="open" rows="3" maxlength="4000" placeholder="Optional"></textarea></div>
      <div class="q-section"><button class="btn primary block" id="send" disabled>Submit ${icon("arrow")}</button></div>
    </section>`);
  const grid = vaGrid("Post-session feeling");
  qs("#va").append(grid.el);
  const answers = () => Object.fromEntries(ps.items.map((it) => [it.id, +(qs(`input[name="${it.id}"]:checked`)?.value || 0)]));
  const check = () => (qs("#send").disabled = !(grid.value() && Object.values(answers()).every((v) => v > 0)));
  qs(".view").addEventListener("change", check);
  grid.el.addEventListener("change", check);
  qs("#send").onclick = async () => {
    qs("#send").disabled = true;
    const body = { ...grid.value(), answers: answers(),
                   open_text: qs("#open").value.trim() || null, client_ts_ms: Date.now() };
    try {
      const r = await api(`/api/sessions/${st.session.session_id}/post`, body);
      logger.log("post_submit", { n_items: Object.keys(body.answers).length });
      logger.setContext({ session_id: null, condition: null });
      if (r.sessions_done >= r.sessions_total && !PILOT) { st.status = { ...(st.status || {}), sessions_done: r.sessions_done, sessions_total: r.sessions_total }; viewDone(); }
      else { toast("Session saved. Thank you!"); routeUser(); }
    } catch (e) { qs("#send").disabled = false; showError(e.message); }
  };
}

boot();
