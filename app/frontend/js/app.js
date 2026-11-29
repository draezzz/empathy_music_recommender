// EMPATHY Study 2 participant app.
// Flow: consent -> participant ID -> onboarding ratings -> [pre-session -> listening (+ fit probes) -> post-session] x 3
import { api, localHour, tzOffsetMin } from "./api.js";
import { logger } from "./logger.js";
import { Player } from "./player.js";

const $app = document.getElementById("app");
const player = new Player(document.getElementById("audio"));
const params = new URLSearchParams(location.search);
const PILOT = params.get("pilot") === "1";
const UID_KEY = "empathy_uid";

const st = {
  cfg: null, userId: null, session: null, play: null, upNext: [],
  listenedDone: 0, busy: false, errors: 0, probeTimer: null, chip: null, ending: false,
};

// ---------------------------------------------------------------- utilities
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (sec) => { sec = Math.max(0, Math.floor(sec || 0)); return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`; };
const qs = (sel, root = $app) => root.querySelector(sel);
const qsa = (sel, root = $app) => [...root.querySelectorAll(sel)];

function render(html) { $app.innerHTML = html; window.scrollTo(0, 0); }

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
  $app.prepend(box);
}

function toast(msg) {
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
    <div class="va-label top">Energetic / tense</div>
    <div class="va-row">
      <div class="va-label side">Unpleasant</div>
      <div class="va-grid" tabindex="0" role="slider" aria-label="${esc(name)}: tap where you are right now">
        <div class="va-axis h"></div><div class="va-axis v"></div><div class="va-dot" hidden></div>
      </div>
      <div class="va-label side">Pleasant</div>
    </div>
    <div class="va-label">Calm / sleepy</div>`;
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
  return { el: wrap, value: () => val && { valence: +val.valence.toFixed(3), arousal: +val.arousal.toFixed(3) } };
}

function needOptions(name, selected) {
  return Object.entries(st.cfg.need_states).map(([k, label]) => `
    <label class="choice"><input type="radio" name="${name}" value="${k}" ${k === selected ? "checked" : ""}><span>${esc(label)}</span></label>`).join("");
}

// ---------------------------------------------------------------- boot
async function boot() {
  try { st.cfg = await api("/api/config"); }
  catch (e) { render(`<div class="card"><h1>Cannot reach the study server</h1><p>${esc(e.message)}</p></div>`); return; }
  st.userId = localStorage.getItem(UID_KEY);
  if (!st.userId) return viewConsent();
  await routeUser();
}

async function routeUser() {
  let s;
  try { s = await api(`/api/users/${encodeURIComponent(st.userId)}`); }
  catch (e) {
    if (e.status === 404) { localStorage.removeItem(UID_KEY); st.userId = null; return viewConsent("That participant ID was not found."); }
    return showError(e.message, routeUser);
  }
  logger.setContext({ user_id: st.userId, session_id: null, condition: null, track_id: null, queue_position: null });
  if (!s.onboarding_done) return viewOnboarding();
  if (s.open_session && s.open_session.status === "post") {
    st.session = { session_id: s.open_session.session_id };
    logger.setContext({ session_id: st.session.session_id });
    return viewPost();
  }
  if (s.sessions_done >= s.sessions_total && !s.is_pilot) return viewDone();
  viewHome(s);
}

// ---------------------------------------------------------------- consent + ID
function viewConsent(note) {
  render(`
    <div class="card">
      <h1>What kind of music would help you right now?</h1>
      <p class="muted">A study on music recommendations that respond to how you feel.</p>
      ${note ? `<p class="error-inline">${esc(note)}</p>` : ""}
      ${PILOT ? `<p class="pill">Pilot mode</p>` : ""}
      <div class="consent">${st.cfg.consent_text.map((p) => `<p>${esc(p)}</p>`).join("")}</div>
      <label class="check"><input type="checkbox" id="agree"> I am 18 or older, I have read the information above, and I agree to take part.</label>
      <button class="btn primary" id="go" disabled>I agree, start</button>
      <details class="returning"><summary>I already have a participant ID</summary>
        <div class="row"><input id="pid" placeholder="P-XXXXXX" autocomplete="off" maxlength="8"><button class="btn" id="resume">Continue</button></div>
      </details>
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
  qs("#resume").onclick = () => {
    const v = qs("#pid").value.trim().toUpperCase();
    if (!v) return;
    st.userId = v; localStorage.setItem(UID_KEY, v); routeUser();
  };
}

function viewId() {
  render(`
    <div class="card center">
      <h2>Your participant ID</h2>
      <div class="pid">${esc(st.userId)}</div>
      <p>Please write this down. You need it to continue on another device or to ask us to delete your data.
         It is not linked to your name or email.</p>
      <button class="btn primary" id="ok">I've noted it</button>
    </div>`);
  qs("#ok").onclick = viewOnboarding;
}

// ---------------------------------------------------------------- onboarding ratings
async function viewOnboarding() {
  let data;
  try { data = await api(`/api/users/${st.userId}/onboarding`); } catch (e) { return showError(e.message, viewOnboarding); }
  const ratings = new Map(), listened = new Map();
  const preview = new Audio();
  let current = null, started = 0, stopTimer = null;

  const stopPreview = () => {
    if (current !== null) listened.set(current, (listened.get(current) || 0) + (performance.now() - started) / 1000);
    preview.pause(); clearTimeout(stopTimer);
    qsa(".preview").forEach((b) => (b.textContent = "▶ Preview"));
    current = null;
  };

  render(`
    <div class="card">
      <h2>Tell us what you like</h2>
      <p>Listen to a short preview if you want, then mark each track as <b>like</b> or <b>not for me</b>.
         This builds your starting taste profile.</p>
      <p class="progress-text"><span id="count">0</span> / ${data.tracks.length} rated</p>
      <div class="rate-list">
        ${data.tracks.map((t) => `
          <div class="rate-item" data-id="${t.track_id}">
            <button class="btn small preview" data-id="${t.track_id}">▶ Preview</button>
            <div class="meta"><div class="title">${esc(t.title)}</div><div class="muted">${esc(t.artist)}${t.genre ? " · " + esc(t.genre) : ""}</div></div>
            <div class="rate-btns">
              <button class="btn small like" data-v="1" aria-label="Like">👍</button>
              <button class="btn small dislike" data-v="-1" aria-label="Not for me">👎</button>
            </div>
          </div>`).join("")}
      </div>
      <button class="btn primary" id="done" disabled>Continue</button>
    </div>`);

  qsa(".preview").forEach((b) => (b.onclick = () => {
    const id = +b.dataset.id, t = data.tracks.find((x) => x.track_id === id);
    if (current === id) { stopPreview(); return; }
    stopPreview();
    current = id; started = performance.now();
    preview.src = t.audio_url;
    preview.onloadedmetadata = () => { preview.currentTime = Math.min(preview.duration * 0.3, Math.max(0, preview.duration - data.preview_sec)); };
    preview.play().catch(() => {});
    b.textContent = "■ Stop";
    logger.log("onboarding_preview", { track_id: id });
    stopTimer = setTimeout(stopPreview, data.preview_sec * 1000);
  }));
  qsa(".rate-btns .btn").forEach((b) => (b.onclick = () => {
    const item = b.closest(".rate-item"), id = +item.dataset.id;
    ratings.set(id, +b.dataset.v);
    item.querySelectorAll(".rate-btns .btn").forEach((x) => x.classList.toggle("on", x === b));
    qs("#count").textContent = ratings.size;
    qs("#done").disabled = ratings.size < data.tracks.length;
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

// ---------------------------------------------------------------- home / done
function viewHome(s) {
  const n = s.sessions_done + 1;
  render(`
    <div class="card">
      <p class="muted">Participant ${esc(st.userId)}</p>
      <h2>Listening session ${Math.min(n, s.sessions_total)} of ${s.sessions_total}</h2>
      <ul class="steps">
        <li>Start it at a moment when you would normally listen to music: studying, commuting, winding down…</li>
        <li>Keep doing what you are doing. Use the player like any music app: pause, skip, change the volume.</li>
        <li>The session lasts about <b>${st.cfg.session_minutes_target} minutes</b>. We'll ask a quick question every few songs.</li>
        ${s.sessions_done > 0 ? "<li>If you can, do each session at a different moment or on a different day.</li>" : ""}
      </ul>
      ${PILOT ? `<label class="pilot-pick">Pilot: condition <select id="cond"><option value="">assigned</option><option>A</option><option>B</option><option>C</option></select></label>` : ""}
      <button class="btn primary" id="start">Start session</button>
      ${PILOT && s.sessions_done > 0 ? `<button class="link" id="enddemo">Pilot: preview the end-of-study screen</button>` : ""}
    </div>`);
  if (qs("#enddemo")) qs("#enddemo").onclick = viewDone;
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

async function viewDone() {
  logger.setContext({ session_id: null, condition: null, track_id: null, queue_position: null });
  render(`
    <div class="card center">
      <h2>Thank you!</h2>
      <p>You have completed all listening sessions. Your participant ID is <b>${esc(st.userId)}</b>.</p>
      <p class="muted">Debrief: the study compared three ways of choosing songs: by your taste only,
      by signals from how you listened (skips, volume, time of day), and by the mood you selected.
      Contact the research team with your participant ID if you have questions or want your data removed.</p>
    </div>
    <div class="card my-music" id="mymusic"><p class="muted">Loading your music…</p></div>`);

  let data;
  try { data = await api(`/api/users/${st.userId}/my-music`); }
  catch (e) { qs("#mymusic").remove(); return; }

  const preview = new Audio();
  let playing = null;
  const list = (tracks) => tracks.map((t) => `
    <li class="mm-item">
      <button class="btn small mm-play" data-id="${t.track_id}" data-src="${esc(t.audio_url)}" aria-label="Play ${esc(t.title)}">▶</button>
      <div class="meta"><div class="title">${esc(t.title)}</div>
        <div class="muted">${esc(t.artist)}${t.genre ? " · " + esc(t.genre) : ""}</div>
        <div class="license">${esc(t.license)}</div></div>
    </li>`).join("");

  qs("#mymusic").innerHTML = `
    <h2>Your music</h2>
    <p class="muted">A small thank-you: songs from the study you can look up later.
      All tracks are from the Free Music Archive (freemusicarchive.org) under Creative Commons licenses.</p>
    ${data.enjoyed.length ? `<h3>Songs you enjoyed</h3><ul class="mm-list">${list(data.enjoyed)}</ul>` : ""}
    ${data.new.length ? `<h3>You might also like</h3><ul class="mm-list">${list(data.new)}</ul>` : ""}`;

  const reset = () => qsa(".mm-play").forEach((b) => (b.textContent = "▶"));
  preview.onended = () => { reset(); playing = null; };
  qsa(".mm-play").forEach((b) => (b.onclick = () => {
    reset();
    if (playing === b.dataset.id) { preview.pause(); playing = null; return; }
    playing = b.dataset.id;
    preview.src = b.dataset.src;
    preview.play().catch(() => {});
    b.textContent = "■";
    logger.log("my_music_play", { track_id: +b.dataset.id });
  }));
}

// ---------------------------------------------------------------- pre-session
function viewPre() {
  const ps = st.cfg.pre_session;
  render(`
    <div class="card">
      <h2>Before you start</h2>
      <h3>${esc(ps.need_question)}</h3>
      <div class="choices" id="need">${needOptions("need")}</div>
      <h3>${esc(ps.activity_question)}</h3>
      <div class="choices chips" id="act">${ps.activities.map((a) => `<label class="choice"><input type="radio" name="act" value="${esc(a)}"><span>${esc(a)}</span></label>`).join("")}</div>
      <h3>How do you feel right now?</h3>
      <p class="muted">Tap the spot that matches you best.</p>
      <div id="va"></div>
      <button class="btn primary" id="go" disabled>Start listening</button>
    </div>`);
  const grid = vaGrid("Pre-session feeling");
  qs("#va").append(grid.el);
  const check = () => (qs("#go").disabled = !(qs("input[name=need]:checked") && grid.value()));
  qs(".card").addEventListener("change", check);
  grid.el.addEventListener("change", check);
  qs("#go").onclick = async () => {
    qs("#go").disabled = true;
    const body = {
      need_state: qs("input[name=need]:checked").value, activity: qs("input[name=act]:checked")?.value || null,
      ...grid.value(), client_ts_ms: Date.now(), local_hour: localHour(),
    };
    try {
      const first = await api(`/api/sessions/${st.session.session_id}/pre`, body);
      logger.log("pre_submit", body);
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
  render(`
    <div class="player card">
      <div class="session-bar">
        <span>Session ${s.session_index + 1} of ${s.sessions_total}</span>
        <span id="elapsed">0:00</span>
      </div>
      <div class="meter"><div id="sessfill"></div></div>
      <div id="banner"></div>

      <div class="now">
        <div class="art" id="art">♪</div>
        <div class="now-meta">
          <div class="title" id="title">Loading…</div>
          <div class="muted" id="artist"></div>
          <div class="license" id="license"></div>
        </div>
      </div>

      <div class="seek" id="seek"><div id="seekfill"></div></div>
      <div class="times"><span id="pos">0:00</span><span id="dur">0:00</span></div>

      <div class="controls">
        <button class="ctl" id="replay" title="Play again from the start" aria-label="Replay">↺</button>
        <button class="ctl big" id="pp" aria-label="Play/pause">❚❚</button>
        <button class="ctl" id="next" title="Next song" aria-label="Next">⏭</button>
      </div>
      <div class="volume">
        <button class="ctl small" id="mute" aria-label="Mute">🔊</button>
        <input type="range" id="vol" min="0" max="1" step="0.01" aria-label="Volume">
      </div>

      ${s.show_mood_chip ? `
        <div class="chips-row"><div class="muted">What do you need now? <small>(applies from the next song)</small></div>
          <div class="mood-chips">${Object.entries(st.cfg.need_states).map(([k, l]) => `<button class="chip ${k === st.chip ? "on" : ""}" data-mood="${k}">${esc(l)}</button>`).join("")}</div>
        </div>` : ""}

      <div id="probe"></div>

      <h3 class="upnext-h">Up next</h3>
      <ol class="upnext" id="upnext"></ol>

      <div class="end-row">
        <button class="btn" id="finish" disabled>Finish session</button>
        <button class="link" id="early">Stop early</button>
      </div>
    </div>`);

  const a = player.a;
  qs("#vol").value = a.volume;
  qs("#pp").onclick = () => player.togglePause();
  qs("#next").onclick = () => player.next();
  qs("#replay").onclick = () => player.replay();
  qs("#vol").oninput = (e) => { a.volume = +e.target.value; if (a.muted && a.volume > 0) a.muted = false; };
  qs("#mute").onclick = () => { a.muted = !a.muted; };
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

  a.onplay = a.onpause = a.onvolumechange = updateControls;
  player.onTick = updateProgress;
  player.onEnded = onTrackEnded;
  updateControls();
}

function updateControls() {
  const a = player.a, pp = qs("#pp"); if (!pp) return;
  pp.textContent = a.paused ? "▶" : "❚❚";
  qs("#mute").textContent = a.muted || a.volume === 0 ? "🔇" : "🔊";
  if (+qs("#vol").value !== a.volume) qs("#vol").value = a.volume;
}

function updateProgress() {
  if (!qs("#pos")) return;
  const a = player.a, d = player.duration();
  qs("#pos").textContent = fmt(a.currentTime);
  qs("#dur").textContent = fmt(d);
  qs("#seekfill").style.width = `${d ? (100 * a.currentTime) / d : 0}%`;
  const total = st.listenedDone + (player.m ? player.m.listened : 0);
  const target = st.cfg.session_minutes_target * 60;
  qs("#elapsed").textContent = `${fmt(total)} / ~${st.cfg.session_minutes_target}:00`;
  qs("#sessfill").style.width = `${Math.min(100, (100 * total) / target)}%`;
  qs("#finish").disabled = total < st.cfg.session_minutes_min * 60;
  if (total >= target && !qs("#banner").textContent) {
    qs("#banner").innerHTML = `<div class="note">Almost done. The session will finish after this song, or press “Finish session”.</div>`;
  }
}

function renderTrack(play) {
  const t = play.track;
  qs("#title").textContent = t.title;
  qs("#artist").textContent = t.artist + (t.genre ? " · " + t.genre : "");
  qs("#license").textContent = t.license ? `Free Music Archive · ${t.license}` : "";
  qs("#art").style.background = `hsl(${(t.track_id * 47) % 360} 45% 55%)`;
  qs("#upnext").innerHTML = play.up_next.map((u) => `<li><span class="title">${esc(u.title)}</span> <span class="muted">${esc(u.artist)}</span></li>`).join("");
  updateProgress();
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
    const next = await api(`/api/sessions/${st.session.session_id}/advance`, { finished: fin, local_hour: localHour() });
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
    <div class="probe">
      <div>${esc(p.question)}</div>
      <div class="likert">${[1, 2, 3, 4, 5].map((v) => `<button class="lk" data-v="${v}">${v}</button>`).join("")}</div>
      <div class="likert-ends"><span>${esc(p.low)}</span><span>${esc(p.high)}</span></div>
      <button class="link" id="probe-skip">Skip question</button>
    </div>`;
  logger.log("probe_shown", meta, player.snap());
  const close = async (rating) => {
    clearTimeout(st.probeTimer);
    box.innerHTML = "";
    const body = { ...meta, fit_rating: rating, skipped: rating === null, client_ts_ms: Date.now() };
    logger.log(rating === null ? "probe_skip" : "probe_answer", body, player.snap());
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
  const ps = st.cfg.post_session, sc = ps.scale;
  render(`
    <div class="card">
      <h2>About this session</h2>
      <h3>${esc(st.cfg.pre_session.need_question)}</h3>
      <div class="choices" id="need">${needOptions("need")}</div>
      <h3>How do you feel right now?</h3>
      <div id="va"></div>
      <h3>How much do you agree?</h3>
      <div class="items">
        ${ps.items.map((it) => `
          <fieldset class="item" data-id="${it.id}">
            <legend>${esc(it.text)}</legend>
            <div class="likert">${Array.from({ length: sc.max - sc.min + 1 }, (_, i) => sc.min + i).map((v) => `
              <label class="lk-radio"><input type="radio" name="${it.id}" value="${v}"><span>${v}</span></label>`).join("")}</div>
            <div class="likert-ends"><span>${esc(sc.low)}</span><span>${esc(sc.high)}</span></div>
          </fieldset>`).join("")}
      </div>
      <h3>${esc(ps.open_question)}</h3>
      <textarea id="open" rows="3" maxlength="4000"></textarea>
      <button class="btn primary" id="send" disabled>Submit</button>
    </div>`);
  const grid = vaGrid("Post-session feeling");
  qs("#va").append(grid.el);
  const answers = () => Object.fromEntries(ps.items.map((it) => [it.id, +(qs(`input[name="${it.id}"]:checked`)?.value || 0)]));
  const check = () => (qs("#send").disabled = !(qs("input[name=need]:checked") && grid.value() && Object.values(answers()).every((v) => v > 0)));
  qs(".card").addEventListener("change", check);
  grid.el.addEventListener("change", check);
  qs("#send").onclick = async () => {
    qs("#send").disabled = true;
    const body = { need_state: qs("input[name=need]:checked").value, ...grid.value(), answers: answers(),
                   open_text: qs("#open").value.trim() || null, client_ts_ms: Date.now() };
    try {
      const r = await api(`/api/sessions/${st.session.session_id}/post`, body);
      logger.log("post_submit", { n_items: Object.keys(body.answers).length });
      logger.setContext({ session_id: null, condition: null });
      if (r.sessions_done >= r.sessions_total && !PILOT) viewDone();
      else { toast("Session saved. Thank you!"); routeUser(); }
    } catch (e) { qs("#send").disabled = false; showError(e.message); }
  };
}

boot();
