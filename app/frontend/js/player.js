// HTML5 <audio> player that measures what the recommender needs for each play:
// time actually listened, seeks, pauses, replays, in-browser volume, and time the tab was hidden.
// Player that measures what the recommender needs for each play: time actually listened, seeks, pauses,
// replays, in-browser volume, and time the tab was hidden.
// Two media backends with the same interface: an HTML5 <audio> element (self-hosted FMA / dev pool files)
// and YTAudio (tracks with a youtube_id). Each track picks its backend; only the active one's events count.
import { logger } from "./logger.js";

export class Player {
  constructor(audio) {
    this.a = audio;
  constructor(audio, yt = null) {
    this.html = audio;
    this.yt = yt;
    this.a = audio;             // active backend
    this.play = null;           // current play from the API: {play_id, queue_position, track}
    this.m = null;              // metrics for the current play
    this.onEnded = null;        // callback(reason) when the track finishes or fails
    this.onTick = null;
    this.onControls = null;     // callback() on play / pause / volume changes (UI refresh)
    this.volTimer = null;
    this.hiddenSince = null;

    const a = this.a;
    this.wire(audio);
    if (yt) this.wire(yt);
    document.addEventListener("visibilitychange", () => {
      if (!this.m) return;
      if (document.hidden) { this.hiddenSince = performance.now(); logger.log("visibility_hidden", null, this.snap()); }
      else {
        if (this.hiddenSince !== null && !this.a.paused) this.m.hidden_sec += (performance.now() - this.hiddenSince) / 1000;
        this.hiddenSince = null;
        logger.log("visibility_visible", null, this.snap());
      }
    });
  }

  /** Attach the metric listeners to one backend; events from an inactive backend are ignored. */
  wire(a) {
    const on = (type, fn) => a.addEventListener(type, () => { if (a === this.a) fn(); });
    a.preload = "auto";
    a.addEventListener("timeupdate", () => this.tick());
    a.addEventListener("play", () => { this.m && this.m.started && logger.log("play", null, this.snap()); });
    a.addEventListener("pause", () => {
    on("timeupdate", () => this.tick());
    on("play", () => { this.m && this.m.started && logger.log("play", null, this.snap()); this.onControls && this.onControls(); });
    on("pause", () => {
      this.onControls && this.onControls();
      if (!this.m || !this.m.started || a.ended || this.m.closing) return;
      this.m.n_pauses++;
      logger.log("pause", null, this.snap());
    });
    a.addEventListener("seeking", () => {
    on("seeking", () => {
      if (!this.m || this.m.replaying) return;
      this.m.n_seeks++;
      logger.log("seek", { from_sec: round(this.m.last), to_sec: round(a.currentTime) }, this.snap());
    });
    a.addEventListener("seeked", () => { if (this.m) { this.m.last = a.currentTime; this.m.replaying = false; } });
    a.addEventListener("volumechange", () => this.volumeChanged());
    a.addEventListener("ended", () => { logger.log("track_end", null, this.snap()); this.finish("ended"); });
    a.addEventListener("error", () => {
    on("seeked", () => { if (this.m) { this.m.last = a.currentTime; this.m.replaying = false; } });
    on("volumechange", () => { this.volumeChanged(); this.onControls && this.onControls(); });
    on("ended", () => { logger.log("track_end", null, this.snap()); this.finish("ended"); });
    on("error", () => {
      if (!this.m || !a.getAttribute("src")) return;
      logger.log("audio_error", { code: a.error && a.error.code, src: a.currentSrc }, this.snap());
      this.finish("error");
    });
    a.addEventListener("waiting", () => this.m && this.m.started && logger.log("stall", null, this.snap()));
    document.addEventListener("visibilitychange", () => {
      if (!this.m) return;
      if (document.hidden) { this.hiddenSince = performance.now(); logger.log("visibility_hidden", null, this.snap()); }
      else {
        if (this.hiddenSince !== null && !a.paused) this.m.hidden_sec += (performance.now() - this.hiddenSince) / 1000;
        this.hiddenSince = null;
        logger.log("visibility_visible", null, this.snap());
      }
    });
    on("waiting", () => this.m && this.m.started && logger.log("stall", null, this.snap()));
  }

  /** Pick the backend for a track, carrying volume/mute over and silencing the other backend. */
  use(track) {
    const next = track.youtube_id && this.yt ? this.yt : this.html;
    if (next === this.a) return;
    const prev = this.a;
    this.a = next;                                // switch first so prev's events are ignored
    prev.pause();
    next.volume = prev.volume; next.muted = prev.muted;
  }

  snap() {
    const a = this.a;
    return { position_sec: round(a.currentTime), duration_sec: round(this.duration()), volume: round(a.volume, 3), muted: a.muted };
  }

  duration() {
    return Number.isFinite(this.a.duration) && this.a.duration > 0 ? this.a.duration : (this.play?.track.duration || 0);
  }

  /** Load and start a play returned by /pre or /advance. */
  async load(play) {
    this.play = play;
    this.use(play.track);
    logger.setContext({ track_id: play.track.track_id, queue_position: play.queue_position });
    this.m = {
      started: false, closing: false, replaying: false, last: 0, listened: 0, max_pos: 0,
      n_seeks: 0, n_pauses: 0, n_replays: 0, n_volume_changes: 0, hidden_sec: 0,
      vol_start: this.effVol(), vol_min: this.effVol(), started_at_ms: Date.now(),
    };
    this.hiddenSince = document.hidden ? performance.now() : null;
    this.a.src = play.track.audio_url;
    this.a.src = play.track.youtube_id && this.yt ? play.track.youtube_id : play.track.audio_url;
    logger.log("track_start", { title: play.track.title, up_next: play.up_next.map((t) => t.track_id) }, this.snap());
    try { await this.a.play(); this.m.started = true; }
    catch (e) { logger.log("autoplay_blocked", { msg: String(e) }, this.snap()); this.m.started = true; }
  }

  effVol() { return this.a.muted ? 0 : this.a.volume; }

  tick() {
    const m = this.m; if (!m) return;
    const t = this.a.currentTime, d = t - m.last;
    if (!this.a.paused && d > 0 && d < 1.5) m.listened += d;     // ignore jumps caused by seeking
    m.last = t;
    m.max_pos = Math.max(m.max_pos, t);
    this.onTick && this.onTick();
  }

  volumeChanged() {
    if (!this.m) return;
    const v = this.effVol();
    this.m.vol_min = Math.min(this.m.vol_min, v);
    clearTimeout(this.volTimer);
    const from = this.m.vol_pending_from ?? this.m.vol_last ?? this.m.vol_start;
    this.m.vol_pending_from = from;
    this.volTimer = setTimeout(() => {            // one event per slider gesture
      this.m.n_volume_changes++;
      logger.log("volumechange", { from: round(from, 3), to: round(this.effVol(), 3), muted: this.a.muted }, this.snap());
      this.m.vol_last = this.effVol();
      this.m.vol_pending_from = undefined;
    }, 400);
  }

  togglePause() { this.a.paused ? this.a.play() : this.a.pause(); }
  togglePause() { this.a.paused ? this.a.play().catch(() => {}) : this.a.pause(); }

  setVolume(v) { this.a.volume = v; if (this.a.muted && v > 0) this.a.muted = false; }
  toggleMute() { this.a.muted = !this.a.muted; }

  replay() {
    if (!this.m) return;
    this.m.n_replays++; this.m.replaying = true;
    logger.log("replay", null, this.snap());
    this.a.currentTime = 0; this.m.last = 0;
    this.a.play();
    this.a.play().catch(() => {});
  }

  seekTo(frac) { const d = this.duration(); if (d) this.a.currentTime = Math.max(0, Math.min(d - 0.5, frac * d)); }

  /** Next pressed by the user: a skip if < 50 % played (decided server-side). */
  next() {
    if (!this.m || this.m.closing) return;
    logger.log("next", { played_pct: round(100 * this.m.listened / (this.duration() || 1)) }, this.snap());
    this.finish("next");
  }

  finish(reason) {
    if (!this.m || this.m.closing) return;
    this.m.closing = true;
    this.a.pause();                               // immediate feedback while the next track is fetched
    if (this.onEnded) this.onEnded(reason);
  }

  /** Summary for /advance or /end; stops playback for session_end. */
  summary(reason) {
    const m = this.m;
    if (this.hiddenSince !== null && !this.a.paused) m.hidden_sec += (performance.now() - this.hiddenSince) / 1000;
    this.hiddenSince = document.hidden ? performance.now() : null;
    return {
      play_id: this.play.play_id, end_reason: reason,
      started_at_ms: m.started_at_ms, ended_at_ms: Date.now(),
      duration_sec: round(this.duration()), listened_sec: round(m.listened), max_position_sec: round(m.max_pos),
      n_seeks: m.n_seeks, n_pauses: m.n_pauses, n_replays: m.n_replays,
      vol_start: round(m.vol_start, 3), vol_end: round(this.effVol(), 3), vol_min: round(m.vol_min, 3),
      n_volume_changes: m.n_volume_changes, hidden_sec: round(m.hidden_sec),
    };
  }

  stop() { this.a.pause(); this.a.removeAttribute("src"); this.a.load(); this.m = null; this.play = null; }
}

function round(x, n = 2) { return x == null || !Number.isFinite(x) ? null : Math.round(x * 10 ** n) / 10 ** n; }