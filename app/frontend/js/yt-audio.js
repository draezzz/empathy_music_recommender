// YouTube IFrame player wrapped in the subset of the HTMLMediaElement interface that player.js and app.js use,
// so the same play metrics (listened time, seeks, pauses, replays, volume) work for YouTube-streamed tracks.
//
//   const yt = new YTAudio();
//   await yt.attach(containerEl);   // creates the visible embed (YouTube requires >= 200x200 px, keep it on screen)
//   yt.src = "dQw4w9WgXcQ";          // set a video id (loaded by the next play(), like <audio> with preload)
//   await yt.play();                 // rejects if the browser blocks autoplay
// Serve the page from a hostname (localhost, a domain): YouTube refuses embeds on raw-IP origins (error 150).
//
// Events dispatched: play, pause, ended, waiting, error, timeupdate (250 ms poll), seeking, seeked, volumechange.
// on<event> handler properties (yt.onended = ...) are supported too.

const API_SRC = "https://www.youtube.com/iframe_api";
const HOST = "https://www.youtube-nocookie.com";   // privacy-enhanced mode
const POLL_MS = 250;
const AUTOPLAY_WAIT_MS = 4000;
const S = { UNSTARTED: -1, ENDED: 0, PLAYING: 1, PAUSED: 2, BUFFERING: 3, CUED: 5 };

let apiPromise = null;
/** Load the IFrame API once, on first use (dev pools with local audio never load it). */
export function loadYouTubeApi() {
  if (apiPromise) return apiPromise;
  apiPromise = new Promise((resolve, reject) => {
    if (window.YT && window.YT.Player) return resolve(window.YT);
    const prev = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => { prev && prev(); resolve(window.YT); };
    const s = document.createElement("script");
    s.src = API_SRC; s.async = true;
    s.onerror = () => { apiPromise = null; reject(new Error("Could not load the YouTube player")); };
    document.head.append(s);
  });
  return apiPromise;
}

export class YTAudio extends EventTarget {
  constructor() {
    super();
    this.yt = null;           // YT.Player
    this.ready = null;        // Promise resolved when the current embed is ready
    this.id = "";             // current video id ("" = no source)
    this.start = 0;           // start offset for the next cue (previews)
    this._t = 0;              // cached currentTime
    this._seekUntil = 0;      // ignore stale polled times right after a seek
    this._vol = 1;
    this._muted = false;
    this._want = false;       // play requested (HTMLMediaElement.paused === !_want)
    this.ended = false;
    this.error = null;
    this.preload = "auto";    // accepted for interface parity
    this._poll = null;
    this._playWaiters = [];
    this._pending = false;    // src set but not yet loaded into the embed
    this._loading = false;    // loaded, new video not playing yet: ignore the previous video's time/duration
  }

  // ------------------------------------------------------------ embed lifecycle
  /** Create the embed inside `container` (replaces any earlier embed). Resolves when the player is ready. */
  attach(container) {
    this.destroy();
    const host = document.createElement("div");
    container.append(host);
    this.ready = loadYouTubeApi().then((YT) => new Promise((resolve) => {
      this.yt = new YT.Player(host, {
        host: HOST, width: "100%", height: "100%",
        playerVars: { controls: 0, disablekb: 1, playsinline: 1, rel: 0, modestbranding: 1, fs: 0, iv_load_policy: 3 },
        events: {
          onReady: () => { this._applyVolume(); resolve(); },
          onStateChange: (e) => this._state(e.data),
          onError: (e) => this._error(e.data),
        },
      });
    }));
    clearInterval(this._poll);
    this._poll = setInterval(() => this._tick(), POLL_MS);
    return this.ready;
  }

  destroy() {
    clearInterval(this._poll); this._poll = null;
    this._settlePlay(false);
    if (this.yt) { try { this.yt.destroy(); } catch (_) { /* already gone */ } }
    this.yt = null; this.ready = null; this._want = false;
    if (this.id) this._pending = true;             // a later attach() + play() reloads it
  }

  get attached() { return !!this.yt; }

  // ------------------------------------------------------------ HTMLMediaElement-like surface
  get src() { return this.id; }
  set src(id) {
    this.id = id || ""; this._t = this.start; this.ended = false; this.error = null; this._want = false;
    this._pending = !!this.id; this._loading = false;
    this._settlePlay(false);
    if (this.yt && this.yt.pauseVideo) this.yt.pauseVideo();   // stop the previous video until play()
  }
  get currentSrc() { return this.id ? `https://youtu.be/${this.id}` : ""; }
  getAttribute(name) { return name === "src" ? this.id || null : null; }
  removeAttribute(name) {
    if (name !== "src") return;
    this.id = ""; this._want = false; this._pending = false; this._loading = false; this._settlePlay(false);
    if (this.yt && this.yt.stopVideo) this.yt.stopVideo();
  }
  load() { /* the video is loaded by play() */ }

  get paused() { return !this._want; }
  get currentTime() { return this._t; }
  set currentTime(v) {
    v = Math.max(0, +v || 0);
    this._t = v; this._seekUntil = performance.now() + 1500; this.ended = false;
    this.dispatch("seeking");
    if (this._pending || this._loading) this.start = v;              // not loaded yet: start there instead
    else if (this.yt && this.yt.seekTo) this.yt.seekTo(v, true);
    this.dispatch("seeked");
  }
  get duration() {
    if (this._pending || this._loading || !this.yt || !this.yt.getDuration) return NaN;
    const d = this.yt.getDuration();
    return d > 0 ? d : NaN;
  }

  get volume() { return this._vol; }
  set volume(v) {
    v = Math.min(1, Math.max(0, +v));
    if (v === this._vol) return;
    this._vol = v; this._applyVolume(); this.dispatch("volumechange");
  }
  get muted() { return this._muted; }
  set muted(m) {
    m = !!m;
    if (m === this._muted) return;
    this._muted = m; this._applyVolume(); this.dispatch("volumechange");
  }

  /** Start playback. Resolves once YouTube reports PLAYING; rejects if it never starts (autoplay blocked). */
  async play() {
    if (!this.id) return;
    const wasPaused = !this._want;
    this._want = true; this.ended = false;
    if (wasPaused) this.dispatch("play");
    await this.ready;
    if (!this._want) return;                       // paused again while the embed loaded
    const started = new Promise((resolve, reject) => this._playWaiters.push({ resolve, reject }));
    const timer = setTimeout(() => {
      const st = this.yt && this.yt.getPlayerState ? this.yt.getPlayerState() : S.UNSTARTED;
      if (st === S.UNSTARTED || st === S.CUED) {
        this._want = false; this.dispatch("pause");
        this._settlePlay(false, new Error("Playback did not start (autoplay blocked?)"));
      } else this._settlePlay(true);               // buffering or an ad: playback is under way
    }, AUTOPLAY_WAIT_MS);
    if (this._pending) {                           // first play of this src: one atomic load-and-play
      this._pending = false; this._loading = true;
      this.yt.loadVideoById({ videoId: this.id, startSeconds: this.start || 0 });
    } else {
      this.yt.playVideo();
      if (this.yt.getPlayerState() === S.PLAYING) this._settlePlay(true);
    }
    try { await started; } finally { clearTimeout(timer); }
  }

  pause() {
    if (this.yt && this.yt.pauseVideo) this.yt.pauseVideo();
    if (this._want) { this._want = false; this._settlePlay(false); this.dispatch("pause"); }
  }

  // ------------------------------------------------------------ internals
  dispatch(type) {
    const ev = new Event(type);
    this.dispatchEvent(ev);
    const h = this["on" + type];
    if (typeof h === "function") h.call(this, ev);
  }

  _applyVolume() {
    if (!this.yt || !this.yt.setVolume) return;
    this.yt.setVolume(Math.round(this._vol * 100));
    this._muted ? this.yt.mute() : this.yt.unMute();
  }

  _settlePlay(ok, err) {
    const ws = this._playWaiters; this._playWaiters = [];
    ws.forEach((w) => (ok ? w.resolve() : err ? w.reject(err) : w.resolve()));
  }

  _tick() {
    if (!this.yt || !this.yt.getCurrentTime || !this.id || this._pending || this._loading) return;
    const t = this.yt.getCurrentTime() || 0;
    if (performance.now() < this._seekUntil && Math.abs(t - this._t) > 1.5) return;   // seek not applied yet
    if (t !== this._t) { this._t = t; this.dispatch("timeupdate"); }
  }

  _state(s) {
    if (this._pending) return;                     // stale event from the previous video
    if (s === S.PLAYING) {
      this._loading = false; this._seekUntil = 0;
      this._settlePlay(true);
      if (!this._want) { this._want = true; this.dispatch("play"); }   // started from inside the embed
    } else if (this._loading) {
      return;                                       // UNSTARTED / BUFFERING / CUED while the new video loads
    } else if (s === S.PAUSED) {
      if (this._want) { this._want = false; this.dispatch("pause"); } // paused from inside the embed
    } else if (s === S.BUFFERING) {
      if (this._want) this.dispatch("waiting");
    } else if (s === S.ENDED) {
      if (this.ended) return;
      this._tick();
      this.ended = true; this._want = false; this._settlePlay(true);
      this.dispatch("pause");
      this.dispatch("ended");
    }
  }

  _error(code) {
    // 2 bad id, 5 HTML5 player error, 100 removed/private, 101/150 owner disallows embedding
    this.error = { code };
    this._want = false;
    this._settlePlay(false);                       // reported through the error event, not as autoplay_blocked
    this.dispatch("error");
  }
}
