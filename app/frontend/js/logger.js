// Event logging: JS -> POST /api/events -> events table.
// Events are buffered, flushed every few seconds, kept in localStorage until the server confirms,
// and sent with navigator.sendBeacon when the page is hidden or closed.
import { uid, tzOffsetMin } from "./api.js";

const KEY = "empathy_unsent_events";
const FLUSH_MS = 4000;

class EventLogger {
  constructor() {
    this.ctx = { user_id: null, session_id: null, condition: null, track_id: null, queue_position: null };
    this.buf = JSON.parse(localStorage.getItem(KEY) || "[]");
    this.sending = false;
    setInterval(() => this.flush(), FLUSH_MS);
    addEventListener("pagehide", () => this.beacon());
    document.addEventListener("visibilitychange", () => { if (document.hidden) this.beacon(); });
  }

  setContext(patch) { Object.assign(this.ctx, patch); }

  /** media: {position_sec, duration_sec, volume, muted} snapshot from the player, optional */
  log(event_type, payload = null, media = {}) {
    if (!this.ctx.user_id) return;
    this.buf.push({
      client_event_id: uid(),
      ...this.ctx,
      event_type,
      client_ts_ms: Date.now(),
      tz_offset_min: tzOffsetMin(),
      position_sec: media.position_sec ?? null,
      duration_sec: media.duration_sec ?? null,
      volume: media.volume ?? null,
      muted: media.muted ?? null,
      payload,
    });
    this.persist();
    if (this.buf.length >= 25) this.flush();
  }

  persist() { localStorage.setItem(KEY, JSON.stringify(this.buf.slice(-2000))); }

  async flush() {
    if (this.sending || !this.buf.length) return;
    this.sending = true;
    const batch = this.buf.slice(0, 200);
    try {
      const r = await fetch("/api/events", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events: batch }),
      });
      if (r.ok) { this.buf.splice(0, batch.length); this.persist(); }
    } catch (_) { /* keep for the next try; client_event_id de-duplicates */ }
    this.sending = false;
  }

  beacon() {
    if (!this.buf.length || !navigator.sendBeacon) return;
    const batch = this.buf.slice(0, 200);
    // text/plain avoids a CORS preflight; the server accepts it. Events stay buffered until a normal
    // flush confirms them, and duplicates are dropped server-side by client_event_id.
    navigator.sendBeacon("/api/events", new Blob([JSON.stringify({ events: batch })], { type: "text/plain" }));
  }
}

export const logger = new EventLogger();
