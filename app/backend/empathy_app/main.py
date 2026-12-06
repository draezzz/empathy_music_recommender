"""EMPATHY Study 2 prototype API.

Run (dev):  uvicorn empathy_app.main:app --reload    (from app/backend)
Docs:       http://127.0.0.1:8000/docs
"""
import csv
import io
import json
import logging
import random
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from . import config
from .baseline import update_baseline
from .db import SessionLocal, get_db, init_db
from .models import Decision, Event, ListeningSession, Play, Rating, SelfReport, Track, User
from .pool import get_pool, load_pool_csv
from .recommender import build_queue, end_of_study_music, study1_model
from .schemas import (AdaptationIn, AdvanceIn, ConsentIn, EndIn, EventsIn, MoodIn, PlaySummary, PostIn, PreIn,
                      ProbeIn, QueueRefreshIn, RatingIn, RatingsIn, ResumeIn, SessionIn, SuspendIn)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("empathy")
S = config.STUDY


@asynccontextmanager
async def lifespan(_app):
    init_db()
    with SessionLocal() as db:
        if db.scalar(select(func.count()).select_from(Track)) == 0 and config.POOL_CSV.exists():
            n = load_pool_csv(db, config.POOL_CSV)
            log.info("Loaded %d tracks from %s", n, config.POOL_CSV)
        log.info("Track pool: %d tracks", len(get_pool(db, refresh=True).ids))
    study1_model()
    yield


app = FastAPI(title="EMPATHY Study 2 prototype", lifespan=lifespan)


# ---------------------------------------------------------------- helpers
def now():
    return datetime.now(timezone.utc)


def track_out(t: Track) -> dict:
    return {"track_id": t.track_id, "title": t.title or f"Track {t.track_id}", "artist": t.artist or "Unknown artist",
            "genre": t.genre_top, "license": t.license, "duration": t.duration, "origin": t.origin or "",
            "youtube_id": t.youtube_id or None,
            "audio_url": f"{config.AUDIO_BASE_URL}/{t.audio_path}" if t.audio_path else None}


def get_user(db: Session, user_id: str) -> User:
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(404, "Unknown participant ID")
    return u


def get_session(db: Session, sid: str, status: str | tuple | None = None, touch: bool = True) -> ListeningSession:
    s = db.get(ListeningSession, sid)
    if s is None:
        raise HTTPException(404, "Unknown session")
    if status and s.status not in ((status,) if isinstance(status, str) else status):
        raise HTTPException(409, f"Session is in state '{s.status}'")
    if touch:
        s.last_active_at = now()                        # saved by the endpoint's commit; drives the resume window
    return s


def aware(dt: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; all stored times are UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt


def idle_minutes(s: ListeningSession) -> float:
    return (now() - aware(s.last_active_at or s.started_at)).total_seconds() / 60


def session_info(db: Session, s: ListeningSession) -> dict:
    """Everything the browser needs to put a returning participant back into an open session."""
    u = db.get(User, s.user_id)
    listened = db.scalar(select(func.coalesce(func.sum(Play.listened_sec), 0.0))
                         .where(Play.session_id == s.id, Play.end_reason.is_not(None)))
    idle = idle_minutes(s)
    return {"session_id": s.id, "condition": s.condition, "session_index": s.session_index,
            "sessions_total": len(u.condition_order), "status": s.status,
            "show_mood_chip": s.condition in S["mood_chip_conditions"], "show_adaptation_toggle": s.condition == "B",
            "pre_need_state": s.pre_need_state, "current_mood": s.current_mood, "listened_sec": float(listened or 0),
            "idle_minutes": round(idle, 1),
            "resumable": s.status in ("pre", "playing") and idle <= float(S["resume_window_minutes"])}


def new_user_id(db: Session) -> str:
    alphabet = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"   # no 0/O, 1/I/L
    while True:
        uid = "P-" + "".join(secrets.choice(alphabet) for _ in range(6))
        if db.get(User, uid) is None:
            return uid


def finalize_play(db: Session, sess: ListeningSession, fin: PlaySummary) -> Play:
    p = db.get(Play, fin.play_id)
    if p is None or p.session_id != sess.id:
        raise HTTPException(400, "play_id does not belong to this session")
    if p.end_reason is not None:            # retry of an already-recorded boundary
        return p
    dur = fin.duration_sec or p.duration_sec or db.get(Track, p.track_id).duration
    pct = max(0.0, min(100.0, 100.0 * fin.listened_sec / dur)) if dur else 0.0
    pressed_next = fin.end_reason == "next"
    p.end_reason = fin.end_reason
    p.started_at_ms, p.ended_at_ms = fin.started_at_ms, fin.ended_at_ms
    p.duration_sec, p.listened_sec, p.max_position_sec, p.played_pct = dur, fin.listened_sec, fin.max_position_sec, pct
    # Skip = Next pressed before the track ended; thresholds identical to Study 1
    p.skip_50 = int(pressed_next and pct < config.SEED["skip_threshold_played_pct"])
    p.skip_30 = int(pressed_next and pct < config.SEED["early_skip_threshold_played_pct"])
    p.n_seeks, p.n_pauses, p.n_replays = fin.n_seeks, fin.n_pauses, fin.n_replays
    p.vol_start, p.vol_end, p.vol_min, p.n_volume_changes = fin.vol_start, fin.vol_end, fin.vol_min, fin.n_volume_changes
    p.hidden_sec = fin.hidden_sec
    sess.n_plays = max(sess.n_plays, p.queue_position)
    db.flush()                                  # the recommender queries finished plays next
    return p


def serve_next(db: Session, sess: ListeningSession, local_hour: float, keep: list[int] | None = None) -> dict:
    dec = build_queue(db, sess, local_hour, keep)
    queue = json.loads(dec.queue)
    nxt = db.get(Track, queue[0]["track_id"])
    play = Play(session_id=sess.id, queue_position=dec.for_queue_position, track_id=nxt.track_id,
                decision_id=dec.id, duration_sec=nxt.duration)
    db.add(play)
    db.commit()
    n = int(S["fit_probe_every_n_tracks"])
    finished = dec.for_queue_position - 1
    return {
        "play_id": play.id,
        "queue_position": play.queue_position,
        "track": track_out(nxt),
        "up_next": [track_out(db.get(Track, q["track_id"])) for q in queue[1:]],
        "probe_due": finished > 0 and finished % n == 0,
    }


def completed_sessions(db: Session, user_id: str) -> int:
    """Sessions that really finished. Abandoned ones (left mid-session, then a new one started) do not count;
    end_reason NULL is treated as not abandoned (SQL `!=` would silently drop NULLs)."""
    return db.scalar(select(func.count()).select_from(ListeningSession).where(
        ListeningSession.user_id == user_id, ListeningSession.status == "done",
        or_(ListeningSession.end_reason.is_(None), ListeningSession.end_reason != "abandoned"))) or 0


def current_play(db: Session, sess: ListeningSession) -> Play | None:
    return db.scalars(select(Play).where(Play.session_id == sess.id).order_by(Play.queue_position.desc())).first()


# ---------------------------------------------------------------- public config
@app.get("/health")
def health(db: Session = Depends(get_db)):
    m = study1_model()
    return {"status": "ok", "tracks": db.scalar(select(func.count()).select_from(Track)),
            "study1_model_loaded": m.model is not None, "study1_model_error": m.error}


@app.get("/api/config")
def public_config():
    keys = ["consent_version", "consent_text", "session_minutes_target", "session_minutes_min",
            "fit_probe_every_n_tracks", "onboarding_n_tracks", "onboarding_min_ratings", "onboarding_preview_sec",
            "queue_keep_seconds", "resume_window_minutes", "mood_chip_conditions",
            "pre_session", "fit_probe", "post_session"]
    out = {k: S[k] for k in keys}
    out["need_states"] = {k: v["label"] for k, v in S["need_states"].items()}
    return out


# ---------------------------------------------------------------- participants
@app.post("/api/users")
def create_user(body: ConsentIn, db: Session = Depends(get_db)):
    if not body.consent:
        raise HTTPException(400, "Consent is required to take part")
    if body.consent_version != S["consent_version"]:
        raise HTTPException(409, "Consent text has changed; please reload the page")
    n_existing = db.scalar(select(func.count()).select_from(User).where(User.is_pilot.is_(body.pilot)))
    rows = S["latin_square"]
    row = n_existing % len(rows)                       # round-robin keeps the Latin-square rows balanced
    u = User(id=new_user_id(db), consent_version=body.consent_version, latin_row=row,
             condition_order="".join(rows[row]), baseline_skip=config.GLOBAL_BASELINE_SKIP, is_pilot=body.pilot)
    db.add(u)
    db.commit()
    return {"user_id": u.id}


@app.get("/api/users/{user_id}")
def user_status(user_id: str, db: Session = Depends(get_db)):
    u = get_user(db, user_id)
    sessions = db.scalars(select(ListeningSession).where(ListeningSession.user_id == u.id)
                          .order_by(ListeningSession.started_at)).all()
    open_ = [s for s in sessions if s.status != "done"]
    return {"user_id": u.id, "onboarding_done": u.onboarding_done, "is_pilot": u.is_pilot,
            "sessions_done": completed_sessions(db, u.id), "sessions_total": len(u.condition_order),
            "open_session": ({"session_id": open_[-1].id, "status": open_[-1].status} if open_ else None)}


@app.get("/api/users/{user_id}/my-music")
def my_music(user_id: str, db: Session = Depends(get_db)):
    """End-of-study takeaway. Locked until every session is done (pilots: after at least one)."""
    u = get_user(db, user_id)
    done = completed_sessions(db, u.id)
    if done < (1 if u.is_pilot else len(u.condition_order)):
        raise HTTPException(403, "Available after your last session")
    r = end_of_study_music(db, u)
    return {k: [track_out(db.get(Track, t)) for t in ids] for k, ids in r.items()}


@app.get("/api/users/{user_id}/onboarding")
def onboarding_tracks(user_id: str, db: Session = Depends(get_db)):
    """~20 tracks stratified over the four energy x valence quadrants (deterministic per participant)."""
    u = get_user(db, user_id)
    rng = random.Random(u.id)
    n = int(S["onboarding_n_tracks"])
    by_quad: dict[int, list[Track]] = {}
    for t in db.scalars(select(Track)).all():
        by_quad.setdefault(t.quad, []).append(t)
    picks = []
    for q in sorted(by_quad):
        ts = sorted(by_quad[q], key=lambda t: t.track_id)
        picks += rng.sample(ts, min(len(ts), max(1, n // max(1, len(by_quad)))))
    rng.shuffle(picks)
    saved = {r.track_id: r.rating for r in db.scalars(select(Rating).where(Rating.user_id == u.id)).all()}
    return {"tracks": [track_out(t) for t in picks[:n]], "preview_sec": S["onboarding_preview_sec"],
            "ratings": {str(k): v for k, v in saved.items()}}           # restored after sign out / reload


def upsert_rating(db: Session, user_id: str, r) -> None:
    """One rating per participant and track; changing your mind updates it."""
    if db.get(Track, r.track_id) is None:
        raise HTTPException(400, f"Unknown track {r.track_id}")
    row = db.scalars(select(Rating).where(Rating.user_id == user_id, Rating.track_id == r.track_id)).first()
    if row is None:
        db.add(Rating(user_id=user_id, track_id=r.track_id, rating=r.rating, preview_listened_sec=r.preview_listened_sec))
    else:
        row.rating = r.rating
        row.preview_listened_sec = max(row.preview_listened_sec or 0, r.preview_listened_sec or 0)


@app.post("/api/users/{user_id}/rate")
def save_one_rating(user_id: str, body: RatingIn, db: Session = Depends(get_db)):
    """Saved the moment a song is marked Like/Nope, so signing out mid-onboarding loses nothing."""
    u = get_user(db, user_id)
    upsert_rating(db, u.id, body)
    db.commit()
    n = db.scalar(select(func.count()).select_from(Rating).where(Rating.user_id == u.id))
    return {"ok": True, "n_rated": n}


@app.post("/api/users/{user_id}/ratings")
def save_ratings(user_id: str, body: RatingsIn, db: Session = Depends(get_db)):
    """Continue button: store the final ratings (and preview times) and finish onboarding."""
    u = get_user(db, user_id)
    for r in body.ratings:
        upsert_rating(db, u.id, r)
    db.flush()
    need = int(S["onboarding_min_ratings"])
    n = db.scalar(select(func.count()).select_from(Rating).where(Rating.user_id == u.id))
    if n < need:
        db.rollback()
        raise HTTPException(400, f"Please rate at least {need} songs")
    u.onboarding_done = True
    db.commit()
    return {"ok": True, "n": n}


# ---------------------------------------------------------------- sessions
@app.post("/api/sessions")
def start_session(body: SessionIn, db: Session = Depends(get_db)):
    u = get_user(db, body.user_id)
    if not u.onboarding_done:
        raise HTTPException(409, "Finish onboarding first")
    sessions = db.scalars(select(ListeningSession).where(ListeningSession.user_id == u.id)).all()
    if any(s.status == "post" for s in sessions):
        raise HTTPException(409, "Please finish the questionnaire of your last session first")
    for s in sessions:                                  # an abandoned session is closed, not resumed
        if s.status in ("pre", "playing"):
            s.status, s.end_reason = "done", s.end_reason or "abandoned"
            s.ended_at = s.ended_at or now()
    idx = sum(1 for s in sessions if s.end_reason != "abandoned")
    if body.condition_override and u.is_pilot:
        cond = body.condition_override
    elif idx < len(u.condition_order):
        cond = u.condition_order[idx]
    else:
        raise HTTPException(409, "All study sessions are complete. Thank you!")
    s = ListeningSession(id=str(uuid.uuid4()), user_id=u.id, condition=cond, session_index=idx,
                         tz_offset_min=body.tz_offset_min, start_hour_local=int(body.local_hour))
    db.add(s)
    db.commit()
    return {"session_id": s.id, "condition": cond, "session_index": idx, "sessions_total": len(u.condition_order),
            "show_mood_chip": cond in S["mood_chip_conditions"], "show_adaptation_toggle": cond == "B"}


@app.post("/api/sessions/{sid}/pre")
def pre_session(sid: str, body: PreIn, db: Session = Depends(get_db)):
    s = get_session(db, sid, "pre")
    db.add(SelfReport(user_id=s.user_id, session_id=s.id, kind="pre", need_state=body.need_state,
                      activity=body.activity, valence=body.valence, arousal=body.arousal,
                      client_ts_ms=body.client_ts_ms))
    s.pre_need_state, s.activity = body.need_state, body.activity
    s.current_mood = body.need_state if s.condition == "C" else None
    s.status, s.playing_started_at = "playing", now()
    return serve_next(db, s, body.local_hour)


@app.post("/api/sessions/{sid}/advance")
def advance(sid: str, body: AdvanceIn, db: Session = Depends(get_db)):
    """Track boundary: record the finished play, re-rank the queue, return the next track."""
    s = get_session(db, sid, "playing")
    p = finalize_play(db, s, body.finished)
    latest = current_play(db, s)
    if latest.id != p.id:                               # retried request: next track already served
        return {"play_id": latest.id, "queue_position": latest.queue_position,
                "track": track_out(db.get(Track, latest.track_id)),
                "up_next": [track_out(db.get(Track, t)) for t in json.loads(s.current_queue)[1:]],
                "probe_due": False}
    keep = json.loads(s.current_queue)[1:] if body.keep_queue else None   # [0] is the track that just ended
    return serve_next(db, s, body.local_hour, keep)


@app.post("/api/sessions/{sid}/queue")
def refresh_queue(sid: str, body: QueueRefreshIn, db: Session = Depends(get_db)):
    """Mid-song re-rank of Up Next, used when the participant opens the list again after a while.

    The song playing now is not touched. The new list becomes the session queue, so if the participant then skips
    with the list open, the song they saw next is the one that plays. No Decision row is stored (decisions stay one
    per track boundary); the browser logs a queue_refresh event with the before/after lists and the reason.
    """
    s = get_session(db, sid, "playing")
    cur = current_play(db, s)
    old = json.loads(s.current_queue)
    if cur is None or cur.end_reason is not None:          # between songs: nothing to refresh
        return {"up_next": [track_out(db.get(Track, t)) for t in old[1:]], "changed": False}
    live = (body.vol_start, body.vol_now) if body.vol_start is not None and body.vol_now is not None else None
    dec = build_queue(db, s, body.local_hour, persist=False, live_volume=live, after_track=cur.track_id)
    new = [q["track_id"] for q in json.loads(dec.queue)][:max(0, len(old) - 1) or int(S["up_next_length"]) - 1]
    s.current_queue = json.dumps([cur.track_id] + new)
    db.commit()
    return {"up_next": [track_out(db.get(Track, t)) for t in new], "changed": new != old[1:],
            "reason": dec.reason, "target_state": dec.target_state, "lambda_used": dec.lambda_used}


@app.get("/api/sessions/{sid}")
def get_session_info(sid: str, db: Session = Depends(get_db)):
    return session_info(db, get_session(db, sid, touch=False))


@app.post("/api/sessions/{sid}/suspend")
async def suspend_session(sid: str, request: Request, db: Session = Depends(get_db)):
    """Sign out or page closed mid-session. Saves the song playing now (end_reason 'suspend', never a skip) so the
    participant can continue within resume_window_minutes. Accepts text/plain too (navigator.sendBeacon)."""
    try:
        body = SuspendIn.model_validate_json((await request.body()) or b"{}")
    except Exception as e:
        raise HTTPException(422, f"Invalid suspend body: {e}")
    s = get_session(db, sid, ("pre", "playing", "post"))
    if s.status == "playing" and body.finished is not None:
        finalize_play(db, s, body.finished)
    db.commit()
    return {"ok": True, "resume_window_minutes": S["resume_window_minutes"]}


@app.post("/api/sessions/{sid}/resume")
def resume_session(sid: str, body: ResumeIn, db: Session = Depends(get_db)):
    """Participant came back (signed in again / reloaded). Continue the same session with the next song.
    Outside the resume window the session is closed as abandoned and the participant starts it again fresh."""
    s = get_session(db, sid, "playing", touch=False)
    if idle_minutes(s) > float(S["resume_window_minutes"]):
        s.status, s.end_reason, s.ended_at = "done", "abandoned", now()
        db.commit()
        raise HTTPException(409, "This session expired. Please start it again.")
    cur = current_play(db, s)
    if cur is not None and cur.end_reason is None:      # no save arrived (crash / no beacon): estimate from events
        est = db.scalar(select(func.max(Event.position_sec)).where(
            Event.session_id == s.id, Event.queue_position == cur.queue_position)) or 0.0
        finalize_play(db, s, PlaySummary(play_id=cur.id, end_reason="suspend", listened_sec=est, max_position_sec=est))
    s.last_active_at = now()
    out = serve_next(db, s, body.local_hour)
    out["probe_due"] = False                            # don't greet a returning participant with a check-in
    out["session"] = session_info(db, s)
    return out


@app.post("/api/sessions/{sid}/mood")
def set_mood(sid: str, body: MoodIn, db: Session = Depends(get_db)):
    s = get_session(db, sid, "playing")
    if s.condition not in S["mood_chip_conditions"]:
        raise HTTPException(403, "Mood chip not available in this session")
    s.current_mood = body.mood                          # applied at the next track boundary
    db.commit()
    return {"ok": True}


@app.post("/api/sessions/{sid}/adaptation")
def set_adaptation(sid: str, body: AdaptationIn, db: Session = Depends(get_db)):
    s = get_session(db, sid, "playing")
    s.adaptation_paused = body.paused
    db.commit()
    return {"ok": True}


@app.post("/api/sessions/{sid}/probe")
def probe(sid: str, body: ProbeIn, db: Session = Depends(get_db)):
    s = get_session(db, sid, ("playing", "post"))
    db.add(SelfReport(user_id=s.user_id, session_id=s.id, kind="probe", queue_position=body.queue_position,
                      track_id=body.track_id, fit_rating=body.fit_rating, skipped=body.skipped or body.fit_rating is None,
                      client_ts_ms=body.client_ts_ms))
    db.commit()
    return {"ok": True}


@app.post("/api/sessions/{sid}/end")
def end_session(sid: str, body: EndIn, db: Session = Depends(get_db)):
    s = get_session(db, sid, ("playing", "post"))
    if s.status == "post":
        return {"ok": True}
    if body.finished:
        finalize_play(db, s, body.finished)
    plays = db.scalars(select(Play).where(Play.session_id == s.id, Play.end_reason.is_not(None))).all()
    s.status, s.ended_at, s.end_reason = "post", now(), body.reason
    if plays:
        s.skip_rate = sum(p.skip_50 or 0 for p in plays) / len(plays)
    if plays:                                           # baseline update loop (overall + time-of-day context)
        update_baseline(db.get(User, s.user_id), s.skip_rate, len(plays), s.start_hour_local)
    db.commit()
    return {"ok": True}


@app.post("/api/sessions/{sid}/post")
def post_session(sid: str, body: PostIn, db: Session = Depends(get_db)):
    s = get_session(db, sid, "post")
    valid = {i["id"] for i in S["post_session"]["items"]}
    lo, hi = S["post_session"]["scale"]["min"], S["post_session"]["scale"]["max"]
    if set(body.answers) != valid or any(not lo <= v <= hi for v in body.answers.values()):
        raise HTTPException(400, "Please answer every question")
    db.add(SelfReport(user_id=s.user_id, session_id=s.id, kind="post", need_state=body.need_state,
                      valence=body.valence, arousal=body.arousal, answers=json.dumps(body.answers),
                      open_text=body.open_text, client_ts_ms=body.client_ts_ms))
    s.status = "done"
    db.commit()
    u = db.get(User, s.user_id)
    done = completed_sessions(db, u.id)
    return {"ok": True, "sessions_done": done, "sessions_total": len(u.condition_order)}


# ---------------------------------------------------------------- event log
@app.post("/api/events")
async def log_events(request: Request, db: Session = Depends(get_db)):
    # Accepts application/json and text/plain (navigator.sendBeacon on page close).
    try:
        body = EventsIn.model_validate_json(await request.body())
    except Exception as e:
        raise HTTPException(422, f"Invalid event batch: {e}")
    ids = [e.client_event_id for e in body.events if e.client_event_id]
    seen = set(db.scalars(select(Event.client_event_id).where(Event.client_event_id.in_(ids))).all()) if ids else set()
    n = 0
    for e in body.events:
        if e.client_event_id and e.client_event_id in seen:
            continue
        seen.add(e.client_event_id)
        d = e.model_dump()
        d["payload"] = json.dumps(d["payload"]) if d["payload"] is not None else None
        db.add(Event(**d))
        n += 1
    db.commit()
    return {"ok": True, "stored": n}


# ---------------------------------------------------------------- researcher endpoints
EXPORT_TABLES = {"users": User, "sessions": ListeningSession, "plays": Play, "events": Event,
                 "decisions": Decision, "self_reports": SelfReport, "ratings": Rating, "tracks": Track}


def require_admin(x_admin_token: str = Header(default=""), token: str = ""):
    if not config.ADMIN_TOKEN:
        raise HTTPException(404, "Admin API disabled (set ADMIN_TOKEN)")
    if not secrets.compare_digest(x_admin_token or token, config.ADMIN_TOKEN):
        raise HTTPException(401, "Bad admin token")


@app.get("/api/admin/summary", dependencies=[Depends(require_admin)])
def admin_summary(db: Session = Depends(get_db)):
    """Daily data-quality check: counts per table and per condition, plays without a recorded end."""
    counts = {k: db.scalar(select(func.count()).select_from(m)) for k, m in EXPORT_TABLES.items()}
    by_cond = dict(db.execute(select(ListeningSession.condition, func.count())
                              .where(ListeningSession.status == "done").group_by(ListeningSession.condition)).all())
    open_plays = db.scalar(select(func.count()).select_from(Play).where(Play.end_reason.is_(None)))
    return {"counts": counts, "done_sessions_by_condition": by_cond, "plays_without_end": open_plays}


@app.get("/api/admin/export/{table}.csv", dependencies=[Depends(require_admin)])
def admin_export(table: str, db: Session = Depends(get_db)):
    m = EXPORT_TABLES.get(table)
    if m is None:
        raise HTTPException(404, "Unknown table")
    cols = [c.name for c in m.__table__.columns]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    for row in db.scalars(select(m)).all():
        w.writerow([getattr(row, c) for c in cols])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{table}.csv"'})


@app.exception_handler(RuntimeError)
def runtime_error(_req, exc: RuntimeError):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# ---------------------------------------------------------------- static files (dev; Nginx in production)
if config.SERVE_AUDIO and config.AUDIO_DIR.exists():
    app.mount("/audio", StaticFiles(directory=config.AUDIO_DIR), name="audio")
if config.SERVE_FRONTEND and config.FRONTEND_DIR.exists():
    class FrontendFiles(StaticFiles):
        """Browsers must revalidate (ETag -> cheap 304), so after an update nobody runs a mix of old and new files."""
        async def get_response(self, path, scope):
            resp = await super().get_response(path, scope)
            resp.headers["Cache-Control"] = "no-cache"
            return resp

    app.mount("/", FrontendFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
