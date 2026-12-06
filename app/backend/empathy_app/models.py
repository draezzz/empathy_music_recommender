"""Database tables for Study 2.

users         anonymous participants (no PII), consent record, Latin-square order, skip baseline
tracks        the FMA pool with Echonest descriptors
ratings       onboarding like/dislike ratings (taste profile)
sessions      one listening session = one condition
plays         one row per track played in a session (derived summary: played %, skips, volume, seeks)
events        raw client event log (JS -> FastAPI), wall-clock timestamps
decisions     what the recommender saw and decided at each track boundary
self_reports  pre-session, in-session fit probes, post-session questionnaires
"""
from datetime import datetime, timezone

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)          # e.g. P-7F3K2Q
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    consent_version: Mapped[str] = mapped_column(String(32))
    consent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    latin_row: Mapped[int] = mapped_column(Integer)
    condition_order: Mapped[str] = mapped_column(String(8))                # e.g. "BCA"
    baseline_skip: Mapped[float] = mapped_column(Float)                    # EMA of per-session skip rate
    baseline_n_sessions: Mapped[int] = mapped_column(Integer, default=0)
    baseline_by_context: Mapped[str] = mapped_column(Text, default="{}")   # {"night": {"p": 0.41, "n": 2}, ...}
    onboarding_done: Mapped[bool] = mapped_column(Boolean, default=False)
    is_pilot: Mapped[bool] = mapped_column(Boolean, default=False)


class Track(Base):
    __tablename__ = "tracks"
    track_id: Mapped[int] = mapped_column(Integer, primary_key=True)        # FMA track id, or a catalog row id
    title: Mapped[str] = mapped_column(String(300), default="")
    artist: Mapped[str] = mapped_column(String(300), default="")
    genre_top: Mapped[str] = mapped_column(String(100), default="")
    license: Mapped[str] = mapped_column(String(300), default="")
    duration: Mapped[float] = mapped_column(Float)
    acousticness: Mapped[float] = mapped_column(Float)
    danceability: Mapped[float] = mapped_column(Float)
    energy: Mapped[float] = mapped_column(Float)
    instrumentalness: Mapped[float] = mapped_column(Float)
    liveness: Mapped[float] = mapped_column(Float)
    speechiness: Mapped[float] = mapped_column(Float)
    tempo: Mapped[float] = mapped_column(Float)
    valence: Mapped[float] = mapped_column(Float)
    quad: Mapped[int] = mapped_column(Integer)                              # energy x valence quadrant 0-3
    audio_path: Mapped[str] = mapped_column(String(64), default="")         # e.g. 014/014391.mp3; "" for YouTube tracks
    youtube_id: Mapped[str | None] = mapped_column(String(32), default="")  # set -> streamed via the YouTube IFrame player
    origin: Mapped[str | None] = mapped_column(String(16), default="")      # catalog segment: "opm" / "western" ("" for FMA)


class Rating(Base):
    __tablename__ = "ratings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    track_id: Mapped[int] = mapped_column(ForeignKey("tracks.track_id"))
    rating: Mapped[int] = mapped_column(Integer)                            # +1 like, -1 dislike
    preview_listened_sec: Mapped[float] = mapped_column(Float, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ListeningSession(Base):
    __tablename__ = "sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)          # uuid4
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    condition: Mapped[str] = mapped_column(String(2))                      # A / B / C
    session_index: Mapped[int] = mapped_column(Integer)                    # 0-based position in the Latin-square order
    status: Mapped[str] = mapped_column(String(16), default="pre")         # pre -> playing -> post -> done
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    playing_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    tz_offset_min: Mapped[int] = mapped_column(Integer, default=0)         # client getTimezoneOffset() * -1
    start_hour_local: Mapped[int] = mapped_column(Integer, default=0)
    pre_need_state: Mapped[str | None] = mapped_column(String(16), nullable=True)
    activity: Mapped[str | None] = mapped_column(String(64), nullable=True)
    current_mood: Mapped[str | None] = mapped_column(String(16), nullable=True)   # Condition C (pre-session + chip)
    adaptation_paused: Mapped[bool] = mapped_column(Boolean, default=False)
    current_queue: Mapped[str] = mapped_column(Text, default="[]")         # JSON list of upcoming track ids
    n_plays: Mapped[int] = mapped_column(Integer, default=0)
    skip_rate: Mapped[float | None] = mapped_column(Float, nullable=True)  # filled at session end
    end_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    last_active_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=True)


class Play(Base):
    __tablename__ = "plays"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id"), index=True)
    queue_position: Mapped[int] = mapped_column(Integer)                   # 1-based track index in session
    track_id: Mapped[int] = mapped_column(ForeignKey("tracks.track_id"))
    decision_id: Mapped[int | None] = mapped_column(ForeignKey("decisions.id"), nullable=True)
    started_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # client wall clock (epoch ms)
    ended_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    end_reason: Mapped[str | None] = mapped_column(String(16), nullable=True)     # next | ended | session_end
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    listened_sec: Mapped[float | None] = mapped_column(Float, nullable=True)      # time actually playing
    max_position_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    played_pct: Mapped[float | None] = mapped_column(Float, nullable=True)        # listened / duration, 0-100
    skip_50: Mapped[int | None] = mapped_column(Integer, nullable=True)           # Next pressed and played < 50 %
    skip_30: Mapped[int | None] = mapped_column(Integer, nullable=True)           # early skip, played < 30 %
    n_seeks: Mapped[int] = mapped_column(Integer, default=0)
    n_pauses: Mapped[int] = mapped_column(Integer, default=0)
    n_replays: Mapped[int] = mapped_column(Integer, default=0)
    vol_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    vol_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    vol_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_volume_changes: Mapped[int] = mapped_column(Integer, default=0)
    hidden_sec: Mapped[float] = mapped_column(Float, default=0)                   # tab hidden while playing (unattended?)


class Event(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(16), index=True)
    session_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    condition: Mapped[str | None] = mapped_column(String(2), nullable=True)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    queue_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_type: Mapped[str] = mapped_column(String(32), index=True)
    client_ts_ms: Mapped[int] = mapped_column(BigInteger)                  # wall clock, epoch ms (UTC)
    tz_offset_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    server_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    position_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    volume: Mapped[float | None] = mapped_column(Float, nullable=True)     # in-browser volume 0-1 only
    muted: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    payload: Mapped[str | None] = mapped_column(Text, nullable=True)       # JSON extras
    client_event_id: Mapped[str | None] = mapped_column(String(40), unique=True, nullable=True)  # de-duplicates retries


class Decision(Base):
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id"), index=True)
    for_queue_position: Mapped[int] = mapped_column(Integer)               # the track index this decision picked
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    condition: Mapped[str] = mapped_column(String(2))
    features: Mapped[str] = mapped_column(Text)                            # JSON live feature vector
    skip_prob: Mapped[float | None] = mapped_column(Float, nullable=True)  # Study 1 LightGBM next-skip probability
    triggered: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    inferred_state: Mapped[str | None] = mapped_column(String(16), nullable=True)
    target_state: Mapped[str | None] = mapped_column(String(16), nullable=True)   # state actually steered toward
    lambda_used: Mapped[float] = mapped_column(Float, default=0)
    queue_kept: Mapped[bool] = mapped_column(Boolean, default=False)      # played the Up Next list the user saw
    reason: Mapped[str] = mapped_column(Text, default="")
    queue: Mapped[str] = mapped_column(Text)                               # JSON [{track_id, score, ...}]


class SelfReport(Base):
    __tablename__ = "self_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    session_id: Mapped[str | None] = mapped_column(ForeignKey("sessions.id"), nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String(8))                           # pre | probe | post
    queue_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    client_ts_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    need_state: Mapped[str | None] = mapped_column(String(16), nullable=True)
    activity: Mapped[str | None] = mapped_column(String(64), nullable=True)
    valence: Mapped[float | None] = mapped_column(Float, nullable=True)    # -1 (unpleasant) .. +1 (pleasant)
    arousal: Mapped[float | None] = mapped_column(Float, nullable=True)    # -1 (calm) .. +1 (activated)
    fit_rating: Mapped[int | None] = mapped_column(Integer, nullable=True) # 1-5 probe
    answers: Mapped[str | None] = mapped_column(Text, nullable=True)       # JSON {item_id: 1-5}
    open_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    skipped: Mapped[bool] = mapped_column(Boolean, default=False)          # probe dismissed
