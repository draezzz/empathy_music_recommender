from typing import Literal

from pydantic import BaseModel, Field

NeedState = Literal["wind_down", "focus", "energize", "no_change"]


class ConsentIn(BaseModel):
    consent: bool
    consent_version: str
    pilot: bool = False


class RatingIn(BaseModel):
    track_id: int
    rating: Literal[-1, 1]
    preview_listened_sec: float = 0


class RatingsIn(BaseModel):
    ratings: list[RatingIn]


class SessionIn(BaseModel):
    user_id: str
    tz_offset_min: int = 0          # minutes east of UTC (= -Date.getTimezoneOffset())
    local_hour: float = Field(ge=0, lt=24)
    condition_override: Literal["A", "B", "C"] | None = None   # pilot users only


class PreIn(BaseModel):
    need_state: NeedState
    activity: str | None = None
    valence: float = Field(ge=-1, le=1)
    arousal: float = Field(ge=-1, le=1)
    client_ts_ms: int | None = None
    local_hour: float = Field(ge=0, lt=24)


class PlaySummary(BaseModel):
    """Sent by the browser when a track ends (Next pressed, audio ended, or session ended)."""
    play_id: int
    # only "next" can count as a skip; "suspend" = participant signed out / closed the page mid-song
    end_reason: Literal["next", "ended", "session_end", "error", "suspend"]
    started_at_ms: int | None = None
    ended_at_ms: int | None = None
    duration_sec: float | None = None
    listened_sec: float = 0
    max_position_sec: float = 0
    n_seeks: int = 0
    n_pauses: int = 0
    n_replays: int = 0
    vol_start: float | None = None
    vol_end: float | None = None
    vol_min: float | None = None
    n_volume_changes: int = 0
    hidden_sec: float = 0


class AdvanceIn(BaseModel):
    finished: PlaySummary
    local_hour: float = Field(ge=0, lt=24)
    # True when the participant has the Up Next list open (or had it open seconds ago): play what they saw
    keep_queue: bool = False


class QueueRefreshIn(BaseModel):
    """Participant reopened Up Next after a while: re-rank the list mid-song (the playing song is unaffected)."""
    local_hour: float = Field(ge=0, lt=24)
    vol_start: float | None = Field(default=None, ge=0, le=1)   # volume when the current song started
    vol_now: float | None = Field(default=None, ge=0, le=1)


class SuspendIn(BaseModel):
    """Sign out / page closed mid-session: save the song playing now so the session can be resumed."""
    finished: PlaySummary | None = None


class ResumeIn(BaseModel):
    local_hour: float = Field(ge=0, lt=24)


class EndIn(BaseModel):
    finished: PlaySummary | None = None
    reason: Literal["target_reached", "user_finished", "user_early", "error"] = "target_reached"


class MoodIn(BaseModel):
    mood: NeedState


class AdaptationIn(BaseModel):
    paused: bool


class ProbeIn(BaseModel):
    queue_position: int
    track_id: int | None = None
    fit_rating: int | None = Field(default=None, ge=1, le=5)
    skipped: bool = False
    client_ts_ms: int | None = None


class PostIn(BaseModel):
    need_state: NeedState | None = None     # no longer asked after the session (only before); kept for old clients
    valence: float = Field(ge=-1, le=1)
    arousal: float = Field(ge=-1, le=1)
    answers: dict[str, int]
    open_text: str | None = Field(default=None, max_length=4000)
    client_ts_ms: int | None = None


class EventIn(BaseModel):
    client_event_id: str | None = Field(default=None, max_length=40)
    user_id: str
    session_id: str | None = None
    condition: str | None = None
    track_id: int | None = None
    queue_position: int | None = None
    event_type: str = Field(max_length=32)
    client_ts_ms: int
    tz_offset_min: int | None = None
    position_sec: float | None = None
    duration_sec: float | None = None
    volume: float | None = None
    muted: bool | None = None
    payload: dict | None = None


class EventsIn(BaseModel):
    events: list[EventIn] = Field(max_length=500)
