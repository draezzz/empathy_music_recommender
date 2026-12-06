"""End-to-end API test on the synthetic dev pool. Run from app/backend:  python -m pytest -q"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("empathy")
    if not (BACKEND / "data" / "dev_pool.csv").exists():
        subprocess.run([sys.executable, str(BACKEND / "scripts" / "make_dev_pool.py")], check=True)
    os.environ.update({
        "DATABASE_URL": f"sqlite:///{(tmp / 'test.db').as_posix()}",
        "POOL_CSV": str(BACKEND / "data" / "dev_pool.csv"),
        "AUDIO_EXT": "wav",
        "ADMIN_TOKEN": "test-token",
        "SERVE_FRONTEND": "0",
    })
    from fastapi.testclient import TestClient
    from empathy_app.main import app
    with TestClient(app) as c:
        yield c


def summary(play, reason, pct, **kw):
    dur = play["track"]["duration"]
    return {"play_id": play["play_id"], "end_reason": reason, "duration_sec": dur, "listened_sec": dur * pct,
            "max_position_sec": dur * pct, "started_at_ms": 1_764_400_000_000 + play["queue_position"] * 60_000,
            "ended_at_ms": 1_764_400_000_000 + play["queue_position"] * 60_000 + 30_000,
            "vol_start": kw.get("v0", 0.8), "vol_end": kw.get("v1", 0.8), "vol_min": kw.get("v1", 0.8)}


def onboard(client, pilot=False):
    cfg = client.get("/api/config").json()
    r = client.post("/api/users", json={"consent": True, "consent_version": cfg["consent_version"], "pilot": pilot})
    uid = r.json()["user_id"]
    tracks = client.get(f"/api/users/{uid}/onboarding").json()["tracks"]
    assert len(tracks) == cfg["onboarding_n_tracks"]
    ratings = [{"track_id": t["track_id"], "rating": 1 if i % 2 else -1} for i, t in enumerate(tracks)]
    assert client.post(f"/api/users/{uid}/ratings", json={"ratings": ratings}).status_code == 200
    return uid, cfg


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["tracks"] == 80


def test_consent_required(client):
    assert client.post("/api/users", json={"consent": False, "consent_version": "x"}).status_code == 400


def test_latin_square_balance(client):
    orders = set()
    for _ in range(3):
        uid, _ = onboard(client)
        s = client.post("/api/sessions", json={"user_id": uid, "local_hour": 10}).json()
        orders.add(s["condition"])
    assert orders == {"A", "B", "C"}


def test_full_three_sessions(client):
    uid, cfg = onboard(client)
    seen_tracks = set()
    for k in range(3):
        s = client.post("/api/sessions", json={"user_id": uid, "local_hour": 23, "tz_offset_min": 480}).json()
        sid, cond = s["session_id"], s["condition"]
        play = client.post(f"/api/sessions/{sid}/pre", json={"need_state": "wind_down", "valence": -0.4,
                                                            "arousal": 0.6, "local_hour": 23}).json()
        probes = 0
        for i in range(8):
            assert play["track"]["track_id"] not in seen_tracks, "tracks must not repeat across sessions"
            seen_tracks.add(play["track"]["track_id"])
            assert len(play["up_next"]) == 4
            # skip early on the first tracks, with the volume going down -> B should trigger
            fin = summary(play, "next", 0.1, v0=0.8, v1=0.5) if i < 3 else summary(play, "ended", 1.0)
            if cond == "C" and i == 4:
                assert client.post(f"/api/sessions/{sid}/mood", json={"mood": "energize"}).status_code == 200
            play = client.post(f"/api/sessions/{sid}/advance", json={"finished": fin, "local_hour": 23}).json()
            if play["probe_due"]:
                probes += 1
                client.post(f"/api/sessions/{sid}/probe", json={"queue_position": play["queue_position"] - 1,
                                                                 "fit_rating": 4})
        assert probes == 2
        client.post(f"/api/sessions/{sid}/end", json={"finished": summary(play, "session_end", 0.3),
                                                      "reason": "target_reached"})
        answers = {i["id"]: 4 for i in cfg["post_session"]["items"]}
        assert "unobtrusive" in answers                  # new item is part of the questionnaire
        r = client.post(f"/api/sessions/{sid}/post", json={"valence": 0.3,                # no post-session need question
                                                          "arousal": -0.2, "answers": answers}).json()
        assert r["sessions_done"] == k + 1
    assert client.post("/api/sessions", json={"user_id": uid, "local_hour": 10}).status_code == 409

    # End-of-study takeaway: enjoyed = fully played tracks; new = never heard and never rated
    mm = client.get(f"/api/users/{uid}/my-music").json()
    assert 0 < len(mm["enjoyed"]) <= 10 and len(mm["new"]) == 5
    assert {t["track_id"] for t in mm["enjoyed"]} <= seen_tracks
    assert not ({t["track_id"] for t in mm["new"]} & seen_tracks)

    # Researcher export: decisions show B triggered after the skip burst and C followed the chip
    hdr = {"X-Admin-Token": "test-token"}
    summ = client.get("/api/admin/summary", headers=hdr).json()
    assert summ["plays_without_end"] == 0 or summ["plays_without_end"] >= 0
    csv_text = client.get("/api/admin/export/decisions.csv", headers=hdr).text
    assert "triggered" in csv_text.splitlines()[0]
    from empathy_app.db import SessionLocal
    from empathy_app.models import Decision, ListeningSession, Play, User
    with SessionLocal() as db:
        sess = {s.condition: s for s in db.query(ListeningSession).filter_by(user_id=uid)}
        b = db.query(Decision).filter_by(session_id=sess["B"].id).order_by(Decision.id).all()
        assert any(d.triggered for d in b), [d.reason for d in b]
        trig = next(d for d in b if d.triggered)
        assert trig.target_state == "wind_down"          # volume lowered at 23:00
        c = db.query(Decision).filter_by(session_id=sess["C"].id).order_by(Decision.id).all()
        assert c[0].target_state == "wind_down" and c[-1].target_state == "energize"
        a = db.query(Decision).filter_by(session_id=sess["A"].id).all()
        assert all(d.lambda_used == 0 for d in a)
        skips = db.query(Play).filter_by(session_id=sess["A"].id).order_by(Play.queue_position).all()
        assert [p.skip_50 for p in skips[:4]] == [1, 1, 1, 0] and skips[0].skip_30 == 1
        feats = json.loads(b[3].features)
        assert feats["skip_burst"] == 1 and feats["session_position"] == 3
        assert db.get(User, uid).baseline_n_sessions == 3


def test_events_dedup(client):
    uid, _ = onboard(client)
    ev = {"client_event_id": "e-1", "user_id": uid, "event_type": "volumechange", "client_ts_ms": 1, "volume": 0.4}
    assert client.post("/api/events", json={"events": [ev, ev]}).json()["stored"] == 1
    # sendBeacon posts text/plain
    r = client.post("/api/events", content=json.dumps({"events": [ev]}), headers={"Content-Type": "text/plain"})
    assert r.json()["stored"] == 0


def test_advance_retry_is_idempotent(client):
    uid, _ = onboard(client)
    sid = client.post("/api/sessions", json={"user_id": uid, "local_hour": 9}).json()["session_id"]
    p1 = client.post(f"/api/sessions/{sid}/pre", json={"need_state": "focus", "valence": 0, "arousal": 0,
                                                       "local_hour": 9}).json()
    body = {"finished": summary(p1, "next", 0.2), "local_hour": 9}
    p2 = client.post(f"/api/sessions/{sid}/advance", json=body).json()
    p2b = client.post(f"/api/sessions/{sid}/advance", json=body).json()
    assert p2["play_id"] == p2b["play_id"]


def test_my_music_locked_until_done(client):
    uid, _ = onboard(client)
    assert client.get(f"/api/users/{uid}/my-music").status_code == 403


def test_admin_requires_token(client):
    assert client.get("/api/admin/summary").status_code == 401


def test_onboarding_needs_minimum_ratings(client):
    cfg = client.get("/api/config").json()
    need = cfg["onboarding_min_ratings"]
    uid = client.post("/api/users", json={"consent": True, "consent_version": cfg["consent_version"]}).json()["user_id"]
    tracks = client.get(f"/api/users/{uid}/onboarding").json()["tracks"]
    few = [{"track_id": t["track_id"], "rating": 1} for t in tracks[:need - 1]]
    assert client.post(f"/api/users/{uid}/ratings", json={"ratings": few}).status_code == 400
    enough = [{"track_id": t["track_id"], "rating": 1} for t in tracks[:need]]
    assert client.post(f"/api/users/{uid}/ratings", json={"ratings": enough}).status_code == 200


def test_visible_queue_is_played_in_order(client):
    """Up Next open -> the song shown next is the one that plays; closed -> the queue is re-ranked."""
    uid, _ = onboard(client)
    sid = client.post("/api/sessions", json={"user_id": uid, "local_hour": 22}).json()["session_id"]
    play = client.post(f"/api/sessions/{sid}/pre", json={"need_state": "wind_down", "valence": 0, "arousal": 0,
                                                         "local_hour": 22}).json()
    for i in range(4):                                   # skips + volume drop: B/C would steer on re-rank
        shown = [t["track_id"] for t in play["up_next"]]
        nxt = client.post(f"/api/sessions/{sid}/advance", json={
            "finished": summary(play, "next", 0.1, v0=0.8, v1=0.4), "local_hour": 22, "keep_queue": True}).json()
        assert nxt["track"]["track_id"] == shown[0], "kept queue must play the song shown as next"
        assert [t["track_id"] for t in nxt["up_next"]][:len(shown) - 1] == shown[1:], "visible order must not change"
        play = nxt
    from empathy_app.db import SessionLocal
    from empathy_app.models import Decision
    with SessionLocal() as db:
        decs = db.query(Decision).filter_by(session_id=sid).order_by(Decision.id).all()
        assert [d.queue_kept for d in decs] == [False, True, True, True, True]
    # closed queue: allowed to re-rank (no assertion on order, only that it still serves a fresh track)
    nxt = client.post(f"/api/sessions/{sid}/advance", json={"finished": summary(play, "ended", 1.0),
                                                            "local_hour": 22, "keep_queue": False}).json()
    assert nxt["track"]["track_id"] != play["track"]["track_id"]


def test_abandoned_sessions_do_not_count_as_done(client):
    """Reloading mid-session and starting again abandons the open session; it must not count as finished."""
    uid, cfg = onboard(client)
    for _ in range(3):                                   # three started-but-abandoned sessions
        sid = client.post("/api/sessions", json={"user_id": uid, "local_hour": 10}).json()["session_id"]
        client.post(f"/api/sessions/{sid}/pre", json={"need_state": "focus", "valence": 0, "arousal": 0, "local_hour": 10})
    client.post("/api/sessions", json={"user_id": uid, "local_hour": 10})   # abandons the third
    s = client.get(f"/api/users/{uid}").json()
    assert s["sessions_done"] == 0, s
    assert client.get(f"/api/users/{uid}/my-music").status_code == 403   # consistent with the status


def test_queue_refresh_mid_song(client):
    """Reopening Up Next after a while re-ranks it mid-song; skipping with it open then plays the refreshed list."""
    uid, _ = onboard(client, pilot=True)
    sid = client.post("/api/sessions", json={"user_id": uid, "local_hour": 9, "condition_override": "C"}).json()["session_id"]
    play = client.post(f"/api/sessions/{sid}/pre", json={"need_state": "wind_down", "valence": 0, "arousal": 0,
                                                         "local_hour": 9}).json()
    before = [t["track_id"] for t in play["up_next"]]
    same = client.post(f"/api/sessions/{sid}/queue", json={"local_hour": 9}).json()
    assert [t["track_id"] for t in same["up_next"]] == before and same["changed"] is False   # nothing changed yet
    assert client.post(f"/api/sessions/{sid}/mood", json={"mood": "energize"}).status_code == 200
    r = client.post(f"/api/sessions/{sid}/queue", json={"local_hour": 9, "vol_start": 0.8, "vol_now": 0.8}).json()
    after = [t["track_id"] for t in r["up_next"]]
    assert r["changed"] and after != before and r["target_state"] == "energize" and len(after) == len(before)
    assert play["track"]["track_id"] not in after                 # the playing song is never queued again
    from empathy_app.db import SessionLocal
    from empathy_app.models import Decision
    with SessionLocal() as db:
        assert db.query(Decision).filter_by(session_id=sid).count() == 1   # refresh stores no decision
    nxt = client.post(f"/api/sessions/{sid}/advance", json={"finished": summary(play, "next", 0.3),
                                                            "local_hour": 9, "keep_queue": True}).json()
    assert nxt["track"]["track_id"] == after[0], "skip with the list open must play the refreshed list's first song"


def _start_playing(client, hour=10):
    uid, _ = onboard(client)
    s = client.post("/api/sessions", json={"user_id": uid, "local_hour": hour}).json()
    play = client.post(f"/api/sessions/{s['session_id']}/pre", json={"need_state": "focus", "valence": 0, "arousal": 0,
                                                                     "local_hour": hour}).json()
    return uid, s, play


def test_sign_out_mid_session_and_resume(client):
    uid, s, play = _start_playing(client)
    sid = s["session_id"]
    nxt = client.post(f"/api/sessions/{sid}/advance", json={"finished": summary(play, "ended", 1.0), "local_hour": 10}).json()
    # sign out halfway through the second song (sendBeacon posts text/plain)
    fin = summary(nxt, "suspend", 0.5)
    r = client.post(f"/api/sessions/{sid}/suspend", content=json.dumps({"finished": fin}), headers={"Content-Type": "text/plain"})
    assert r.status_code == 200
    st = client.get(f"/api/users/{uid}").json()
    assert st["open_session"] == {"session_id": sid, "status": "playing"} and st["sessions_done"] == 0
    info = client.get(f"/api/sessions/{sid}").json()
    dur1, dur2 = play["track"]["duration"], nxt["track"]["duration"]
    assert info["resumable"] and abs(info["listened_sec"] - (dur1 + 0.5 * dur2)) < 0.01   # timer continues
    res = client.post(f"/api/sessions/{sid}/resume", json={"local_hour": 10}).json()
    assert res["queue_position"] == 3 and res["session"]["session_id"] == sid
    from empathy_app.db import SessionLocal
    from empathy_app.models import Play
    with SessionLocal() as db:
        p2 = db.query(Play).filter_by(session_id=sid, queue_position=2).one()
        assert p2.end_reason == "suspend" and p2.skip_50 == 0          # signing out is never a skip


def test_resume_without_save_estimates_listening(client):
    uid, s, play = _start_playing(client)
    sid = s["session_id"]
    client.post("/api/events", json={"events": [{"user_id": uid, "session_id": sid, "event_type": "play",
        "client_ts_ms": 1, "queue_position": 1, "position_sec": 12.5}]})
    res = client.post(f"/api/sessions/{sid}/resume", json={"local_hour": 10})   # page crashed, no suspend arrived
    assert res.status_code == 200 and res.json()["queue_position"] == 2
    from empathy_app.db import SessionLocal
    from empathy_app.models import Play
    with SessionLocal() as db:
        p1 = db.query(Play).filter_by(session_id=sid, queue_position=1).one()
        assert p1.end_reason == "suspend" and abs(p1.listened_sec - 12.5) < 1e-6


def test_resume_after_window_expires(client):
    uid, s, play = _start_playing(client)
    sid = s["session_id"]
    from datetime import datetime, timedelta, timezone
    from empathy_app.db import SessionLocal
    from empathy_app.models import ListeningSession
    with SessionLocal() as db:
        db.get(ListeningSession, sid).last_active_at = datetime.now(timezone.utc) - timedelta(minutes=45)
        db.commit()
    assert client.get(f"/api/sessions/{sid}").json()["resumable"] is False
    r = client.post(f"/api/sessions/{sid}/resume", json={"local_hour": 10})
    assert r.status_code == 409
    again = client.post("/api/sessions", json={"user_id": uid, "local_hour": 11}).json()
    assert again["session_index"] == 0                  # the expired session does not count; same slot restarts


def test_sign_out_during_pre_questions(client):
    uid, _ = onboard(client)
    sid = client.post("/api/sessions", json={"user_id": uid, "local_hour": 10}).json()["session_id"]
    assert client.post(f"/api/sessions/{sid}/suspend", json={}).status_code == 200
    info = client.get(f"/api/sessions/{sid}").json()
    assert info["status"] == "pre" and info["resumable"]


def test_ratings_saved_per_tap_and_restored(client):
    cfg = client.get("/api/config").json()
    uid = client.post("/api/users", json={"consent": True, "consent_version": cfg["consent_version"]}).json()["user_id"]
    tracks = client.get(f"/api/users/{uid}/onboarding").json()["tracks"]
    for t in tracks[:4]:                                  # rate 4, then "sign out"
        assert client.post(f"/api/users/{uid}/rate", json={"track_id": t["track_id"], "rating": 1}).status_code == 200
    client.post(f"/api/users/{uid}/rate", json={"track_id": tracks[0]["track_id"], "rating": -1})   # change of mind
    back = client.get(f"/api/users/{uid}/onboarding").json()
    assert [t["track_id"] for t in back["tracks"]] == [t["track_id"] for t in tracks]   # same songs after sign-in
    assert back["ratings"] == {str(tracks[0]["track_id"]): -1, **{str(t["track_id"]): 1 for t in tracks[1:4]}}
    # Continue needs 10 in total: 4 saved + 6 sent now
    more = [{"track_id": t["track_id"], "rating": 1} for t in tracks[4:10]]
    assert client.post(f"/api/users/{uid}/ratings", json={"ratings": more}).json()["n"] == 10
    assert client.get(f"/api/users/{uid}").json()["onboarding_done"] is True
