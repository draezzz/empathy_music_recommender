"""Familiar-songs pool (build_pop_pool.py output): YouTube tracks load and reach the browser with a youtube_id."""
import csv

COLS = ["track_id", "title", "artist", "genre_top", "license", "duration", "acousticness", "danceability", "energy",
        "instrumentalness", "liveness", "speechiness", "tempo", "valence", "quad", "youtube_id", "origin", "audio_path"]


def test_youtube_pool_roundtrip(tmp_path):
    # imported here, not at module level: test_flow sets the app's env vars in a fixture before the first import
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from empathy_app.db import Base
    from empathy_app.main import track_out
    from empathy_app.models import Track
    from empathy_app.pool import load_pool_csv, read_pool_csv

    p = tmp_path / "pool.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerow([1, "Kathang Isip", "Ben&Ben", "OPM", "YouTube", 291, .8, .4, .3, 0, .1, .03, 92, .3, 0, "abcDEF12345", "opm", ""])
        w.writerow([2, "Some FMA track", "Artist", "Folk", "CC BY", 200, .5, .5, .5, .1, .1, .05, 120, .5, 1, "", "", ""])

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        assert load_pool_csv(db, p) == 2
        yt, fma = db.get(Track, 1), db.get(Track, 2)
        assert yt.youtube_id == "abcDEF12345" and yt.origin == "opm" and yt.audio_path == ""
        assert fma.youtube_id == "" and fma.audio_path.startswith("000/000002.")

        out = track_out(yt)
        assert out["youtube_id"] == "abcDEF12345" and out["audio_url"] is None and out["origin"] == "opm"
        out = track_out(fma)
        assert out["youtube_id"] is None and "/000/000002." in out["audio_url"]

    pool = read_pool_csv(p)                       # offline scripts read the same CSV
    assert list(pool.ids) == [1, 2]
