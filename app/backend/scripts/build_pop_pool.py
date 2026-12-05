"""Build a familiar-songs pool (mostly Western + OPM) streamed through YouTube, as a drop-in pool_final.csv.

Why: FMA tracks are Creative Commons but unknown to participants. Familiar songs cannot be self-hosted, so each
track gets a youtube_id and the browser plays it with the YouTube IFrame player (frontend/js/yt-audio.js).
The recommender only needs the 7 descriptors in pool.VECTOR_COLS. Spotify's audio features use the same
definitions and 0-1 scales as the Echonest features FMA shipped with.

Inputs (--source, repeatable): CSVs that already contain Spotify audio features. The Spotify API no longer
serves audio features to new apps, so use public dumps, e.g.
  - Kaggle "Spotify Tracks Dataset" (maharshipandya): dataset.csv  -> popularity + track_genre, ~114k tracks
  - Kaggle "Top Spotify Songs in 73 Countries" (asaniczka): universal_top_spotify_songs.csv
        rows with country == PH mark songs as familiar in the Philippines (they get a ranking bonus)
  - Kaggle "Spotify 1.2M+ Songs" (rodolfofigueroa): tracks_features.csv -> wide OPM coverage, no popularity
  - a hand-made CSV in the same column layout (title, artist, energy, ... plus optional origin=opm/western)
Column names are matched loosely (track_name/name/title, artists/artist, duration_ms/duration, ...).

OPM vs Western: a track is OPM if its origin column says so, or any of its artists is in the OPM artist list
(built in below, extend with --opm-artists file.txt, one name per line). Everything else is "western".

Selection:
  - quality filters: 2-6 min, not spoken word (speechiness <= 0.66), not explicit unless --allow-explicit
  - familiarity: popularity >= --min-pop (rows without popularity count only for listed OPM artists)
  - an instrumental reserve (--instrumental-share, instrumentalness >= 0.6) so the "focus" need state has
    candidates: almost all popular songs have vocals (instrumentalness ~0), and focus targets >= 0.6
  - --n tracks split --opm-share OPM / rest Western, balanced over the energy x valence quadrants
    (median split, as in the FMA guide), most popular first, at most --max-per-artist songs per artist
YouTube:
  - search: ytmusicapi "songs" results (official audio uploads, no music-video intros), or the YouTube Data
    API search (--search data-api, 100 quota units per search)
  - verify: YouTube Data API videos.list (1 unit per 50 ids) -> embeddable, public, playable in --region,
    duration within --dur-tol seconds of Spotify's. Needs YOUTUBE_API_KEY (or --api-key). Without a key
    the pool is written unverified (the app skips videos that fail to play, but fix this before the study).
  - searches and verifications are cached in --cache, so reruns are cheap.

Usage (from app/backend):
  pip install ytmusicapi
  set YOUTUBE_API_KEY=...            (PowerShell: $env:YOUTUBE_API_KEY="...")
  python scripts/build_pop_pool.py --source ~/kaggle/dataset.csv --source ~/kaggle/universal_top_spotify_songs.csv \
      --source ~/kaggle/tracks_features.csv --out data/pool_final.csv
  python scripts/check_pool_coverage.py data/pool_final.csv
  python scripts/load_pool.py data/pool_final.csv --replace
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd

FEATURES = ["acousticness", "danceability", "energy", "instrumentalness", "liveness", "speechiness", "tempo", "valence"]
ALIASES = {
    "title": ["title", "track_name", "name", "song", "track"],
    "artist": ["artist", "artists", "artist_name", "artists_names"],
    "duration": ["duration", "duration_ms", "duration_sec"],
    "popularity": ["popularity", "track_popularity"],
    "genre": ["genre", "track_genre", "genre_top", "playlist_genre"],
    "explicit": ["explicit", "is_explicit"],
    "country": ["country"],
    "spotify_id": ["spotify_id", "track_id", "id"],
    "origin": ["origin"],
}
# Seed list of OPM acts (case/accents ignored). Extend with --opm-artists.
OPM_ARTISTS = """
Ben&Ben; Moira Dela Torre; SB19; BINI; Eraserheads; Rivermaya; Parokya Ni Edgar; Kamikazee; December Avenue;
IV Of Spades; Zack Tabudlo; Arthur Nery; Adie; Juan Karlos; Cup of Joe; Dionela; TJ Monterde; KZ Tandingan;
Morissette; Sarah Geronimo; Regine Velasquez; Gary Valenciano; Up Dharma Down; This Band; Silent Sanctuary;
Hale; Sponge Cola; Spongecola; Bamboo; APO Hiking Society; Itchyworms; Unique Salonga; Maki; Rob Deniel;
Al James; Skusta Clee; Ex Battalion; Flow G; Gloc-9; Kiyo; Lola Amour; Mayonnaise; The Juans; Yeng Constantino;
Angeline Quinto; Daryl Ong; Callalily; Urbandub; Orange & Lemons; Sugarfree; Cueshé; Six Part Invention;
The Dawn; Rico Blanco; Ely Buendia; Gracenote; Autotelic; Munimuni; Clara Benin; Reese Lansangan; Johnoy Danao;
Leanne & Naara; Jireh Lim; Jason Dy; Michael Pangilinan; Bugoy Drilon; Erik Santos; Jessa Zaragoza; Martin Nievera;
Ogie Alcasid; Jose Mari Chan; Basil Valdez; Freddie Aguilar; Asin; Hotdog; VST & Co.; Imago; Shamrock;
Zelle; Belle Mariano; Darren Espanto; Julie Anne San Jose; Janine Berdin; Nobita; Over October; Mrld; Jroa;
Kenaniah; Sunkissed Lola; Earl Agustin; Paul Pablo; Janine Teñoso; Bea Lorenzo; Agsunta; Mayonnaise; 6cyclemind;
Join The Club; Moonstar88; Paraluman; The Itchyworms; Calein; Fitterkarma; Waiian; Hev Abi; Shanti Dope
"""
WESTERN_GENRES = {
    "acoustic", "alt-rock", "alternative", "british", "chill", "country", "dance", "disco", "edm", "electronic",
    "folk", "funk", "guitar", "happy", "hip-hop", "indie", "indie-pop", "pop", "pop-film", "power-pop", "r-n-b",
    "rock", "rock-n-roll", "sad", "singer-songwriter", "songwriter", "soul", "synth-pop", "disney", "romance",
}
INSTRUMENTAL_GENRES = {"piano", "study", "ambient", "classical", "new-age", "sleep", "chill", "soundtrack", "lo-fi"}


# ---------------------------------------------------------------- helpers
def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)                       # (feat. x), [Remastered]
    s = re.sub(r"\s-\s.*$", " ", s)                              # " - Remastered 2011"
    s = s.replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def split_artists(a) -> list[str]:
    a = str(a or "").strip().strip("[]")
    parts = re.split(r";|,(?![^()]*\))", a)
    return [p.strip().strip("'\"") for p in parts if p.strip().strip("'\"")]


def pick(df: pd.DataFrame, key: str):
    for c in ALIASES[key]:
        if c in df.columns:
            return df[c]
    return None


def load_source(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        sys.exit(f"{path}: missing audio-feature columns {missing}")
    out = pd.DataFrame({f: pd.to_numeric(df[f], errors="coerce") for f in FEATURES})
    for key in ALIASES:
        col = pick(df, key)
        out[key] = col.values if col is not None else None
    dur = pd.to_numeric(out["duration"], errors="coerce")
    out["duration"] = dur / 1000 if dur.median() > 10000 else dur      # ms -> s
    out["popularity"] = pd.to_numeric(out["popularity"], errors="coerce")
    out["explicit"] = out["explicit"].astype(str).str.lower().isin(["true", "1", "yes"])
    out["ph_chart"] = out["country"].astype(str).str.upper().eq("PH")
    out["source"] = path.name
    print(f"  {path.name}: {len(out):,} rows")
    return out


def iso_duration(s: str) -> float:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return 0.0
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


# ---------------------------------------------------------------- YouTube
class YouTube:
    def __init__(self, args):
        self.args = args
        self.cache_path = args.cache
        self.cache = json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {}
        self.cache.setdefault("search", {}); self.cache.setdefault("video", {})
        self.key = args.api_key or os.getenv("YOUTUBE_API_KEY", "")
        self._ytm = None

    def save(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=0), encoding="utf-8")

    def _get(self, endpoint, params):
        import requests
        r = requests.get(f"https://www.googleapis.com/youtube/v3/{endpoint}", params={**params, "key": self.key}, timeout=20)
        if r.status_code == 403 and "quota" in r.text.lower():
            self.save(); sys.exit("YouTube Data API quota exhausted. Progress is cached: rerun tomorrow.")
        r.raise_for_status()
        return r.json()

    def candidates(self, title, artist, duration) -> list[str]:
        """Ranked candidate video ids for one track (cached)."""
        key = f"{norm(title)}|{norm(artist)}"
        if key in self.cache["search"]:
            return self.cache["search"][key]
        ids = []
        if self.args.search == "ytmusic":
            if self._ytm is None:
                try:
                    from ytmusicapi import YTMusic
                except ImportError:
                    sys.exit("pip install ytmusicapi   (or use --search data-api)")
                self._ytm = YTMusic()
            try:
                res = self._ytm.search(f"{title} {artist}", filter="songs", limit=5)
            except Exception as e:                                 # network hiccup: don't cache
                print(f"    search failed for {title!r}: {e}")
                return []
            nt, na = norm(title), norm(artist)
            for r in res:
                rt = norm(r.get("title")); ras = [norm(a.get("name")) for a in r.get("artists") or []]
                title_ok = rt and (nt in rt or rt in nt)
                artist_ok = any(a and (a in na or na in a) for a in ras)
                dur_ok = abs((r.get("duration_seconds") or 0) - duration) <= self.args.dur_tol
                if r.get("videoId") and title_ok and artist_ok and dur_ok:
                    ids.append(r["videoId"])
            time.sleep(self.args.sleep)
        else:
            if not self.key:
                sys.exit("--search data-api needs YOUTUBE_API_KEY")
            j = self._get("search", {"part": "snippet", "type": "video", "videoEmbeddable": "true", "videoCategoryId": "10",
                                     "regionCode": self.args.region, "maxResults": 5, "q": f"{artist} {title} audio"})
            ids = [it["id"]["videoId"] for it in j.get("items", [])]
        self.cache["search"][key] = ids
        return ids

    def verify(self, ids: list[str]) -> None:
        """Fill cache['video'][id] = {ok, duration, why} for ids not yet checked."""
        todo = [i for i in dict.fromkeys(ids) if i not in self.cache["video"]]
        if not self.key:
            return
        for k in range(0, len(todo), 50):
            batch = todo[k:k + 50]
            j = self._get("videos", {"part": "status,contentDetails", "id": ",".join(batch), "maxResults": 50})
            seen = set()
            for it in j.get("items", []):
                st, cd = it.get("status", {}), it.get("contentDetails", {})
                rr = cd.get("regionRestriction", {})
                region_ok = (self.args.region in rr["allowed"]) if "allowed" in rr else self.args.region not in rr.get("blocked", [])
                why = [w for w, bad in (("not embeddable", not st.get("embeddable")), ("not public", st.get("privacyStatus") != "public"),
                                        (f"blocked in {self.args.region}", not region_ok)) if bad]
                self.cache["video"][it["id"]] = {"ok": not why, "duration": iso_duration(cd.get("duration")), "why": ", ".join(why)}
                seen.add(it["id"])
            for i in batch:
                if i not in seen:
                    self.cache["video"][i] = {"ok": False, "duration": 0, "why": "not found"}
            self.save()

    def choose(self, ids: list[str], duration: float) -> str | None:
        for i in ids:
            v = self.cache["video"].get(i)
            if v is None:                                           # unverified (no API key)
                return i
            if v["ok"] and abs(v["duration"] - duration) <= self.args.dur_tol:
                return i
        return None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, action="append", required=True, help="CSV with Spotify audio features (repeatable)")
    ap.add_argument("--out", type=Path, default=Path("data/pool_final.csv"))
    ap.add_argument("--n", type=int, default=800, help="target pool size")
    ap.add_argument("--opm-share", type=float, default=0.30)
    ap.add_argument("--instrumental-share", type=float, default=0.12, help="share reserved for instrumentalness >= 0.6 (focus)")
    ap.add_argument("--min-pop", type=int, default=55, help="minimum Spotify popularity for Western songs")
    ap.add_argument("--opm-min-pop", type=int, default=30)
    ap.add_argument("--instrumental-min-pop", type=int, default=35)
    ap.add_argument("--max-per-artist", type=int, default=4)
    ap.add_argument("--allow-explicit", action="store_true")
    ap.add_argument("--genres", default=",".join(sorted(WESTERN_GENRES)), help="allowed genres for rows that have one")
    ap.add_argument("--opm-artists", type=Path, help="extra OPM artist names, one per line")
    ap.add_argument("--search", choices=["ytmusic", "data-api"], default="ytmusic")
    ap.add_argument("--api-key", default="", help="YouTube Data API key (default: env YOUTUBE_API_KEY)")
    ap.add_argument("--region", default="PH", help="participants' country code for region restrictions")
    ap.add_argument("--dur-tol", type=float, default=10.0, help="max |YouTube - Spotify| duration in seconds")
    ap.add_argument("--oversample", type=float, default=1.6, help="candidates searched per needed slot")
    ap.add_argument("--sleep", type=float, default=0.3, help="pause between ytmusic searches (s)")
    ap.add_argument("--cache", type=Path, default=Path("data/yt_cache.json"))
    ap.add_argument("--no-youtube", action="store_true", help="only select tracks (dry run of the filters)")
    args = ap.parse_args()

    # -- load + normalise
    print("Sources:")
    df = pd.concat([load_source(p) for p in args.source], ignore_index=True)
    df = df.dropna(subset=["title", "artist", "energy", "valence", "duration"])
    df["artists"] = df["artist"].map(split_artists)
    df = df[df["artists"].map(len) > 0]
    df["artist"] = df["artists"].map(lambda a: ", ".join(a[:3]))
    df["primary"] = df["artists"].map(lambda a: norm(a[0]))
    df["key"] = df["title"].map(norm) + "|" + df["primary"]

    opm = {norm(a) for a in OPM_ARTISTS.replace("\n", " ").split(";") if a.strip()}
    if args.opm_artists:
        opm |= {norm(line) for line in args.opm_artists.read_text(encoding="utf-8").splitlines() if line.strip()}
    is_opm_artist = df["artists"].map(lambda a: any(norm(x) in opm for x in a))
    df["origin"] = df["origin"].astype(str).str.lower().where(df["origin"].astype(str).str.lower().isin(["opm", "western"]),
                                                               is_opm_artist.map({True: "opm", False: "western"}))

    # familiarity: best popularity across sources, PH chart presence
    agg = df.groupby("key").agg(pop=("popularity", "max"), ph=("ph_chart", "any"), genre=("genre", "first"))
    df = df.drop_duplicates("key").set_index("key").drop(columns=["popularity", "ph_chart", "genre"]).join(agg).reset_index()
    print(f"Unique songs: {len(df):,}  (OPM {int((df.origin == 'opm').sum()):,})")

    # -- filters
    genres = {g.strip() for g in args.genres.split(",") if g.strip()}
    g = df["genre"].astype(str).str.lower()
    df["instrumental"] = df["instrumentalness"] >= 0.6
    keep = df["duration"].between(120, 360) & (df["speechiness"] <= 0.66)
    if not args.allow_explicit:
        keep &= ~df["explicit"]
    pop = df["pop"]
    familiar = (
        ((df.origin == "opm") & (pop.isna() | (pop >= args.opm_min_pop)))
        | ((df.origin == "western") & ~df.instrumental & (pop >= args.min_pop) & (df["genre"].isna() | g.isin(genres) | df.ph))
        | (df.instrumental & (pop >= args.instrumental_min_pop) & (df["genre"].isna() | g.isin(INSTRUMENTAL_GENRES | genres)))
    )
    df = df[keep & familiar].copy()
    df["rank"] = df["pop"].fillna(50) + 15 * df["ph"]               # PH chart songs first
    med_e, med_v = df["energy"].median(), df["valence"].median()
    df["quad"] = (df["energy"] > med_e).astype(int) * 2 + (df["valence"] > med_v).astype(int)
    print(f"After filters: {len(df):,}  OPM {int((df.origin == 'opm').sum()):,}  instrumental {int(df.instrumental.sum()):,}")

    # -- quotas: (segment, quad) cells
    n_inst = round(args.n * args.instrumental_share)
    n_opm = round(args.n * args.opm_share)
    n_west = args.n - n_opm - n_inst
    segments = {
        "opm": (df.origin == "opm") & ~df.instrumental,
        "western": (df.origin == "western") & ~df.instrumental,
        "instrumental": df.instrumental,
    }
    quota = {"opm": n_opm, "western": n_west, "instrumental": n_inst}

    yt = None if args.no_youtube else YouTube(args)
    chosen, per_artist, used = [], {}, set()

    def take(rows: pd.DataFrame, need: int, seg: str, label: str) -> int:
        """Add up to `need` tracks from `rows` (best first), respecting the artist cap and YouTube availability."""
        cands = []
        for _, r in rows.iterrows():
            if r.key in used or per_artist.get(r.primary, 0) + sum(c.primary == r.primary for c in cands) >= args.max_per_artist:
                continue
            cands.append(r)
            if len(cands) >= need * (1 if yt is None else args.oversample) + 2:
                break
        ids = {}
        if yt:
            for i, r in enumerate(cands, 1):
                ids[r.key] = yt.candidates(r.title, r.artists[0], r.duration)
                if i % 25 == 0:
                    print(f"    {label}: searched {i}/{len(cands)}"); yt.save()
            yt.save()
            yt.verify([v for vs in ids.values() for v in vs])
        taken = 0
        for r in cands:
            if taken >= need or per_artist.get(r.primary, 0) >= args.max_per_artist:
                continue
            vid = yt.choose(ids[r.key], r.duration) if yt else ""
            if yt and not vid:
                continue
            rec = r.to_dict(); rec["youtube_id"] = vid; rec["segment"] = seg
            chosen.append(rec); used.add(r.key); per_artist[r.primary] = per_artist.get(r.primary, 0) + 1; taken += 1
        return taken

    chosen, per_artist = [], {}
    for seg, mask in segments.items():
        pool = df[mask].sort_values("rank", ascending=False)
        quads = sorted(pool["quad"].unique())
        nq = max(1, len(quads))
        per_q = {q: quota[seg] // max(1, len(quads)) + (1 if i < quota[seg] % max(1, len(quads)) else 0) for i, q in enumerate(quads)}
        got = 0
        for i, q in enumerate(quads):
            need = quota[seg] // nq + (1 if i < quota[seg] % nq else 0)
            taken = take(pool[pool.quad == q], need, seg, f"{seg} q{q}")
        for q in quads:
            cell = pool[pool.quad == q]
            need, taken = per_q[q], 0
            cands = []
            for _, r in cell.iterrows():                          # artist cap, then oversample for YouTube losses
                if per_artist.get(r.primary, 0) + sum(c.primary == r.primary for c in cands) >= args.max_per_artist:
                    continue
                cands.append(r)
                if len(cands) >= need * (1 if yt is None else args.oversample) + 2:
                    break
            if yt:
                ids = {}
                for i, r in enumerate(cands, 1):
                    ids[r.key] = yt.candidates(r.title, r.artists[0], r.duration)
                    if i % 25 == 0:
                        print(f"    {seg} q{q}: searched {i}/{len(cands)}"); yt.save()
                yt.save()
                yt.verify([v for vs in ids.values() for v in vs])
            for r in cands:
                if taken >= need or per_artist.get(r.primary, 0) >= args.max_per_artist:
                    continue
                vid = yt.choose(ids[r.key], r.duration) if yt else ""
                if yt and not vid:
                    continue
                rec = r.to_dict(); rec["youtube_id"] = vid; rec["segment"] = seg
                chosen.append(rec); per_artist[r.primary] = per_artist.get(r.primary, 0) + 1; taken += 1
            got += taken
            print(f"  {seg:<12} quad {q}: {taken}/{need} (from {int((pool.quad == q).sum()):,} eligible)")
        if got < quota[seg]:                                    # fill short quadrants from the rest of the segment
            extra = take(pool, quota[seg] - got, seg, f"{seg} fill")
            got += extra
            print(f"  {seg:<12} fill from other quadrants: +{extra}")
            print(f"  {seg:<12} quad {q}: {taken}/{need} (from {len(cell):,} eligible)")
        if got < quota[seg]:
            print(f"  ! {seg}: only {got}/{quota[seg]} - loosen filters or add sources")

    if not chosen:
        sys.exit("No tracks selected.")
    out = pd.DataFrame(chosen).reset_index(drop=True)
    out.index = out.index + 1
    out.index.name = "track_id"
    out["genre_top"] = out["genre"].fillna("").astype(str).str.replace("-", " ").str.title().where(out.origin != "opm", "OPM")
    out["license"] = "YouTube"
    out["audio_path"] = ""
    out["popularity"] = out["pop"]
    cols = ["title", "artist", "genre_top", "license", "duration", *FEATURES, "quad", "youtube_id", "origin",
            "segment", "spotify_id", "popularity", "audio_path"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(args.out, encoding="utf-8")
    print(f"\nWrote {len(out)} tracks -> {args.out}")
    print(out.groupby(["segment", "quad"]).size().unstack(fill_value=0).to_string())
    if yt and not yt.key:
        print("\nWARNING: no YOUTUBE_API_KEY - embeddability/region NOT verified. Verify before the study.")


if __name__ == "__main__":
    main()
    main()