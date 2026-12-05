"""Chart-based pool: filter the Top Spotify Songs charts, then run build_pop_pool.py on the result.

Usage (from app/backend); extra arguments go to build_pop_pool.py:
  python scripts/build_chart_pool.py --n 400 --instrumental-share 0.2 [--no-youtube]

- Songs: charted in PH or on the global chart (empty country). A JP/KR/TW/HK song therefore only gets in if it
  also charted in PH or globally.
- Latin/Spanish/Brazilian and Indian acts are removed by the hand-checked lists below (the charts have no
  language column). Re-check the lists if the source CSV is updated.
- Instrumentals (for the focus state) additionally come from dataset.csv, instrumental rows only.
- Origins written: opm, kpop, other (non-Western, non-OPM, non-Korean), western.
"""
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

import build_pop_pool as bp

DATA = Path("data")
KAGGLE = DATA / "kaggle"
OUT = DATA / "pool_chart_test.csv"
CODES = {"PH": "PH", "": "global", "JP": "JP", "KR": "KR", "TW": "TW", "HK": "HK"}


def names(s: str) -> set[str]:
    return {x.strip() for x in s.replace("\n", " ").split(";") if x.strip()}


# a song is dropped if ANY credited artist is listed
EXCLUDE = names("""
Bad Bunny; Rauw Alejandro; Bizarrap; Rvssian; Neton Vega; Grupo Frontera; Grupo Firme; Xavi; Kapo; Alemán; KAROL G;
Jombriel; Julión Álvarez y su Norteño Banda; Luis R Conriquez; Beéle; Carin Leon; iñigo quintero; Oscar Maydon;
Fuerza Regida; Shakira; Oscar Ortiz; Eslabon Armado; Peso Pluma; Manuel Turizo; Danny Ocean; Alleh; Ryan Castro;
Quevedo; Feid; José Feliciano; Dj Agus Lima; Sevdaliza; Grelo; Luan Santana; Lauana Prado; Gustavo Moura & Rafael;
DG e Batidão Stronda; Ivete Sangalo; Brenno & Matheus; DJ TOPO; MC Tuto;
Karan Aujla; Manan Bhardwaj; Vishal Mishra
""")
# OPM acts in these charts that build_pop_pool's seed list does not have
OPM_EXTRA = names("""
ABS-CBN Music All Star; ALLMO$T; Amiel Sol; Arthur Miguel; Cean Jr.; DEMI; Dilaw; Eliza Maturan; HELLMERRY;
James Reid; Jason Dhakal; Jed Baruelo; Kitchie Nadal; Kristina Dawn; Le John; Leo Valdez; MATÉO; Nateman;
O SIDE MAFIA; OLG Zak; Robledo Timido; Ryannah J; Ryouji; SAJKA; SUPAFLY; Sugarcane; TONEEJAY; Young Blood Neet;
gins&melodies; rhodessa
""")
KPOP = names("""
ROSÉ; Jin; Jung Kook; Jimin; V; j-hope; JENNIE; LISA; SEVENTEEN; ILLIT; BABYMONSTER; ENHYPEN; NewJeans;
Stray Kids; aespa; wave to earth
""")
OTHER = names("NIKI; HYBS; Dhruv; Bernadya; Fourtwnty; Zeynep Bastık; Peggy Gou")


def unicode_norm(s) -> str:
    """build_pop_pool.norm drops non-Latin text, which breaks matching for CJK titles. Same rules, Unicode-aware."""
    s = re.sub(r"[̀-ͯ]", "", unicodedata.normalize("NFKD", str(s or ""))).lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"\s-\s.*$", " ", s).replace("&", " and ")
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFC", s)).strip()


def main():
    charts = pd.read_csv(KAGGLE / "universal_top_spotify_songs.csv", keep_default_na=False, low_memory=False)
    charts = charts[charts.country.isin(CODES)]
    wanted = set(charts[charts.country.isin(["PH", ""])].spotify_id)
    charts = charts[charts.spotify_id.isin(wanted)]
    banned = charts.artists.map(lambda a: any(x in EXCLUDE for x in a.split(", ")))
    print(f"Excluded Latin/Indian: {charts[banned].spotify_id.nunique()} songs")
    charts = charts[~banned]
    countries = charts.groupby("spotify_id").country.agg(lambda s: {CODES[c] for c in s})
    charts.to_csv(KAGGLE / "chart_filtered.csv", index=False)

    other = pd.read_csv(KAGGLE / "dataset.csv")
    other[other.instrumentalness >= 0.6].to_csv(KAGGLE / "instrumentals.csv", index=False)
    (KAGGLE / "opm_extra.txt").write_text("\n".join(sorted(OPM_EXTRA)), encoding="utf-8")

    bp.norm = unicode_norm
    sys.argv = ["build_pop_pool.py", "--source", str(KAGGLE / "chart_filtered.csv"),
                "--source", str(KAGGLE / "instrumentals.csv"), "--opm-artists", str(KAGGLE / "opm_extra.txt"),
                "--out", str(OUT), *sys.argv[1:]]
    bp.main()

    out = pd.read_csv(OUT)
    primary = out.artist.str.split(", ").str[0]
    western = out.origin == "western"
    out.loc[western & primary.isin(KPOP), ["origin", "genre_top"]] = ["kpop", "K-Pop"]
    out.loc[western & primary.isin(OTHER), "origin"] = "other"
    out.to_csv(OUT, index=False, encoding="utf-8")

    charted = out.spotify_id.map(countries)
    print(f"\n{len(out)} tracks. Origin:", out.origin.value_counts().to_dict())
    print(f"OPM share: {100 * (out.origin == 'opm').mean():.1f}%")
    print("Charted in (a song can count in several):",
          {c: int(charted.map(lambda s: isinstance(s, set) and c in s).sum()) for c in CODES.values()})
    print("From dataset.csv (instrumentals, not on these charts):", int(charted.isna().sum()))


if __name__ == "__main__":
    main()