#!/usr/bin/env python3
"""
Bei data gate: checks every data source for the Kenya food-price capstone,
downloads what it can, profiles it, and prints a GO / NO-GO report.

Run from the project folder (needs Python 3.10+ and pandas):
    pip install pandas
    python scripts/data_gate.py

Optional, if you already downloaded files by hand:
    python scripts/data_gate.py --wfp-csv path/to/wfp_food_prices_ken.csv \
                                --zindi-dir data/raw/zindi

It only reads KAMIS's robots.txt; it never scrapes KAMIS.
Output: console summary + data/data_gate_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import date
from pathlib import Path

import pandas as pd

UA = "bei-data-gate/1.0 (student capstone; contact: your-email@example.com)"
HDX = "https://data.humdata.org"
KAMIS = "https://kamis.kilimo.go.ke"
TARGETS = ["Maize", "Beans", "Potatoes", "Tomatoes", "Kale", "Onions", "Cabbage"]


def http_get(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_json(url: str) -> dict:
    return json.loads(http_get(url).decode("utf-8"))


# ---------------------------------------------------------------- WFP / HDX
def find_hdx_csv(dataset_id: str, exclude: tuple[str, ...] = ("quickcharts",)) -> tuple[str, str]:
    meta = http_json(f"{HDX}/api/3/action/package_show?id={urllib.parse.quote(dataset_id)}")
    for res in meta["result"]["resources"]:
        name = (res.get("name") or "").lower()
        if (res.get("format") or "").lower() == "csv" and not any(x in name for x in exclude):
            return res["download_url"] if res.get("download_url") else res["url"], res.get("name", "")
    raise RuntimeError("no CSV resource found in dataset " + dataset_id)


def read_wfp_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    # WFP files carry a second row of HXL tags (#date, #adm1+name, ...). Drop it if present.
    if len(df) and str(df.iloc[0, 0]).startswith("#"):
        df = df.iloc[1:].copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.dropna(subset=["date", "price"])


def profile_wfp(df: pd.DataFrame, min_months: int = 60, min_completeness: float = 0.8) -> dict:
    """Count monthly series that are long and complete enough to model."""
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")
    keys = [c for c in ("market", "commodity", "pricetype") if c in df.columns]
    rows = []
    for key, g in df.groupby(keys):
        span = (g["month"].max() - g["month"].min()).n + 1
        have = g["month"].nunique()
        rows.append((*key, span, have, have / span, g["month"].max()))
    ser = pd.DataFrame(rows, columns=keys + ["span_months", "months_present", "completeness", "last_month"])
    ok = ser[(ser.span_months >= min_months) & (ser.completeness >= min_completeness)]
    by_target = {}
    for t in TARGETS:
        sub = ok[ok["commodity"].str.contains(t, case=False, na=False)]
        by_target[t] = {"series": int(len(sub)), "markets": int(sub["market"].nunique())}
    return {
        "rows": int(len(df)),
        "first": str(df["date"].min().date()), "last": str(df["date"].max().date()),
        "n_markets": int(df["market"].nunique()), "n_commodities": int(df["commodity"].nunique()),
        "qualifying_series": int(len(ok)), "by_target": by_target,
        "recent_series": int((ok["last_month"] >= (df["month"].max() - 12)).sum()),
    }


def check_wfp(csv_path: str | None, out: Path) -> tuple[bool, str, dict | None]:
    try:
        if csv_path:
            path = Path(csv_path)
        else:
            url, name = find_hdx_csv("wfp-food-prices-for-kenya")
            path = out / "raw" / "wfp_hdx" / str(date.today()) / "wfp_food_prices_ken.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(http_get(url, timeout=120))
        prof = profile_wfp(read_wfp_csv(path))
        ok = prof["qualifying_series"] >= 20
        return ok, f"{prof['rows']:,} rows, {prof['first']} to {prof['last']}, {prof['qualifying_series']} qualifying monthly series", prof
    except Exception as e:  # noqa: BLE001
        return False, f"FAILED: {e}. Download the CSV manually from {HDX}/dataset/wfp-food-prices-for-kenya and re-run with --wfp-csv", None


# ---------------------------------------------------------------- covariates
def check_nasa_power() -> tuple[bool, str]:
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point?start=20240101&end=20240107"
           "&latitude=-1.29&longitude=36.82&community=ag&parameters=T2M,PRECTOTCORR&format=json")
    try:
        data = http_json(url)
        par = data["properties"]["parameter"]
        return True, f"OK, returned {len(par['T2M'])} days of T2M and PRECTOTCORR for Nairobi"
    except Exception as e:  # noqa: BLE001
        return False, f"FAILED: {e}"


def check_hdx_search(query: str) -> tuple[bool, str]:
    try:
        res = http_json(f"{HDX}/api/3/action/package_search?q={urllib.parse.quote(query)}&rows=5")["result"]["results"]
        lines = []
        for r in res:
            files = [x.get("name") for x in r.get("resources", [])][:3]
            lines.append(f"{r['name']} (updated {r.get('metadata_modified','?')[:10]}; files: {files})")
        return bool(res), "; ".join(lines) if lines else "no results"
    except Exception as e:  # noqa: BLE001
        return False, f"FAILED: {e}"


# ---------------------------------------------------------------- KAMIS (policy check only)
def check_kamis_policy() -> tuple[str, str]:
    try:
        txt = http_get(f"{KAMIS}/robots.txt", timeout=20).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return "UNKNOWN", f"robots.txt returned HTTP {e.code}. Read the site terms and ask the data owner."
    except Exception as e:  # noqa: BLE001
        return "UNKNOWN", f"could not fetch robots.txt ({e})"
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(txt.splitlines())
    allowed = rp.can_fetch(UA, f"{KAMIS}/site/market")
    head = "\n".join(txt.splitlines()[:15])
    return ("ALLOWED" if allowed else "DISALLOWED"), f"robots.txt says market pages are {'allowed' if allowed else 'disallowed'} for generic clients.\n{head}"


# ---------------------------------------------------------------- manual sources
def check_local_zindi(zdir: Path) -> tuple[bool, str]:
    f = zdir / "kamis_maize_prices.csv"
    if not f.exists():
        return False, (f"not found at {f}. Create a free Zindi account, accept the agriBORA competition rules, "
                       "download the files from the competition's Data tab into this folder.")
    df = pd.read_csv(f, low_memory=False)
    dcol = next((c for c in df.columns if "date" in c.lower()), None)
    rng = f"{pd.to_datetime(df[dcol], errors='coerce').min().date()} to {pd.to_datetime(df[dcol], errors='coerce').max().date()}" if dcol else "date column not found"
    return True, f"{len(df):,} rows, columns {list(df.columns)[:10]}, dates {rng}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wfp-csv")
    ap.add_argument("--zindi-dir", default="data/raw/zindi")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    results: list[tuple[str, str, str]] = []
    wfp_ok, wfp_msg, prof = check_wfp(a.wfp_csv, out)
    results.append(("WFP Kenya prices (HDX)", "PASS" if wfp_ok else "FAIL", wfp_msg))
    nasa_ok, nasa_msg = check_nasa_power()
    results.append(("NASA POWER weather API", "PASS" if nasa_ok else "FAIL", nasa_msg))
    for label, q in (("HDX Kenya rainfall (CHIRPS) subnational", "Kenya rainfall indicators subnational"),
                     ("HDX Kenya NDVI subnational", "Kenya NDVI subnational")):
        ok, msg = check_hdx_search(q)
        results.append((label, "PASS" if ok else "FAIL", msg))
    z_ok, z_msg = check_local_zindi(Path(a.zindi_dir))
    results.append(("Zindi agriBORA maize files (manual)", "PASS" if z_ok else "TODO", z_msg))
    k_state, k_msg = check_kamis_policy()
    results.append(("KAMIS automated access policy", k_state, k_msg))
    results.append(("World Bank Real Time Food Prices (manual)", "TODO",
                    "Open microdata.worldbank.org/index.php/catalog/6167, log in if asked, download KEN_RTFP_mkt_*.csv, save to data/raw/worldbank/"))

    # Decision rule
    monthly_ok = wfp_ok and nasa_ok
    weekly_ok = z_ok or k_state == "ALLOWED"
    if monthly_ok and weekly_ok:
        verdict = "GO: monthly multi-commodity panel (WFP) plus weekly maize benchmark (Zindi/KAMIS)."
    elif monthly_ok:
        verdict = ("CONDITIONAL GO: you can build the monthly project now. Weekly data still needs Zindi files "
                   "or written permission/export from KAMIS's owner. Time-box that request to one week.")
    else:
        verdict = "NO-GO for now: fix the failed checks above, or switch to the fallback project (see the report)."

    lines = [f"# Data gate report ({date.today()})", "", f"**Verdict: {verdict}**", "",
             "| Source | Status | Detail |", "|---|---|---|"]
    for n, s, d in results:
        lines.append(f"| {n} | {s} | {d.replace(chr(10), ' ').replace('|', '/')[:300]} |")
    if prof:
        lines += ["", "## Qualifying monthly series by commodity (>=60 months, >=80% complete)", "",
                  "| Commodity | Series | Markets |", "|---|---|---|"]
        lines += [f"| {k} | {v['series']} | {v['markets']} |" for k, v in prof["by_target"].items()]
        lines.append(f"\nSeries still reporting within the last 12 months of the file: {prof['recent_series']}")
    rep = out / "data_gate_report.md"
    rep.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {rep}")
    return 0 if monthly_ok else 1


if __name__ == "__main__":
    sys.exit(main())
