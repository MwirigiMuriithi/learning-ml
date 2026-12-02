"""Close the loop: join logged predictions with actual prices as they arrive and compute live error."""
from __future__ import annotations

import pandas as pd

KEY = ["market", "commodity", "price_type"]


def join_predictions_with_actuals(preds: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    if preds.empty or obs.empty:
        return pd.DataFrame()
    p = preds.copy()
    p["target_period"] = pd.to_datetime(p["target_period"])
    p = p.drop_duplicates(KEY + ["as_of", "horizon"], keep="last")          # repeated requests count once
    o = obs.copy()
    o["period"] = pd.to_datetime(o["period"])
    o = o.sort_values("logged_at").drop_duplicates(KEY + ["period"], keep="last").rename(
        columns={"period": "target_period", "price_kes_kg": "actual"})
    return p.merge(o[KEY + ["target_period", "actual"]], on=KEY + ["target_period"], how="inner")


def rolling_performance(preds: pd.DataFrame, obs: pd.DataFrame, last_n: int | None = None,
                        min_pairs: int = 20, rmae_alert: float = 1.0, coverage_low: float = 0.65,
                        coverage_high: float = 0.95) -> dict:
    j = join_predictions_with_actuals(preds, obs)
    if j.empty:
        return {"pairs": 0, "message": "no predictions have been matched with actual prices yet", "by_horizon": {}}
    j = j.sort_values("target_period")
    if last_n:
        j = j.tail(last_n)
    j["abs_err"] = (j["point"] - j["actual"]).abs()
    j["naive_abs_err"] = (j["last_price"] - j["actual"]).abs()
    j["in80"] = (j["actual"] >= j["lower_80"]) & (j["actual"] <= j["upper_80"])
    res = {"pairs": int(len(j)), "by_horizon": {}, "alerts": []}
    for h, g in j.groupby("horizon"):
        r = {"n": int(len(g)), "mae": round(float(g["abs_err"].mean()), 3),
             "rmae": round(float(g["abs_err"].mean() / g["naive_abs_err"].mean()), 3) if g["naive_abs_err"].mean() > 0 else None,
             "coverage_80": round(float(g["in80"].mean()), 3), "bias": round(float((g["point"] - g["actual"]).mean()), 3)}
        res["by_horizon"][int(h)] = r
        if r["n"] >= min_pairs:
            if r["rmae"] is not None and r["rmae"] > rmae_alert:
                res["alerts"].append(f"horizon {h}: rolling rMAE {r['rmae']} is above {rmae_alert} (worse than naive)")
            if not coverage_low <= r["coverage_80"] <= coverage_high:
                res["alerts"].append(f"horizon {h}: 80% interval coverage {r['coverage_80']} outside "
                                     f"[{coverage_low}, {coverage_high}]")
    res["status"] = "alert" if res["alerts"] else "ok"
    return res
