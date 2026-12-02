"""Print a drift report: compare a CURRENT dataset against the REFERENCE (training) data.

    python scripts/drift_report.py --reference data/telco_churn.csv --current data/churn_production_stream.csv --week 11
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churnguard.monitoring import drift_report, summarize_drift  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--current", required=True)
    p.add_argument("--week", type=int, default=None, help="only use rows with this value in a 'week' column")
    a = p.parse_args(argv)

    ref, cur = pd.read_csv(a.reference), pd.read_csv(a.current)
    if a.week is not None:
        cur = cur[cur["week"] == a.week]
    report = drift_report(ref, cur)
    print(report.round(3).to_string())
    summary = summarize_drift(report)
    print("\n", summary)
    return 1 if summary["needs_attention"] else 0       # non-zero exit code = "alarm" (handy for schedulers)


if __name__ == "__main__":
    sys.exit(main())
