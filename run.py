import json

import numpy as np
import pandas as pd

from src.analysis import baseline, placebo, sensitivity, windows, ARMS
from src.data import acquire, validate, ROOT, SOURCE, START, END, COOL
from src.plots import balance_figures, effect_figures


def main():
    df = validate(pd.read_csv(acquire()))
    pre, diagnostics = baseline(df)
    pairs, primary, extended = windows(df)
    omissions, influence = sensitivity(pairs, primary)
    for period, totals in [("pre", diagnostics["totals"]), ("experiment", primary)]:
        arms = df[df.period == period].groupby("assignment")[["response", "cost"]].sum()
        np.testing.assert_allclose(
            [totals[k] for k in ARMS], arms.to_numpy().T.ravel(), rtol=1e-12
        )
    out = ROOT / "outputs"
    figures = out / "figures"
    balance_figures(df, pre, figures)
    effect_figures(primary, extended, omissions, figures)
    cols = [
        "baseline_imbalance",
        "daily_correlation",
        "largest_member_share",
        "treatment_daily_mean",
        "control_daily_mean",
        "diagnostic_flags",
    ]
    pairs.join(pre[cols]).join(omissions).to_csv(out / "pair_results.csv")
    quality = {
        "rows": len(df),
        "markets": df.geo.nunique(),
        "pairs": df.pair.nunique(),
        "frequency": "daily",
        "first": str(df.date.min().date()),
        "last": str(df.date.max().date()),
        "days": df.date.nunique(),
        "missing_by_column": df.isna().sum().to_dict(),
        "duplicate_geo_dates": int(df.duplicated(["geo", "date"]).sum()),
        "rows_by_period": df.period.value_counts().to_dict(),
        "negative_values": (df[["response", "cost"]] < 0).sum().to_dict(),
        "ranges": df[["response", "cost"]].agg(["min", "median", "max"]).to_dict(),
        "cost_by_period_and_arm": df.groupby(["assignment", "period"])
        .cost.sum()
        .unstack()
        .to_dict(),
    }
    summary = {
        "source": SOURCE,
        "analysis": {
            "method": "untrimmed paired ratio of sums",
            "seed": 42,
            "replications": 10000,
            "confidence": 0.95,
            "resampling_unit": "geographic pair",
            "interval": "percentile",
            "test_start": str(START.date()),
            "test_end": str(END.date()),
            "cooldown_end": str(COOL.date()),
            "plan": "analysis-plan.md",
        },
        "quality": quality,
        "baseline": diagnostics,
        "placebo": placebo(df, START),
        "primary": primary,
        "test_plus_cooldown": extended,
        "cooldown_added_response": extended["incremental_response"]
        - primary["incremental_response"],
        "cooldown_added_spend": extended["incremental_spend"]
        - primary["incremental_spend"],
        "sensitivity": influence,
        "descriptive_treatment_response_per_spend": primary["treatment_response"]
        / primary["treatment_spend"]
        if primary["treatment_spend"]
        else None,
        "limitations": [
            "Response valuation and margin unverified",
            "Allocation implementation and spillovers unverified",
            "Percentile intervals assume independent representative pairs",
            "Flags do not alter membership",
        ],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{len(pairs)} pairs | incremental response {primary['incremental_response']:,.1f} | incremental spend {primary['incremental_spend']:,.1f}"
    )
    print(
        "Response per incremental spend:",
        primary["response_per_spend"],
        "| 95% interval:",
        primary["intervals"]["response_per_spend"],
    )
    print(
        "Cooldown-inclusive estimate:",
        extended["response_per_spend"],
        "| unstable omissions:",
        influence["unstable"],
    )


if __name__ == "__main__":
    main()
