import pandas as pd
import pytest
from src.analysis import baseline, paired


def test_pair_orientation_and_baseline_scope():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2020-01-01"] * 2 + ["2020-01-02"] * 2 + ["2020-11-05"]
            ),
            "geo": [2, 1, 2, 1, 1],
            "pair": [1] * 5,
            "assignment": [2, 1, 2, 1, 1],
            "response": [10, 20, 12, 24, 1000],
            "cost": [5, 4, 5, 4, 500],
            "period": ["pre"] * 4 + ["experiment"],
        }
    )
    p, summary = baseline(df)
    assert p.loc[1, "incremental_response"] == 22
    assert p.loc[1, "incremental_spend"] == -2
    assert p.loc[1, "daily_correlation"] == pytest.approx(1)
    assert p.loc[1, "baseline_imbalance"] == pytest.approx(2 / 3)
    assert "imbalance" in p.loc[1, "diagnostic_flags"]
    assert summary["totals"]["treatment_response"] == 44
    assert paired(df).loc[1, "control_geo"] == 2


def test_placebo_only_uses_last_four_pretest_weeks():
    from src.analysis import placebo
    from src.data import START

    df = pd.DataFrame(
        [
            (d, g, 1, g, v * g, 0, period)
            for d, v, period in [
                ("2020-10-06", 999, "pre"),
                ("2020-10-07", 8, "pre"),
                ("2020-11-03", 4, "pre"),
                ("2020-11-04", 999, "experiment"),
            ]
            for g in (1, 2)
        ],
        columns=["date", "geo", "pair", "assignment", "response", "cost", "period"],
    )
    df.date = pd.to_datetime(df.date)
    result = placebo(df, START)
    assert result["difference"] == -12
    assert result["interval"] == [-12, -12]
