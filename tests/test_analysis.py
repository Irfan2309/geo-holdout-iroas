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
