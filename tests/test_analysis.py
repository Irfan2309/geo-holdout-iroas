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


@pytest.mark.parametrize(
    "t,c,s,k,effect,ratio",
    [
        ([110, 210], [100, 200], [10, 30], [5, 25], 20, 2),
        ([90, 190], [100, 200], [10, 30], [5, 25], -20, -2),
        ([100, 200], [100, 200], [10, 30], [5, 25], 0, 0),
        ([110, 210], [100, 200], [10, 10], [10, 10], 20, None),
        ([110, 210], [100, 200], [10, 10.00000001], [10, 10], 20, None),
        ([5, 130], [10, 100], [2, 12], [4, 0], 25, 2.5),
    ],
)
def test_hand_calculated_ratio_of_sums(t, c, s, k, effect, ratio):
    from src.analysis import ARMS, estimate

    p = pd.DataFrame(dict(zip(ARMS, [t, c, s, k])))
    result = estimate(p)
    assert result["incremental_response"] == effect
    assert result["response_per_spend"] == ratio
    assert result["lift_percent"] == pytest.approx(100 * effect / sum(c))
    p = p.astype(float)
    p.iloc[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        estimate(p)


def test_bootstrap_preserves_pairs_and_repeats():
    from src.analysis import ARMS, inference

    p = pd.DataFrame([[20, 10, 6, 1], [90, 50, 25, 5]], columns=ARMS)
    a = inference(p)
    assert a == inference(p)
    assert a["intervals"]["response_per_spend"] == [2, 2]
    assert a["intervals"]["incremental_response"] == [20, 80]
    assert a["ratio_diagnostics"]["counts"]["any_problem"] == 0


def test_denominator_crossings_withhold_ratio_interval():
    from src.analysis import ARMS, inference

    p = pd.DataFrame([[20, 10, 4, 1], [30, 10, 1, 3]], columns=ARMS)
    r = inference(p)
    assert r["response_per_spend"] == 30
    assert r["intervals"]["response_per_spend"] is None
    assert r["ratio_diagnostics"]["counts"]["opposite_sign"] > 0
    assert r["ratio_diagnostics"]["draws_span_zero"]


def test_extended_window_includes_both_cooldown_arms_and_spend():
    from src.analysis import windows

    df = pd.DataFrame(
        [
            (g, 1, g, p, g * y, g * x)
            for p, y, x in [
                ("pre", 99, 99),
                ("experiment", 10, 2),
                ("cooldown", 5, 3),
                ("after", 999, 999),
            ]
            for g in [1, 2]
        ],
        columns=["geo", "pair", "assignment", "period", "response", "cost"],
    )
    _, test, extended = windows(df)
    assert test["incremental_response"] == -10
    assert test["incremental_spend"] == -2
    assert extended["incremental_response"] == -15
    assert extended["incremental_spend"] == -5


def test_omissions_record_undefined_ratios_and_preserve_sample():
    from src.analysis import ARMS, inference, sensitivity

    p = pd.DataFrame([[20, 10, 4, 1], [30, 10, 2, 2]], columns=ARMS, index=[17, 42])
    frame, s = sensitivity(p, inference(p))
    assert list(frame.index) == [17, 42]
    assert pd.isna(frame.loc[17, "leave_one_out_estimate"])
    assert frame.loc[42, "leave_one_out_estimate"] == pytest.approx(10 / 3)
    assert s["unstable"] == 1 and s["pairs_evaluated"] == 2
    assert len(p) == 2


def test_small_pair_difference_survives_large_balanced_market():
    from src.analysis import ARMS, inference

    p = pd.DataFrame([[1e18, 1e18, 1, 0], [2, 1, 1, 0]], columns=ARMS)
    assert inference(p)["incremental_response"] == 1


def test_ratio_diagnostics_count_unusable_draws_without_filtering():
    import numpy as np
    from src.analysis import ratio_inference

    denominators = np.array([0, 1e-12, -2, 1, 1], dtype=float)
    ci, diag = ratio_inference(
        np.array([1, 2, 3, 4, 100]), denominators, np.ones(5), 1, 1
    )
    assert ci is None
    assert diag["counts"] == {
        "zero": 1,
        "near_zero_including_zero": 2,
        "nonfinite_ratio": 2,
        "opposite_sign": 1,
        "extreme_ratio": 1,
        "any_problem": 4,
    }
    assert diag["proportions"]["any_problem"] == 0.8
