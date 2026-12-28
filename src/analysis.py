import numpy as np
import pandas as pd


def paired(rows):
    totals = rows.groupby(["pair", "assignment"]).agg(
        geo=("geo", "first"), response=("response", "sum"), spend=("cost", "sum")
    )
    t = totals.xs(1, level="assignment").add_prefix("treatment_")
    c = totals.xs(2, level="assignment").add_prefix("control_")
    result = t.join(c, validate="one_to_one")
    for name in ("response", "spend"):
        result["incremental_" + name] = (
            result["treatment_" + name] - result["control_" + name]
        )
    return result


def baseline(df):
    pre = df.loc[df.period == "pre"]
    pairs = paired(pre)
    for arm in ("treatment", "control"):
        pairs[arm + "_daily_mean"] = pairs[arm + "_response"] / pre.date.nunique()
    pair_mean = (pairs.treatment_response + pairs.control_response) / 2
    pairs["baseline_imbalance"] = pairs.incremental_response / pair_mean.replace(
        0, np.nan
    )
    wide = pre.pivot(index="date", columns=["assignment", "pair"], values="response")
    pairs["daily_correlation"] = wide[1].corrwith(wide[2])
    pairs["largest_member_share"] = (
        pairs[["treatment_response", "control_response"]].max(axis=1)
        / pair_mean.sum()
        / 2
    )
    pairs["diagnostic_flags"] = [
        "|".join(
            flag
            for test, flag in [
                (pd.isna(b) or abs(b) > 0.25, "imbalance"),
                (pd.isna(r) or r < 0.5, "weak_correlation"),
                (s > 0.05, "large_market"),
            ]
            if test
        )
        for b, r, s in zip(
            pairs.baseline_imbalance,
            pairs.daily_correlation,
            pairs.largest_member_share,
        )
    ]
    daily = pre.groupby(["date", "assignment"]).response.sum().unstack()
    sizes = pre.groupby("geo").response.sum()
    return pairs, {
        "days": len(daily),
        "markets_by_assignment": pre.groupby("assignment").geo.nunique().to_dict(),
        "totals": pairs[
            [
                "treatment_response",
                "control_response",
                "treatment_spend",
                "control_spend",
            ]
        ]
        .sum()
        .to_dict(),
        "daily_arm_correlation": daily[1].corr(daily[2]),
        "flagged_pairs": int(pairs.diagnostic_flags.ne("").sum()),
        "market_response_quantiles": sizes.quantile([0, 0.25, 0.5, 0.75, 1]).to_dict(),
        "largest_market_share": sizes.max() / sizes.sum(),
        "mean_daily_response_by_weekday": daily.groupby(daily.index.day_name())
        .mean()
        .to_dict(),
        "monthly_mean_daily_response": daily.groupby(daily.index.strftime("%Y-%m"))
        .mean()
        .to_dict(),
    }


def bootstrap_indices(n, replications=10000):
    return np.random.default_rng(42).integers(n, size=(replications, n))


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def placebo(df, start):
    rows = df.loc[(df.period == "pre") & df.date.ge(start - pd.Timedelta(days=28))]
    p = paired(rows)
    draws = p.incremental_response.to_numpy()[bootstrap_indices(len(p))].sum(axis=1)
    return {
        "start": str(rows.date.min().date()),
        "end": str(rows.date.max().date()),
        "treatment_response": p.treatment_response.sum(),
        "control_response": p.control_response.sum(),
        "difference": p.incremental_response.sum(),
        "interval": interval(draws),
        "lift_percent": 100 * p.incremental_response.sum() / p.control_response.sum()
        if p.control_response.sum()
        else None,
    }


ARMS = ["treatment_response", "control_response", "treatment_spend", "control_spend"]


def contrasts(totals):
    t, c, s, k = totals.T
    return t - c, s - k, c


def divide(numerator, denominator, scale):
    tolerance = 1e-8 * np.maximum(1, scale)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(denominator, np.nan, dtype=float),
        where=abs(denominator) > tolerance,
    )


def estimate(p):
    values = p[ARMS].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite arm totals for at least one pair")
    totals = values.sum(axis=0)
    y, x, c = contrasts(totals)
    ratio = divide(y, x, abs(values[:, 2:]).sum()).item()
    lift = divide(100 * y, c, abs(values[:, 1]).sum()).item()
    return {
        **dict(zip(ARMS, totals)),
        "incremental_response": y,
        "incremental_spend": x,
        "lift_percent": lift if np.isfinite(lift) else None,
        "response_per_spend": ratio if np.isfinite(ratio) else None,
    }
