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


def contrasts(values):
    treatment, control, spend, holdout_spend = np.moveaxis(values, -1, 0)
    return (
        (treatment - control).sum(axis=-1),
        (spend - holdout_spend).sum(axis=-1),
        control.sum(axis=-1),
    )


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
    y, x, c = contrasts(values)
    ratio = divide(y, x, abs(values[:, 2:]).sum()).item()
    lift = divide(100 * y, c, abs(values[:, 1]).sum()).item()
    return {
        **dict(zip(ARMS, totals)),
        "incremental_response": y,
        "incremental_spend": x,
        "lift_percent": lift if np.isfinite(lift) else None,
        "response_per_spend": ratio if np.isfinite(ratio) else None,
    }


def ratio_inference(numerator, denominator, scale, point, point_denom):
    tolerance = 1e-8 * np.maximum(1, scale)
    ratios = divide(numerator, denominator, scale)
    near = abs(denominator) <= tolerance
    nonfinite = ~np.isfinite(ratios)
    opposite = np.sign(denominator) * np.sign(point_denom) < 0
    extreme = np.isfinite(ratios) & (abs(ratios) > 10 * max(1, abs(point or 0)))
    crosses = bool(
        np.percentile(denominator - tolerance, 2.5) <= 0
        and np.percentile(denominator + tolerance, 97.5) >= 0
    )
    stable = point is not None and not crosses and not nonfinite.any()
    flags = {
        "zero": denominator == 0,
        "near_zero_including_zero": near,
        "opposite_sign": opposite,
        "nonfinite_ratio": nonfinite,
        "extreme_ratio": extreme,
        "any_problem": near | opposite | nonfinite | extreme,
    }
    return (interval(ratios) if stable else None), {
        "stable": bool(stable),
        "denominator_interval_meets_zero_band": crosses,
        "draws_span_zero": bool(denominator.min() <= 0 <= denominator.max()),
        "counts": {k: int(v.sum()) for k, v in flags.items()},
        "proportions": {k: float(v.mean()) for k, v in flags.items()},
    }


def inference(p):
    result = estimate(p)
    values = p[ARMS].to_numpy(float)
    indices = bootstrap_indices(len(p))
    samples = values[indices]
    y, x, c = contrasts(samples)
    ratio_ci, ratio_diag = ratio_inference(
        y,
        x,
        abs(samples[:, :, 2:]).sum(axis=(1, 2)),
        result["response_per_spend"],
        result["incremental_spend"],
    )
    lift_ci, lift_diag = ratio_inference(
        100 * y,
        c,
        abs(samples[:, :, 1]).sum(axis=1),
        result["lift_percent"],
        result["control_response"],
    )
    return {
        **result,
        "intervals": {
            "incremental_response": interval(y),
            "incremental_spend": interval(x),
            "lift_percent": lift_ci,
            "response_per_spend": ratio_ci,
        },
        "ratio_diagnostics": ratio_diag,
        "lift_diagnostics": lift_diag,
    }


def windows(df):
    experiment = df.period.eq("experiment")
    primary = paired(df[experiment])
    extended = paired(df[experiment | df.period.eq("cooldown")])
    return primary, inference(primary), inference(extended)


def sensitivity(p, primary):
    rows = []
    full = primary["response_per_spend"]
    for pair in p.index:
        r = inference(p.drop(index=pair))
        ratio = r["response_per_spend"]
        shift = None if ratio is None or full is None else ratio - full
        stable = r["ratio_diagnostics"]["stable"]
        rows.append(
            {
                "pair": pair,
                "leave_one_out_estimate": ratio,
                "influence": shift,
                "remaining_incremental_response": r["incremental_response"],
                "remaining_incremental_spend": r["incremental_spend"],
                "sign_reversal": shift is not None and full * ratio < 0,
                "unstable": not stable,
                "stability_changed": stable != primary["ratio_diagnostics"]["stable"],
            }
        )
    frame = pd.DataFrame(rows).set_index("pair")
    ratios = frame.leave_one_out_estimate.dropna().astype(float)
    shifts = frame.influence.dropna().astype(float).abs().nlargest(3)
    return frame, {
        "pairs_evaluated": len(frame),
        "defined_estimates": len(ratios),
        "minimum": ratios.min() if len(ratios) else None,
        "maximum": ratios.max() if len(ratios) else None,
        "median": ratios.median() if len(ratios) else None,
        "largest_absolute_shift": shifts.max() if len(shifts) else None,
        "most_influential_pairs": list(map(int, shifts.index)),
        "sign_reversals": int(frame.sign_reversal.sum()),
        "unstable": int(frame.unstable.sum()),
    }
