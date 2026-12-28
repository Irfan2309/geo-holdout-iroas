# Geographic advertising incrementality

**Does the measured return justify more advertising spend?** Across 57 matched geographic pairs in Google's example experiment, the treatment group spent 190,620 more units and generated an estimated 42,485 additional response units. The estimate was **0.223 response units per incremental spend unit**, with a 95% interval of **−0.063 to 0.487**. Hold the budget pending a more precise test with a valued outcome.

![Incremental response intervals span zero in both windows while the incremental spending interval stays positive](outputs/figures/incremental-effects.png)

- The four-week test produced **0.053% relative response lift**. Its interval includes a small loss.
- Omitting each pair in turn kept the estimated return positive, from **0.153 to 0.273**.
- Including cooldown reduced the return to **0.109**. Neither arm recorded cooldown spend.
- The pretest placebo yielded **7,406** additional response units, with an interval spanning zero.

[Executive decision report](report.md) · [Prespecified analysis plan](analysis-plan.md)

## Design and evidence

The CSV contains 41,496 daily records for 114 markets from January 1 through December 29, 2020. Each supplied pair contains one treatment market (1) and one control market (2). Dates are inclusive. The pretest ends November 3, the test runs November 4–December 1 and cooldown runs December 2–16. Later observations enter coverage checks only. The complete panel has zero duplicate market-days, missing values or negative outcomes and costs. Validation preserves the original values and pairings.

The guide describes randomization within pairs. The file records assignments but provides no allocation audit or cross-market exposure measurements. The notebook gives examples of possible response units. A financial unit for this series is unverified. Google provides the example in its Apache-2.0 repository. The original CSV downloads on demand and is checked against its pinned size and SHA-256 digest before each use. This repository’s MIT license covers the independent analysis. [Google dataset](https://github.com/google/trimmed_match/blob/0be855234ee3a589eaddc8b945e2a0d924ad8791/trimmed_match/example_datasets/example_data_for_post_analysis.csv) · [Source metadata](source.json) · [Upstream license](https://github.com/google/trimmed_match/blob/0be855234ee3a589eaddc8b945e2a0d924ad8791/LICENSE)

## Were the markets comparable?

Over 308 pretest days, treatment and control response totaled 918.884 million and 918.873 million units. Both groups recorded 1,077,938 spend units. Daily response totals tracked closely (correlation 0.998), with a broad decline in both groups and similar weekday patterns. Market sizes varied substantially. The largest market contributed 2.91% of combined pretest response.

![Daily treatment and control response with intervention and cooldown shading](outputs/figures/daily-response.png)

We checked each pair for a response difference above 25% of its mean size, a missing or sub-0.5 daily correlation, or a member contributing above 5% of all historical response. No pair crossed a threshold. For October 7–November 3, the placebo difference had a 95% interval of −47,125 to 57,560. Baseline differences of that order could matter given the size of the test estimate. No baseline adjustment or sample exclusions were applied. [Pretest scatterplot](outputs/figures/baseline-scatter.png) · [Pair imbalances](outputs/figures/baseline-imbalance.png)

## Estimate and uncertainty

Within each pair, subtract control response from treatment response to obtain Yᵢ and subtract control spend from treatment spend to obtain Xᵢ. The return is ΣYᵢ / ΣXᵢ. Lift is 100 × ΣYᵢ / total control response. Aggregating before division preserves each market’s contribution to the total and avoids dividing by small individual spend differences.

| Test-window measure | Estimate | 95% paired bootstrap interval |
|---|---:|---:|
| Incremental response | 42,485 | −11,445 to 100,904 |
| Incremental spend | 190,620 | 161,037 to 221,744 |
| Relative lift | 0.0526% | −0.0150% to 0.1143% |
| Response per incremental spend | 0.223 | −0.063 to 0.487 |

Each of 10,000 bootstrap draws samples whole pairs with replacement, preserving treatment, control and spend together. Percentile intervals approximate variation across comparable independent pairs. The spend interval stayed above zero, with zero problematic ratio draws. Near-zero denominators or nonfinite draws suppress the ratio interval under the frozen rule. See the plan for exact tolerances.

This untrimmed estimator makes the total response and spend differences auditable. Large heterogeneous markets can dominate it. Google's published Trimmed Match estimator uses a robust procedure with different inference. Shared budget constraints, geographic spillovers, unrelated local shocks and the limited number of independent pairs can weaken causal interpretation.

## Sensitivity and commercial meaning

Across 57 omissions, the median estimate was 0.224. Pair 62 moved it the most, by 0.070. No omission reversed the sign or destabilized the denominator. Extending both spend and response through cooldown reduced cumulative incremental response to 20,857 and widened the return interval to −0.212 through 0.412. The change alone cannot identify delayed advertising effects. [Leave-one-pair-out results](outputs/figures/pair-influence.png)

Treatment's total response divided by spend was 424.28. Total response includes underlying demand visible in the control group. Platform attribution would require data about which events received credit. The file supplies neither attribution nor margins. A follow-up should compare current spend against the proposed increase, define a contribution-based hurdle and power the design for that hurdle.

## Reproduce in PowerShell

```powershell
git clone https://github.com/Irfan2309/geo-holdout-iroas.git
cd geo-holdout-iroas
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
```

The first run needs internet access. Subsequent runs validate the cached original. Figures render headlessly. The seed is 42.

| Path | Contents |
|---|---|
| `run.py` | Full analysis, reconciliation and exports |
| `src/data.py` | Pinned download, validation and period boundaries |
| `src/analysis.py` | Diagnostics, paired contrasts, bootstrap and sensitivities |
| `src/plots.py` | Figure generation |
| `tests/` | Synthetic validation, estimator, stability and edge cases |
| `data/raw/` | Locally cached source |
| `outputs/` | Generated summary.json, pair_results.csv and figures |
| `report.md` | Budget decision and next experiment |

## Technical references

[Google post-analysis guide](https://github.com/google/trimmed_match/blob/0be855234ee3a589eaddc8b945e2a0d924ad8791/trimmed_match/g3doc/Trimmed_Match_post_analysis_colab_guide.md) · [Reference notebook](https://github.com/google/trimmed_match/blob/0be855234ee3a589eaddc8b945e2a0d924ad8791/trimmed_match/notebook/post_analysis_colab_for_trimmed_match.ipynb) · [Chen and Au, Annals of Applied Statistics](https://research.google/pubs/robust-causal-inference-for-incremental-return-on-ad-spend-with-randomized-paired-geo-experiments/) · [Independent Trimmed Match replication](https://mlsynth.readthedocs.io/en/latest/replications/pangeo_trimmed_match_estimator.html)


## Reproduction check

A fresh Windows clone using Python 3.12.10 installed the pinned requirements, retrieved the checksum-verified CSV and passed all 28 tests. Its summary JSON, pair results CSV and five PNGs matched the cached run byte for byte. The synthetic tests include mixed-sign spend differences, zero and near-zero denominators, and a small pair effect alongside a large balanced market.

