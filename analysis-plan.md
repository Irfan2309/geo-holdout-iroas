# Analysis plan frozen before outcome estimation

The notebook sets the primary window to November 4 through December 1, 2020. Its cooldown ends December 16. The guide codes treatment as 1 and control as 2. All boundaries are inclusive. Retain later records for coverage checks only. Use the full pretest for diagnostics and the last 28 pretest days for a duration- and weekday-matched placebo. This diagnostic differs from the notebook's design-evaluation window.

Keep every supplied pair. Require complete, unique daily geo records, stable integer identifiers and assignments, one market per arm per pair, finite outcomes and costs, and verified source bytes. Stop on invalid data. Report extremes and negatives without trimming or imputation. Do not refit matches, adjust for baseline or choose a window after reviewing results.

Sum treatment minus control within each pair for both response and spend. Sum those differences across pairs. Divide the response contrast by the spend contrast for response per incremental spend, and by control response for lift. Use observed treatment response divided by treatment spend as the descriptive comparison. The example does not establish response units or a margin.

Resample 57 whole paired vectors with replacement 10,000 times using NumPy default_rng(42). Use the 2.5th and 97.5th percentiles for totals, lift and ratio. For the placebo bootstrap the paired response difference on the same basis. This approximates variation among independent exchangeable pairs. Shared shocks, pairing selected from historical data and few large markets limit coverage. This is neither a randomization test nor Google's robust Trimmed Match procedure.

Treat a spend contrast as numerically negligible within 1e-8 times the greater of one and total absolute arm spend. Withhold the ratio interval if the spending interval intersects that tolerance band or any sampled denominator is negligible or ratio nonfinite. Report opposite-sign draws even when rare. Flag finite ratio magnitudes above ten times max(1, absolute point ratio) descriptively. Diagnose negative contrasts separately. Use equivalent safeguards for the control response denominator of lift.

Report pretest arm totals, pair means, correlations, market size and response concentration. Flag symmetric absolute pair imbalance above 25% of the pair mean, daily response correlation below 0.5 or undefined, or a market above 5% of total pretest response. These descriptive thresholds have no effect on inclusion. Inspect weekday patterns and pretest trends.

Sensitivity windows add all cooldown response AND spend. Omit each pair once, repeat the ratio and denominator checks, record changes from primary, rank by absolute change and flag reversals. Compare both windows without attributing the difference uniquely to delayed effects.

A causal interpretation depends on as-if random allocation within pairs, comparable counterfactual trends, a meaningful spend contrast, and negligible spillovers or shared-budget interference. The guide describes the intended randomized design. The CSV alone does not verify assignment execution. Treat the results as an example experiment. Require response valuation and contribution margin before making a monetary scaling decision.

[Reference notebook](https://github.com/google/trimmed_match/blob/0be855234ee3a589eaddc8b945e2a0d924ad8791/trimmed_match/notebook/post_analysis_colab_for_trimmed_match.ipynb) · [Post-analysis guide](https://github.com/google/trimmed_match/blob/0be855234ee3a589eaddc8b945e2a0d924ad8791/trimmed_match/g3doc/Trimmed_Match_post_analysis_colab_guide.md)
