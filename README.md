# Profit-Driven Credit Scoring for Consumer Loans

**Author:** Carlos García Civera · IE Master in Finance, section AG2 · *AI for Finance* capstone (Type A, free application)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cgcbusinesscoding/credit-risk-capstone/blob/main/credit_risk_profit.ipynb)

> **Headline:** on 20,169 out-of-time Lending Club loans (Jul 2011 - May 2012) and a 4% funding cost, an
> expected-profit approval rule built on an XGBoost probability of default adds **$1,675 of profit per $1M of
> applications over approving everyone (0.17% of the application volume)**, which is **+15.5% profit per $1M
> lent** ($35,040 vs $30,335). The gain is significant under a bootstrap by vintage and grows with the cost of
> funds. A simpler version of the same rule, with return linear in the interest rate and a constant loss, does at
> least as well: the value comes from the economic decision criterion, not from model complexity.

The model's approval rule maximises **expected portfolio
profit in dollars** given an explicit funding cost, rather than AUC. It is evaluated out-of-time on real
Lending Club loans with realised cash flows.

## How to run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace credit_risk_profit.ipynb
```

On Google Colab, click the badge above and choose *Runtime > Run all*. The notebook downloads the data
itself (about 143 MB, no account needed) from H2O.ai's public mirror of the original Lending Club files and
checks SHA-256 checksums. A full run takes one to two minutes on a laptop CPU; the time of the last run is in `results/headline.json`. All seeds are fixed and two
consecutive runs give identical results.

`credit_risk_profit.py` is the same notebook in jupytext "percent" format, which is easier to diff and review.

## Outputs

| folder | contents |
|---|---|
| `figures/` | `fig1` default rate by cohort, `fig2` PD calibration, `fig3` profit curves, `fig4` SHAP beeswarm, `fig5` Shapley and permutation importance, `fig6` funding-cost sensitivity, `fig7` cohort robustness, `fig8` partial dependence, `fig9` SHAP waterfall for a declined applicant |
| `results/` | `main_results_test.csv` (main table), `bootstrap_uplift.csv`, `bootstrap_by_funding_cost.csv`, `error_analysis.csv`, `pd_model_comparison.csv`, `walk_forward_cv_tuning.csv`, `vif_logistic.csv`, `feature_importance.csv`, `funding_cost_sensitivity.csv`, `cohort_robustness.csv`, `split_summary.csv`, `lookahead_audit.csv`, `headline.json` |

`DESIGN_NOTES.md` lists the main design decisions and the course methods they use. `AUDIT_NOTES.md` keeps the
original course-alignment audit of the first version, with a note on what was later superseded.

## Design

* **Data:** 40,940 Lending Club 36-month loans issued Jun 2007 to May 2012. All had matured by the June 2015
  snapshot, so every outcome and cash flow is known and there is no bias from loans still running.
* **Realised profit per loan:** payments + recoveries - collection fees - 1% servicing fee - principal - funding
  cost (4% a year in the base case) charged on the outstanding balance.
* **Features:** origination-time only. Every excluded column and the reason is in `results/lookahead_audit.csv`.
* **PD models:** regularised logistic regression, random forest, XGBoost with monotonic constraints, and an MLP.
  Hyper-parameters are tuned by walk-forward (expanding-window) cross-validation inside the training period,
  using log-loss, with early stopping for XGBoost.
* **Return models:** XGBoost regressors for the return if repaid and if defaulted, and, as a benchmark, an analytic
  version (return linear in the interest rate, constant loss). Expected return = (1 - PD) x R_paid + PD x R_default,
  which links to EL = PD x LGD x EAD.
* **Split:** by origination date. Train Jun 2007 to Dec 2010, validation Jan to Jun 2011 (thresholds tuned
  here), test Jul 2011 to May 2012 (20,169 loans, scored once).

## Main results (test period)

At a 4% funding cost (`results/main_results_test.csv`):

| strategy | approval rate | profit per $1M lent | profit per $1M of applications | annualised excess return |
|---|---|---|---|---|
| Approve all | 100.0% | $30,335 | $30,335 | 2.58% |
| Logistic regression, PD < 0.5 | 99.9% | $30,521 | $30,492 | 2.60% |
| XGBoost, course rule +1/-5 (PD < 1/6) | 87.2% | $32,241 | $27,403 | 2.74% |
| XGBoost, profit-tuned PD cut-off | 96.7% | $32,437 | $31,117 | 2.76% |
| XGBoost expected-profit rule | 91.8% | $35,040 | $32,010 | 2.98% |
| Analytic expected-profit rule (XGBoost PD, return linear in rate, constant loss) | 86.3% | $37,996 | $33,241 | 3.24% |

Both magnitudes, always together. Against approving everyone, the XGBoost expected-profit rule adds $1,675 per
$1M of applications (0.17% of the application volume) and earns +15.5% more per $1M lent. The analytic rule adds
$2,907 per $1M of applications (0.29% of volume) and +25.3% per $1M lent.

Uplift of the XGBoost expected-profit rule, per $1M of applications, with 95% bootstrap intervals by vintage
(resampling whole monthly cohorts; `results/bootstrap_by_funding_cost.csv`, which also has the loan bootstrap):

| funding cost | vs approve all | vs profit-tuned PD cut-off | vs analytic rule |
|---|---|---|---|
| 0% | +$168 [-$56, +$368] | -$456 [-$1,217, +$267] | -$253 [-$584, +$108] |
| 2% | +$683 [-$531, +$2,077] | -$197 [-$1,448, +$1,111] | +$176 [-$1,032, +$1,541] |
| 4% | +$1,675 [+$489, +$3,036] | +$892 [-$435, +$2,087] | -$1,232 [-$2,094, -$349] |
| 6% | +$7,171 [+$6,130, +$8,509] | +$5,870 [+$4,259, +$7,359] | -$87 [-$970, +$908] |
| 8% | +$20,796 [+$18,310, +$23,120] | +$4,197 [+$2,890, +$5,393] | -$1,260 [-$2,065, -$487] |

Reading: the decision rule beats approve-all from 4% up and beats the best PD-only cut-off when funding is
expensive (6% and 8%; at 8% that cut-off approves only 0.7% of applications). The XGBoost return models never
beat the analytic formula. All PD models have a test AUC of about 0.66, only 0.034 above Lending Club's own
sub-grade.

## Use of generative AI

Claude (Anthropic) was used as a coding and writing assistant. The author reviewed and is responsible for all
code, results and interpretation.

## Limitations

The data cover accepted loans only, so there is no reject inference. The cash-flow model is an approximation
(trapezoid balance, fixed charge-off lag). The sample covers one US lender over one credit cycle. See Section 11
of the notebook.

## License

MIT, see `LICENSE`. The Lending Club data are not redistributed here; the notebook downloads them from a public mirror.
