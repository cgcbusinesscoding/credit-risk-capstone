# Profit-Driven Credit Scoring for Consumer Loans

**Author:** Carlos García Civera · IE Master in Finance, section AG2 · *AI for Finance* capstone (Type A, free application)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cgcbusinesscoding/credit-risk-capstone/blob/main/credit_risk_profit.ipynb)

> **Headline:** on 20,169 out-of-time Lending Club loans (Jul 2011 - May 2012), an XGBoost expected-profit
> approval rule earns **$35,040 per $1M lent versus $30,335 for approving everyone (+15.5%)** at a 4% funding
> cost, with the same AUC (~0.66) as a logistic regression. The gain comes from the economic decision rule, not
> from better ranking, and it grows with the cost of funds.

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
checks SHA-256 checksums. A full run takes about 80 seconds on a 4-core machine. All seeds are fixed and two
consecutive runs give identical results.

`credit_risk_profit.py` is the same notebook in jupytext "percent" format, which is easier to diff and review.

## Outputs

| folder | contents |
|---|---|
| `figures/` | `fig1` default rate by cohort, `fig2` PD calibration, `fig3` profit curves, `fig4` SHAP beeswarm, `fig5` Shapley and permutation importance, `fig6` funding-cost sensitivity, `fig7` cohort robustness, `fig8` partial dependence, `fig9` SHAP waterfall for a declined applicant |
| `results/` | `main_results_test.csv` (main table), `pd_model_comparison.csv`, `walk_forward_cv_tuning.csv`, `vif_logistic.csv`, `feature_importance.csv`, `bootstrap_uplift.csv`, `funding_cost_sensitivity.csv`, `cohort_robustness.csv`, `split_summary.csv`, `lookahead_audit.csv`, `headline.json` |

## Design

* **Data:** 40,940 Lending Club 36-month loans issued Jun 2007 to May 2012. All had matured by the June 2015
  snapshot, so every outcome and cash flow is known and there is no bias from loans still running.
* **Realised profit per loan:** payments + recoveries - collection fees - 1% servicing fee - principal - funding
  cost (4% a year in the base case) charged on the outstanding balance.
* **Features:** origination-time only. Every excluded column and the reason is in `results/lookahead_audit.csv`.
* **PD models:** regularised logistic regression, random forest, XGBoost with monotonic constraints, and an MLP.
  Hyper-parameters are tuned by walk-forward (expanding-window) cross-validation inside the training period,
  using log-loss, with early stopping for XGBoost.
* **Return models:** regressors for the return if repaid and if defaulted. Expected return =
  (1 - PD) x R_paid + PD x R_default, which links to EL = PD x LGD x EAD.
* **Split:** by origination date. Train Jun 2007 to Dec 2010, validation Jan to Jun 2011 (thresholds tuned
  here), test Jul 2011 to May 2012 (20,169 loans, scored once).

## Main result (test period, 4% funding cost)

| strategy | approval rate | profit per $1M lent | profit per $1M of applications | annualised excess return |
|---|---|---|---|---|
| Approve all | 100.0% | $30,335 | $30,335 | 2.58% |
| Logistic regression, PD < 0.5 | 99.9% | $30,521 | $30,492 | 2.60% |
| XGBoost, course rule +1/-5 (PD < 1/6) | 87.2% | $32,241 | $27,403 | 2.74% |
| XGBoost, profit-tuned PD cut-off | 96.7% | $32,437 | $31,117 | 2.76% |
| **XGBoost expected-profit rule** | **91.8%** | **$35,040** | **$32,010** | **2.98%** |

The expected-profit rule earns about $4,700 more **per $1M lent** than approving everyone ($35,040 vs $30,335,
+15.5%). Measured as value added, it creates **$1,675 more total profit per $1M of applications than approving
everyone** ($32,010 vs $30,335; this uplift is always against approve-all, not against the logistic regression).
The bootstrap 95% interval for that uplift is +$356 to +$3,229 (mean $1,716), and 99.1% of draws are positive.
Against the profit-tuned XGBoost PD cut-off the uplift is smaller ($892 per $1M of applications) and its interval
includes zero. The advantage grows with the cost of funds: at 6% the rule earns $14.0k
per $1M of applications against $6.8k for approve-all, and at 8% it stays profitable (+$4.1k) while approve-all
loses $16.7k. All PD models have a test AUC of about 0.66. The value comes from the economic decision rule, not
from better ranking.

`AUDIT_NOTES.md` maps each methodological choice to the course sessions.

## Use of generative AI

Claude (Anthropic) was used as a coding and writing assistant. The author reviewed and is responsible for all
code, results and interpretation.

## Limitations

The data cover accepted loans only, so there is no reject inference. The cash-flow model is an approximation
(trapezoid balance, fixed charge-off lag). The sample covers one US lender over one credit cycle. See Section 11
of the notebook.

## License

MIT, see `LICENSE`. The Lending Club data are not redistributed here; the notebook downloads them from a public mirror.
