# Design notes

Main design decisions of the notebook, with the *AI for Finance* course sessions whose methods they use.

| decision | method (course session) | reason |
|---|---|---|
| Sample of 36-month loans issued Jun 2007 - May 2012, all matured by the Jun 2015 snapshot | data engineering | every loan has a known outcome and cash flow; no censoring bias |
| Origination-time features only, with a column-by-column exclusion list (`results/lookahead_audit.csv`) | look-ahead bias and leakage (S2, S5) | a lender only knows these at approval |
| Split by origination date: train, validation, test | time-aware validation (S2, S5) | credit conditions drift across vintages |
| Hyper-parameters tuned by walk-forward CV inside the training period, scored by log-loss | expanding-window validation (S2, S5); proper scoring | the decision rule needs calibrated probabilities |
| XGBoost with shallow trees, small learning rate, subsampling, early stopping and monotonic constraints | gradient boosting (S3) | constraints match credit policy and cost no AUC here |
| Logistic regression (ridge/lasso), random forest and MLP as alternative PD models | S2, S3, S6 | benchmark the boosted model against simpler and deeper ones |
| No re-balancing of the 12% default class | class imbalance (S6) | re-balancing distorts probabilities; the profit function handles the asymmetry |
| Calibration checks (ECE, reliability diagram, isotonic map for the forest) | calibration (S3) | expected profit uses PD as a probability |
| Expected return = (1 - PD) x R_paid + PD x R_default, threshold tuned on validation | decision layer | maximise profit, not AUC; links to EL = PD x LGD x EAD |
| Analytic return benchmark (linear in the rate, constant loss) | linear models (S2) | tests whether the ML return models add value |
| Loan and vintage bootstrap at every funding cost | resampling | the vintage bootstrap keeps the macro shock common to a cohort |
| Shapley values, permutation importance, partial dependence, per-applicant waterfall | interpretation (S3) | explain the model globally and for one declined applicant |
| Cohort backtest with expanding, information-consistent and frozen windows | walk-forward and embargo (S2, S5) | bounds the label-horizon look-ahead and shows drift |

Methods of the course not used, and why, are listed in Section 12 of the notebook.
