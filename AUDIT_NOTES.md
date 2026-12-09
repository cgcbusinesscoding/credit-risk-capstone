# Course-alignment audit (AI for Finance, Sessions 1-10)

> **History note.** This file is the course-alignment audit written at the first commit (97cb9a2). It is kept
> unchanged below so the evolution of the work stays visible. Later changes are in the commit history and in
> `DESIGN_NOTES.md`. One figure here was superseded: the 0.682 vs 0.662 AUC comparison used different test sets.
> The like-for-like comparison (shuffled 5-fold vs walk-forward CV on the same training period) is 0.685 vs 0.666
> (`auc_kfold_train_period` and `auc_walk_forward_train_period` in `results/headline.json`).

## Changes made, with the course reference for each

| change | course reference | why |
|---|---|---|
| Walk-forward (expanding-window) CV inside the training period for hyper-parameter tuning, selected by log-loss | S2 validation strategies, S5 walk-forward, S3 validation protocol | the rubric asks for tuning and time-series CV; before this, hyper-parameters were fixed by hand |
| XGBoost: early stopping in each fold, shallow trees, small learning rate | S1 and S3 boosting safety checks | number of trees set by the data, not by hand |
| Monotonic constraints on XGBoost (constrained vs unconstrained reported) | S3 monotonic constraints | the course recommends them for credit committees; here they cost no AUC |
| Random forest and MLP added as PD models | S3 ("RF for stability"), S6 (MLP for credit default) | full model comparison; MLP is clearly worse, reported honestly |
| ECE, Brier and log-loss per model; isotonic recalibration of the random forest | S3 calibration | the decision rule consumes probabilities |
| Confusion matrix at the 0.5 cut-off (accuracy 87.8%, recall 0.2%) | S2 and S6 ("accuracy can be misleading") | shows why the 0.5 benchmark is useless |
| VIF table for the logistic model | S2 multicollinearity | int_rate, sub_grade, installment and loan_amnt are near-duplicates; ridge/lasso is the remedy |
| Course profit rule +1/-5 (approve if PD < 1/6) as a benchmark | S3 model comparison slide | our rule generalises it to loan-specific payoffs and beats it |
| Financial metrics: annualised excess return on capital, vintage Sharpe-type ratio, worst vintage | Rubric criterion 3 | the rubric asks for Sharpe- and drawdown-type metrics |
| Permutation importance (held out) next to SHAP; partial dependence; SHAP waterfall of a declined applicant | S3 interpretation (permutation over impurity; PDP; Shapley for adverse-action notices) | interpretability criterion |
| Paired bootstrap of the AUC difference XGBoost vs logistic | S5 (forecast comparison) | the difference is not significant: CI [-0.004, +0.004] |
| Markdown on the label-horizon look-ahead (purge/embargo) | S2 purge and embargo, S5 leakage | honest statement of what the out-of-time split guarantees |
| EL = PD x LGD x EAD link | credit-risk standard (Basel/IFRS 9) | connects the formula to regulatory language |
| Section 12: course methods considered and not used (unsupervised, time series, CNN/RNN, RL, GenAI) | guidelines section 1 | justifies scope instead of adding methods for show |

## Points to defend in the manuscript and the presentation

* Session 3 says random k-fold is adequate for loans. We use time order because our sample spans the crisis and the
  recovery (default rates from 21% to 9%), and Section 9.1 shows that a random split inflates AUC (0.682 vs 0.662).
* AUC is the same (about 0.66) for logistic, RF and XGBoost, as Session 3 predicts for additive loan features. The
  contribution is the economic decision rule, not the classifier.
