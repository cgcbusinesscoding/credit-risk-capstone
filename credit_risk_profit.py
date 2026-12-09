# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Profit-Driven Credit Scoring for Consumer Loans
# **AI for Finance - Capstone (Type A: free application)**  
# Carlos García Civera · IE Master in Finance, section AG2
#
# Most credit-scoring work optimises a statistical metric (AUC, accuracy). A lender, however, is paid in
# money, not in AUC. This notebook builds a consumer-credit model whose **decision rule maximises expected
# portfolio profit in dollars**, given an explicit annual funding cost, and evaluates it out-of-time on real
# Lending Club loans with realised cash flows.
#
# **Pipeline**
# 1. Download the original Lending Club loan files (2007-2013 vintages) from a public mirror, no login needed.
# 2. Keep only 36-month loans that had fully matured by the data snapshot (June 2015), so every loan has a
#    known final outcome and a realised cash flow. No survivorship from still-open loans.
# 3. Build **origination-time features only** (explicit look-ahead audit).
# 4. Compute the **realised profit** of each loan for an investor: payments received + recoveries
#    - collection fees - servicing fee - principal - funding cost on the outstanding balance.
# 5. Model three components: probability of default (PD), return if the loan is repaid, and return if it
#    defaults (loss severity). Combine them into an **expected return per loan**.
# 6. Approve a loan when its expected return exceeds a threshold tuned on a validation period; compare with
#    benchmarks (approve all, a naive grade rule, logistic regression with a 0.5 cut-off, PD-only cut-offs).
# 7. Robustness: out-of-time validation by origination cohort, model degradation across the macro cycle,
#    funding-cost sensitivity, bootstrap confidence intervals, and SHAP explanations.
#
# **Reproducibility.** Every number in the manuscript is produced by this notebook. Seeds are fixed and the data
# files are verified by SHA-256. Results were generated with numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1,
# xgboost 3.4.1, shap 0.54.1, matplotlib 3.11.2 (`requirements.txt`). The notebook also runs unchanged on older
# stacks (tested with pandas 2.2 / xgboost 2.1); there, tree-model figures can differ in the second or third
# significant digit because XGBoost's training algorithm changed between versions. For bit-identical numbers on
# Colab, run `pip install xgboost==3.4.1 shap==0.54.1` and restart the runtime first. Running the notebook top to
# bottom in a fresh session (Colab or local) reproduces all figures in `figures/` and tables in `results/`.

# %%
# Google Colab already ships numpy, pandas, scikit-learn, xgboost, shap and matplotlib.
# Elsewhere: install the pinned versions in requirements.txt.

import os, json, hashlib, warnings, urllib.request, time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
T_START = time.time()
SEED = 42
np.random.seed(SEED)

DATA_DIR, FIG_DIR, RES_DIR = "data", "figures", "results"
for d in (DATA_DIR, FIG_DIR, RES_DIR):
    os.makedirs(d, exist_ok=True)

print("numpy", np.__version__, "| pandas", pd.__version__, "| sklearn", sklearn.__version__,
      "| xgboost", xgb.__version__, "| shap", shap.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 0. Economic assumptions
# All monetary results are in **US dollars** (Lending Club is a US lender). The two economic parameters are
# explicit and are varied in the sensitivity analysis (Section 8).
#
# * `FUNDING_COST`: annual cost of the capital the investor uses to fund loans, charged on the outstanding
#   principal for as long as the loan is alive.
# * `SERVICING_FEE`: Lending Club charged investors a 1% fee on every payment received.

# %%
FUNDING_COST = 0.04      # 4% per year (base case)
SERVICING_FEE = 0.01     # 1% of borrower payments
CHARGEOFF_LAG_M = 5      # months between last payment and charge-off (LC charged off at ~150 days past due)

# Plot style (consistent palette, colour-blind validated categorical order)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "grey": "#8c8c8c"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
                     "lines.linewidth": 2})

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 1. Data
# Lending Club stopped hosting its public loan files in 2019. The original `LoanStats3a.csv` (2007-2011) and
# `LoanStats3b.csv` (2012-2013) files are mirrored in H2O.ai's public test-data bucket on Amazon S3 and can be
# downloaded without an account. SHA-256 checksums guarantee that every run uses identical bytes.

# %%
BASE_URL = "https://s3.amazonaws.com/h2o-public-test-data/bigdata/laptop/lending-club/"
FILES = {
    "LoanStats3a.csv": "608d95dae59afc3638fb41222e8d32a0ddbbd8fee56b1fcb74898b4fbb9f057f",
    "LoanStats3b.csv": "02f3dffe9b3c4fa25d1702063c3c3093d6062ce6efea1c367d2bfc9a8198307e",
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

for fname, digest in FILES.items():
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print("downloading", fname, "...")
        urllib.request.urlretrieve(BASE_URL + fname, path)
    assert sha256(path) == digest, f"checksum mismatch for {fname}"
    print(fname, "OK", f"{os.path.getsize(path)/1e6:.1f} MB")

raw = pd.concat([pd.read_csv(os.path.join(DATA_DIR, f), low_memory=False) for f in FILES], ignore_index=True)
raw = raw[pd.to_numeric(raw["id"], errors="coerce").notna()].copy()   # drop footer/summary rows
print("raw loans:", f"{len(raw):,}", "| columns:", raw.shape[1])

# %% [markdown]
# ### 1.1 Sample definition (avoiding outcome-censoring bias)
# The files are a snapshot taken in June 2015 (latest `last_pymnt_d`). A loan issued in 2013 that is still
# "Current" has an unknown outcome; keeping only its resolved peers would over-represent early defaults and
# early prepayments. We therefore keep **36-month loans issued up to May 2012**, which had all reached maturity
# by the snapshot, and whose final status is *Fully Paid* or *Charged Off*. Loans flagged
# "Does not meet the credit policy" are excluded, because they were approved under an older policy that no
# longer applied.

# %%
def to_month(s):
    return pd.to_datetime(s, format="%b-%Y", errors="coerce")

raw["issue_dt"] = to_month(raw["issue_d"])
print("snapshot (latest payment date):", to_month(raw["last_pymnt_d"]).max().date())

df = raw[(raw["term"].str.strip() == "36 months")
         & (raw["issue_dt"] <= "2012-05-01")
         & (raw["loan_status"].isin(["Fully Paid", "Charged Off"]))].copy()
df["default"] = (df["loan_status"] == "Charged Off").astype(int)
df = df.sort_values("issue_dt").reset_index(drop=True)
print(f"analysis sample: {len(df):,} loans, {df.issue_dt.min():%b %Y} to {df.issue_dt.max():%b %Y}, "
      f"default rate {df.default.mean():.2%}, volume ${df.funded_amnt.sum()/1e6:,.1f}M")

# %% [markdown]
# ## 2. Realised profit per loan (the target the lender cares about)
# For each loan *i* with funded amount $F_i$:
#
# $$\text{Profit}_i = \underbrace{\text{TotalPaid}_i}_{\text{incl. recoveries}} - \text{CollectionFee}_i
#   - s\cdot(\text{Principal}_i+\text{Interest}_i) - F_i - c\cdot \text{ExposureYears}_i$$
#
# where *s* is the servicing fee and *c* the annual funding cost. `ExposureYears` approximates the integral of
# the outstanding balance over the life of the loan with a trapezoid: the balance starts at $F_i$ and ends at 0
# (repaid) or at the written-off principal (default). The life of the loan runs from issue to the last payment
# (plus the charge-off lag for defaults). These quantities are **only used as targets and for evaluation, never
# as model inputs**: they are known only after the loan ends.

# %%
def months_between(a, b):
    return (b.dt.year - a.dt.year) * 12 + (b.dt.month - a.dt.month)

last_pay = to_month(df["last_pymnt_d"])
life_m = months_between(df["issue_dt"], last_pay).fillna(0).clip(lower=1)
life_m = np.where(df["default"] == 1, life_m + CHARGEOFF_LAG_M, life_m)
end_balance = np.where(df["default"] == 1, (df["funded_amnt"] - df["total_rec_prncp"]).clip(lower=0), 0.0)
df["life_months"] = np.minimum(life_m, 36 + CHARGEOFF_LAG_M)
df["exposure_years"] = df["life_months"] / 12 * (df["funded_amnt"] + end_balance) / 2
df["cash_in"] = (df["total_pymnt"] - df["collection_recovery_fee"]
                 - SERVICING_FEE * (df["total_rec_prncp"] + df["total_rec_int"]))

def realised_profit(frame, funding_cost):
    return frame["cash_in"] - frame["funded_amnt"] - funding_cost * frame["exposure_years"]

df["profit"] = realised_profit(df, FUNDING_COST)
df["ret"] = df["profit"] / df["funded_amnt"]            # return on funded amount (over the loan's life)
df["severity"] = 1 - df["cash_in"] / df["funded_amnt"]   # cash loss severity, defaults only

print(df.groupby("default")[["ret", "severity", "life_months"]].mean().round(3))
print(f"\nPortfolio realised profit if every loan had been approved: ${df.profit.sum()/1e6:,.2f}M "
      f"on ${df.funded_amnt.sum()/1e6:,.1f}M lent  ->  ${df.profit.sum()/df.funded_amnt.sum()*1e6:,.0f} per $1M lent")

# %% [markdown]
# ## 3. Origination-time features and look-ahead audit
# Only information available **when the loan is approved** is used. The table below documents every column
# that is excluded and why. Note that `int_rate` and `grade` are Lending Club's own pricing at origination;
# they are legitimate inputs (known at approval) and act as a strong prior.

# %%
LOOKAHEAD_EXCLUDED = {
    "loan_status": "the outcome itself",
    "total_pymnt / total_pymnt_inv / total_rec_prncp / total_rec_int / total_rec_late_fee": "cash received after origination",
    "recoveries / collection_recovery_fee": "post-default recovery",
    "out_prncp / out_prncp_inv": "balance at snapshot date",
    "last_pymnt_d / last_pymnt_amnt / next_pymnt_d": "payment history",
    "last_credit_pull_d": "credit bureau pull after origination",
    "collections_12_mths_ex_med / mths_since_last_major_derog": "refreshed after origination in LC files",
    "funded_amnt_inv": "investor funding completes after listing",
    "pymnt_plan": "hardship plan set after origination",
    "id / member_id / url / desc / title / emp_title / zip_code / addr_state": "identifiers, free text or geography (fairness)",
}
pd.DataFrame({"excluded column(s)": list(LOOKAHEAD_EXCLUDED), "reason": list(LOOKAHEAD_EXCLUDED.values())}) \
  .to_csv(os.path.join(RES_DIR, "lookahead_audit.csv"), index=False)

def pct(s):
    return pd.to_numeric(s.astype(str).str.replace("%", "").str.strip(), errors="coerce")

def build_features(d):
    X = pd.DataFrame(index=d.index)
    X["loan_amnt"] = d["loan_amnt"].astype(float)
    X["int_rate"] = pct(d["int_rate"])
    X["installment"] = d["installment"].astype(float)
    X["sub_grade_num"] = d["sub_grade"].map(lambda g: (ord(g[0]) - 65) * 5 + int(g[1]) if isinstance(g, str) else np.nan)
    el = d["emp_length"].astype(str).str.replace("10+", "10", regex=False).str.replace("< 1", "0", regex=False)
    X["emp_length"] = pd.to_numeric(el.str.extract(r"(\d+)")[0], errors="coerce")
    X["log_annual_inc"] = np.log1p(d["annual_inc"].astype(float))
    X["loan_to_income"] = d["loan_amnt"] / d["annual_inc"].replace(0, np.nan)
    X["pti"] = d["installment"] * 12 / d["annual_inc"].replace(0, np.nan)   # payment-to-income
    X["dti"] = d["dti"].astype(float)
    X["delinq_2yrs"] = d["delinq_2yrs"].astype(float)
    X["inq_last_6mths"] = d["inq_last_6mths"].astype(float)
    X["open_acc"] = d["open_acc"].astype(float)
    X["total_acc"] = d["total_acc"].astype(float)
    X["pub_rec"] = d["pub_rec"].astype(float)
    X["log_revol_bal"] = np.log1p(d["revol_bal"].astype(float))
    X["revol_util"] = pct(d["revol_util"])
    X["ever_delinq"] = d["mths_since_last_delinq"].notna().astype(float)
    X["mths_since_last_delinq"] = d["mths_since_last_delinq"].astype(float)
    X["ever_public_record"] = d["mths_since_last_record"].notna().astype(float)
    ecl = to_month(d["earliest_cr_line"])
    ecl = ecl.where(ecl <= d["issue_dt"], ecl - pd.DateOffset(years=100))  # 2-digit-year safety
    X["credit_hist_years"] = months_between(ecl, d["issue_dt"]) / 12
    for col, cats in {"home_ownership": ["RENT", "MORTGAGE", "OWN"],
                      "verification_status": ["Not Verified", "Verified", "Source Verified"],
                      "purpose": ["debt_consolidation", "credit_card", "home_improvement", "small_business",
                                  "major_purchase", "car", "other"]}.items():
        for c_ in cats:
            X[f"{col}={c_}"] = (d[col] == c_).astype(float)
    return X

X_all = build_features(df)
FEATURES = list(X_all.columns)
print(len(FEATURES), "features:", FEATURES)
X_all.describe().T[["mean", "min", "max"]].round(2).head(22)

# %% [markdown]
# ## 4. Out-of-time split
# A random split would leak information from the future (the model would learn 2012 credit conditions to score
# 2011 loans). We split strictly by **origination date**:
#
# | set | issued | use |
# |---|---|---|
# | train | Jun 2007 - Dec 2010 | tune hyper-parameters (walk-forward CV inside this period) and fit all models |
# | validation | Jan 2011 - Jun 2011 | choose the approval thresholds (and the isotonic map in Section 5.1) |
# | test | Jul 2011 - May 2012 | report results, touched once |
#
# **What this split does and does not guarantee (purging and embargo, Sessions 2 and 5).** Features are free of
# look-ahead, and no test loan's information enters training. But a credit label takes up to 41 months to be
# observed: a loan issued in December 2010 is only known to be repaid in late 2013. So this design answers *"does a
# model trained on earlier vintages generalise to a new vintage?"*; it is not a literal replay of what a lender in
# 2011 could have known. A full embargo of 41 months (36-month term plus the charge-off lag) would leave only the
# loans issued up to February 2008 to score July 2011; the cell below counts them. That is too few, crisis-era loans
# to train on. Instead, Section 9.2 bounds the effect from both sides with an information-consistent window and a
# frozen model.

# %%
LABEL_HORIZON_M = 36 + CHARGEOFF_LAG_M
embargo_cutoff = pd.Timestamp("2011-07-01") - pd.DateOffset(months=LABEL_HORIZON_M)
n_embargo = int((df["issue_dt"] <= embargo_cutoff).sum())
print(f"loans with a known outcome by Jul 2011 under a {LABEL_HORIZON_M}-month embargo "
      f"(issued up to {embargo_cutoff:%b %Y}): {n_embargo:,}")
split = np.where(df["issue_dt"] <= "2010-12-01", "train",
                 np.where(df["issue_dt"] <= "2011-06-01", "valid", "test"))
df["split"] = split
summary = df.groupby("split").agg(loans=("id", "size"), first=("issue_dt", "min"), last=("issue_dt", "max"),
                                  default_rate=("default", "mean"), volume_musd=("funded_amnt", lambda s: s.sum() / 1e6),
                                  ret_per_1m=("profit", "sum")).loc[["train", "valid", "test"]]
summary["ret_per_1m"] = summary["ret_per_1m"] / (summary["volume_musd"])
summary.to_csv(os.path.join(RES_DIR, "split_summary.csv"))
summary.round(3)

# %%
tr, va, te = (df["split"] == s for s in ("train", "valid", "test"))
X_tr, X_va, X_te = X_all[tr], X_all[va], X_all[te]
y_tr, y_va, y_te = df.loc[tr, "default"], df.loc[va, "default"], df.loc[te, "default"]

# %% [markdown]
# ### 4.1 Default rate by origination cohort
# The sample starts in the 2007-2009 financial crisis, when default rates were highest, and runs through the
# recovery. This is the macro variation the robustness section exploits.

# %%
coh = df.groupby(df["issue_dt"].dt.to_period("Q")).agg(n=("id", "size"), dr=("default", "mean"),
                                                         ret=("profit", "sum"), vol=("funded_amnt", "sum"))
coh = coh[coh["n"] >= 100]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
x = coh.index.to_timestamp()
ax.plot(x, coh["dr"] * 100, color=C["blue"], marker="o", ms=4)
for name, lo, hi in [("train", "2007-06-01", "2010-12-31"), ("valid", "2011-01-01", "2011-06-30"), ("test", "2011-07-01", "2012-05-31")]:
    ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color={"train": "#f2f2f2", "valid": "#e3eefb", "test": "#fde8dc"}[name], zorder=0)
    ax.text(pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) / 2, coh["dr"].max() * 100 * 1.02, name,
            ha="center", va="bottom", color="#666666", fontsize=9)
ax.set_ylabel("default rate (%)"); ax.set_title("Default rate of 36-month loans by origination quarter")
ax.set_ylim(0, coh["dr"].max() * 100 * 1.12)
savefig(fig, "fig1_default_rate_by_cohort.png")

# %% [markdown]
# ## 5. Models
# ### 5.1 Probability of default (PD): candidate models and hyper-parameter tuning
# Four classifiers from the course are compared as PD models:
#
# * **Logistic regression** (Session 2) - the industry-standard scorecard model and our transparent baseline.
#   Regularised (ridge = L2 or lasso = L1), with median imputation and standardisation.
# * **Random forest** (bagged trees) - "RF for stability".
# * **XGBoost** (gradient-boosted trees, Session 3) - "GBM for accuracy"; safety checks: subsample, small learning
#   rate, shallow trees, L2 penalty, and the number of trees set by **early stopping** on each validation fold.
#   Following Session 3, the main XGBoost model carries **monotonic constraints** that a credit committee would
#   expect (risk rises with the interest rate, sub-grade, DTI, payment-to-income, loan-to-income, utilisation,
#   recent inquiries, delinquencies and public records, and falls with income). An unconstrained XGBoost is kept for
#   comparison, to measure what the constraints cost.
# * **Multilayer perceptron** (Session 6) - a feed-forward neural network, which the course lists for credit
#   default prediction; regularised with weight decay (`alpha`) and early stopping.
#
# **Tuning by walk-forward (expanding-window) cross-validation.** A shuffled K-fold would mix vintages and leak
# future credit conditions into training. Hyper-parameters are therefore chosen with three expanding-window folds
# *inside the training period only* (validate on 2009H2, 2010H1, 2010H2, each time training on all earlier loans),
# so the validation period (2011H1) stays untouched for the approval threshold and the test period is used once.
# Session 3 notes that random k-fold is adequate for loans; that holds when vintages are homogeneous. Our sample
# spans the 2008 crisis and the recovery (default rates from 21% to 9%, Fig. 1), so loans behave as *dated*
# observations and the folds must respect time order (Section 9.1 quantifies the difference). For the same reason
# the random forest's out-of-bag estimate, which resamples rows at random, is not used for model selection.
# The selection criterion is the **log-loss** (cross-entropy), a proper scoring rule: unlike AUC it rewards
# *calibrated* probabilities, which the expected-profit rule needs (Section 5.3). For XGBoost, early stopping uses
# the same fold that is scored, which makes its CV log-loss slightly optimistic; this affects the choice between
# XGBoost settings only, never the test period.
#
# **Class imbalance.** About 11-12% of loans default. We deliberately do *not* re-balance (no SMOTE, no class
# weights): re-balancing distorts predicted probabilities, and the decision rule consumes probabilities, not
# labels. The economic asymmetry between a missed default and a rejected good borrower is handled explicitly by
# the profit function instead.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss
from itertools import product

t0 = time.time()
CV_FOLDS = [("2009-07-01", "2010-01-01"), ("2010-01-01", "2010-07-01"), ("2010-07-01", "2011-01-01")]

def walk_forward_cv(make_model, X, frame):
    """Expanding-window CV inside the training period: fit on loans issued before `lo`, score [lo, hi)."""
    ll, auc = [], []
    for lo, hi in CV_FOLDS:
        fit_m = (frame["issue_dt"] < lo).values
        val_m = ((frame["issue_dt"] >= lo) & (frame["issue_dt"] < hi)).values
        m = make_model().fit(X[fit_m], frame["default"].values[fit_m])
        p = m.predict_proba(X[val_m])[:, 1]
        ll.append(log_loss(frame["default"].values[val_m], p)); auc.append(roc_auc_score(frame["default"].values[val_m], p))
    return np.mean(ll), np.mean(auc)

df_tr = df.loc[tr]
grids = {
    "Logistic": [dict(penalty=p, C=c) for p, c in product(["l2", "l1"], [0.01, 0.1, 1.0])],
    "Random forest": [dict(min_samples_leaf=l, max_features=f) for l, f in product([25, 100], [0.33, "sqrt"])],
    "XGBoost": [dict(max_depth=d, min_child_weight=w) for d, w in product([2, 3, 4], [20, 50])],
    "XGBoost (unconstrained)": [dict(max_depth=d, min_child_weight=w) for d, w in product([2, 3, 4], [20, 50])],
    "MLP": [dict(hidden_layer_sizes=h, alpha=a) for h, a in product([(32,), (32, 16)], [1e-3, 1e-2, 1e-1])],
}
XGB_BASE = dict(learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, eval_metric="logloss",
                random_state=SEED, n_jobs=4, tree_method="hist")
MONOTONE = {"int_rate": 1, "sub_grade_num": 1, "dti": 1, "pti": 1, "loan_to_income": 1, "revol_util": 1,
            "inq_last_6mths": 1, "delinq_2yrs": 1, "pub_rec": 1, "ever_public_record": 1, "log_annual_inc": -1}
MONO_TUPLE = "(" + ",".join(str(MONOTONE.get(f, 0)) for f in FEATURES) + ")"

def xgb_walk_forward_cv(params, X, frame):
    """Walk-forward CV for XGBoost with early stopping on each fold; returns log-loss, AUC and mean best #trees."""
    ll, auc, iters = [], [], []
    for lo, hi in CV_FOLDS:
        fit_m = (frame["issue_dt"] < lo).values
        val_m = ((frame["issue_dt"] >= lo) & (frame["issue_dt"] < hi)).values
        m = xgb.XGBClassifier(**XGB_BASE, **params, n_estimators=3000, early_stopping_rounds=100)
        m.fit(X[fit_m], frame["default"].values[fit_m], eval_set=[(X[val_m], frame["default"].values[val_m])], verbose=False)
        p = m.predict_proba(X[val_m])[:, 1]
        ll.append(log_loss(frame["default"].values[val_m], p)); auc.append(roc_auc_score(frame["default"].values[val_m], p))
        iters.append(m.best_iteration + 1)
    return np.mean(ll), np.mean(auc), int(np.mean(iters))
builders = {
    "Logistic": lambda p: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                        LogisticRegression(solver="liblinear", max_iter=2000, **p)),
    "Random forest": lambda p: make_pipeline(SimpleImputer(strategy="median"),
                                             RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4, **p)),
    "XGBoost": lambda p: xgb.XGBClassifier(**XGB_BASE, **p, monotone_constraints=MONO_TUPLE),
    "XGBoost (unconstrained)": lambda p: xgb.XGBClassifier(**XGB_BASE, **p),
    "MLP": lambda p: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   MLPClassifier(early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
                                                 learning_rate_init=1e-3, max_iter=300, random_state=SEED, **p)),
}
cv_rows, best_params = [], {}
for name, grid in grids.items():
    for p in grid:
        if name.startswith("XGBoost"):
            pp = dict(p, monotone_constraints=MONO_TUPLE) if name == "XGBoost" else dict(p)
            ll, auc, n_trees = xgb_walk_forward_cv(pp, X_tr, df_tr)
            p["n_estimators"] = n_trees          # number of trees chosen by early stopping
        else:
            ll, auc = walk_forward_cv(lambda: builders[name](p), X_tr, df_tr)
        cv_rows.append({"model": name, "params": str(p), "cv_logloss": ll, "cv_auc": auc})
    sub = [r for r in cv_rows if r["model"] == name]
    best = min(sub, key=lambda r: r["cv_logloss"])
    best_params[name] = grid[[str(p) for p in grid].index(best["params"])]
    print(f"{name:14s} best {best['params']:60s} CV log-loss {best['cv_logloss']:.4f}  CV AUC {best['cv_auc']:.4f}")
cv_table = pd.DataFrame(cv_rows)
cv_table.to_csv(os.path.join(RES_DIR, "walk_forward_cv_tuning.csv"), index=False)

# Refit each tuned model on the full training period
pd_models = {name: builders[name](best_params[name]).fit(X_tr, y_tr) for name in grids}
logit, xgb_pd = pd_models["Logistic"], pd_models["XGBoost"]
XGB_PARAMS = {**XGB_BASE, **best_params["XGBoost"], "monotone_constraints": MONO_TUPLE}
BEST_ROUNDS = XGB_PARAMS["n_estimators"]
print(f"tuning + refit time: {time.time() - t0:.0f} s")

# %%
def ece(y, p, bins=10):
    """Expected calibration error (Session 3): weighted mean |observed - predicted| over quantile bins."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d_ = pd.DataFrame({"y": np.asarray(y), "p": p, "q": q}).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((d_["n"] * (d_["y"] - d_["p"]).abs()).sum() / d_["n"].sum())

pd_scores, rows = {}, []
for name, m in pd_models.items():
    pd_scores[name] = {s: m.predict_proba(X)[:, 1] for s, X in [("valid", X_va), ("test", X_te)]}
    pt = pd_scores[name]["test"]
    rows.append({"model": name, "auc_valid": roc_auc_score(y_va, pd_scores[name]["valid"]),
                 "auc_test": roc_auc_score(y_te, pt), "gini_test": 2 * roc_auc_score(y_te, pt) - 1,
                 "logloss_test": log_loss(y_te, pt), "brier_test": brier_score_loss(y_te, pt), "ece_test": ece(y_te, pt),
                 "mean_pd_test": pt.mean(), "observed_dr_test": y_te.mean()})
sg = X_te["sub_grade_num"].values
rows.append({"model": "LC sub-grade only (rank)", "auc_valid": roc_auc_score(y_va, X_va["sub_grade_num"]),
             "auc_test": roc_auc_score(y_te, sg), "gini_test": 2 * roc_auc_score(y_te, sg) - 1})
# Isotonic recalibration of the random forest (Session 3): fitted on the validation period, applied to test.
from sklearn.isotonic import IsotonicRegression
iso = IsotonicRegression(out_of_bounds="clip").fit(pd_scores["Random forest"]["valid"], y_va)
rf_iso = iso.predict(pd_scores["Random forest"]["test"])
rows.append({"model": "Random forest + isotonic", "auc_test": roc_auc_score(y_te, rf_iso),
             "gini_test": 2 * roc_auc_score(y_te, rf_iso) - 1, "logloss_test": log_loss(y_te, np.clip(rf_iso, 1e-6, 1 - 1e-6)),
             "brier_test": brier_score_loss(y_te, rf_iso), "ece_test": ece(y_te, rf_iso), "mean_pd_test": rf_iso.mean(),
             "observed_dr_test": y_te.mean()})
pd_table = pd.DataFrame(rows).set_index("model")
pd_table.to_csv(os.path.join(RES_DIR, "pd_model_comparison.csv"))
pd_table.round(4)

# %% [markdown]
# **Reading the comparison.** Logistic regression, random forest and XGBoost are within half an AUC point of each
# other (a paired bootstrap in Section 6.2 finds no significant difference between XGBoost and the logistic model).
# This matches Session 3: loan features act almost additively, which a logistic regression already captures. The
# MLP is clearly worse: with about 15,000 training loans and early stopping on a small random hold-out, a neural
# network has no advantage on a small tabular problem. The monotonic constraints cost nothing (constrained and
# unconstrained XGBoost are equal), so the constrained model is kept, as Session 3 recommends. The random forest
# is already well calibrated here, so isotonic recalibration does not help, and its step function even costs some
# AUC through ties. All models under-predict the test default rate (about 10% against 12.2%): credit quality worsened
# in 2012 (Fig. 1), a non-stationarity that no model trained on the past can foresee.
#
# The tree and linear models add about 7 Gini points over Lending Club's own sub-grade. The value of the project
# cannot come from a better AUC; it comes from turning probabilities into an **economic decision** (Section 6).
#
# **Accuracy is misleading here.** With a default rate near 12%, the textbook 0.5 cut-off classifies almost every
# applicant as "good": the confusion matrix below shows that logistic regression at 0.5 catches almost no defaults,
# yet its accuracy is about 88%.

# %%
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_te, (pd_scores["Logistic"]["test"] >= 0.5).astype(int))
print(pd.DataFrame(cm, index=["actual: repaid", "actual: default"], columns=["pred: repaid", "pred: default"]))
print(f"accuracy {np.trace(cm) / cm.sum():.3f} | defaults caught (recall) {cm[1, 1] / cm[1].sum():.3f}")

# %% [markdown]
# **Multicollinearity check for the logistic model (Session 2).** By construction, `loan_amnt`, `installment`,
# `loan_to_income` and `pti` (payment-to-income) are near-duplicates: the instalment is a function of amount and
# rate, and both ratios divide by the same income. The variance inflation factors below confirm it (the four
# largest); `int_rate` and `sub_grade_num` are also strongly correlated, since the rate is set from the sub-grade. The consequence is unstable individual coefficients, not worse
# predictions; the ridge/lasso penalty selected by cross-validation is the course remedy, and we interpret the
# logistic model through its predictions, not through single coefficients.

# %%
def vif_table(X):
    Z = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)
    Z = Z.loc[:, Z.std() > 0]
    Z = (Z - Z.mean()) / Z.std()
    out = {}
    for c_ in Z.columns:
        others = Z.drop(columns=c_)
        r2 = Ridge(alpha=1e-6).fit(others, Z[c_]).score(others, Z[c_])
        out[c_] = 1 / max(1 - r2, 1e-9)
    return pd.Series(out).sort_values(ascending=False)

num_cols = [c_ for c_ in FEATURES if "=" not in c_]
vif = vif_table(X_tr[num_cols])
vif.to_csv(os.path.join(RES_DIR, "vif_logistic.csv"), header=["VIF"])
vif.head(8).round(1)

# %% [markdown]
# ### 5.2 Return given repayment and loss severity given default
# Expected profit needs more than PD: a repaid loan earns a borrower-specific return (interest rate, and
# prepayment shortens the life), and a defaulted loan loses a borrower-specific share (timing of default,
# recoveries). Two regressors are trained on the **training period only**:
#
# * $R^{paid}(x)$: return on funded amount for loans that were repaid,
# * $R^{def}(x)$: return on funded amount for loans that defaulted (= minus loss severity, net of funding).
#
# $$\mathbb{E}[R \mid x] = (1-\widehat{PD}(x))\,\hat R^{paid}(x) + \widehat{PD}(x)\,\hat R^{def}(x)$$
#
# and the expected dollar profit of loan *i* is $F_i \cdot \mathbb{E}[R\mid x_i]$.
#
# **Link with the regulatory expected-loss formula.** Basel IRB and IFRS 9 write expected loss as
# $EL = PD \times LGD \times EAD$. Here $EAD = F_i$ (the loan is fully drawn at origination) and
# $-\hat R^{def}(x)$ plays the role of the LGD, measured in cash terms and including the funding cost of the
# months the loan performed before defaulting. The decomposition adds the term regulators leave out but a lender
# cannot: the margin earned on loans that repay, $(1-PD)\,R^{paid}$. Approving a loan is worthwhile when that margin
# exceeds the expected loss, not when PD is below an arbitrary 0.5.

# %%
REG_PARAMS = dict(n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=30, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=4, tree_method="hist")

def fit_return_models(funding_cost, kind="xgb"):
    """Fit return-if-repaid and return-if-default models on the training period."""
    r = realised_profit(df.loc[tr], funding_cost) / df.loc[tr, "funded_amnt"]
    models = {}
    for outcome in (0, 1):
        mask = (y_tr == outcome).values
        if kind == "xgb":
            m = xgb.XGBRegressor(**REG_PARAMS)
        else:
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
        m.fit(X_tr[mask], r[mask])
        models[outcome] = m
    return models

def expected_return(pd_hat, ret_models, X):
    return (1 - pd_hat) * ret_models[0].predict(X) + pd_hat * ret_models[1].predict(X)

ret_xgb = fit_return_models(FUNDING_COST, "xgb")
ret_lin = fit_return_models(FUNDING_COST, "linear")

for name, ms in [("XGBoost", ret_xgb), ("Linear", ret_lin)]:
    for outcome, lab in [(0, "repaid"), (1, "default")]:
        mask = (y_te == outcome).values
        pred = ms[outcome].predict(X_te[mask]); true = df.loc[te, "ret"].values[mask]
        print(f"{name:8s} return|{lab:8s} test MAE {np.mean(np.abs(pred-true)):.4f}  "
              f"corr {np.corrcoef(pred, true)[0,1]:.3f}  mean pred {pred.mean():+.3f}  mean true {true.mean():+.3f}")

# %% [markdown]
# ### 5.3 PD calibration
# Expected-profit decisions need **calibrated** probabilities, not only a good ranking. The reliability diagram
# compares predicted PD with observed default frequency on the test period.

# %%
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 0.5], [0, 0.5], color=C["grey"], lw=1, ls="--", label="perfect calibration")
for name, col in [("Logistic", C["orange"]), ("XGBoost", C["blue"])]:
    fp, mp = calibration_curve(y_te, pd_scores[name]["test"], n_bins=10, strategy="quantile")
    ax.plot(mp, fp, marker="o", ms=5, color=col, label=name)
ax.set_xlabel("mean predicted PD"); ax.set_ylabel("observed default rate")
ax.set_title("Calibration on the test period"); ax.legend(loc="upper left")
ax.set_xlim(0, 0.42); ax.set_ylim(0, 0.42)
savefig(fig, "fig2_calibration.png")

# %% [markdown]
# ## 6. Decision rules and benchmarks
# Each strategy approves a subset of test-period applications. Its value is the **realised** profit of the
# approved loans (actual cash flows, not model estimates). Thresholds are chosen on the validation period only.
#
# | strategy | approval rule |
# |---|---|
# | Approve all | every application |
# | Naive grade rule | approve the LC grades whose average realised return in the training period is positive |
# | Logistic, PD < 0.5 | the textbook classifier threshold |
# | Logistic, profit-tuned PD cut-off | PD below the cut-off that maximised validation profit |
# | XGBoost, profit-tuned PD cut-off | same, with XGBoost PD (also reported for random forest and MLP) |
# | XGBoost, course profit rule (+1/-5) | the Session 3 rule: +1 per repaid loan, -5 per default, so approve if PD < 1/6 |
# | Linear expected-profit rule | $\mathbb{E}[R]$ from logistic PD + ridge returns above a validation-tuned threshold |
# | Analytic expected-profit rule | $\mathbb{E}[R]$ from XGBoost PD, a return-if-repaid **linear in the interest rate** and a **constant** loss if default (no machine learning in the return part) |
# | **XGBoost expected-profit rule** | $\mathbb{E}[R]$ from XGBoost PD + XGBoost returns above a validation-tuned threshold |
# | XGBoost expected-profit rule, threshold 0 | the same rule without tuning: approve when the expected return is positive |

# %%
def portfolio_metrics(approve, frame, funding_cost):
    approve = np.asarray(approve, dtype=bool)
    p = realised_profit(frame, funding_cost).values
    F = frame["funded_amnt"].values
    lent = F[approve].sum()
    prof = p[approve].sum()
    ey = frame["exposure_years"].values
    out = {"approval_rate": approve.mean(), "loans_approved": int(approve.sum()), "volume_lent_musd": lent / 1e6,
           "default_rate_approved": frame["default"].values[approve].mean() if approve.any() else np.nan,
           "net_profit_musd": prof / 1e6, "profit_per_1m_lent": prof / lent * 1e6 if lent > 0 else 0.0,
           "profit_per_1m_applied": prof / F.sum() * 1e6,
           # annualised excess return on capital deployed (profit is already net of the funding cost)
           "ann_excess_return": prof / ey[approve].sum() if approve.any() else np.nan}
    # vintage-level risk: one return per monthly origination cohort, as a portfolio manager would see it
    if approve.any():
        v = pd.DataFrame({"m": frame["issue_dt"].values[approve], "p": p[approve], "ey": ey[approve]}).groupby("m").sum()
        vr = v["p"] / v["ey"]
        out.update({"vintage_sharpe": vr.mean() / vr.std(ddof=1), "worst_vintage_return": vr.min()})
    else:
        out.update({"vintage_sharpe": np.nan, "worst_vintage_return": np.nan})
    return out

def tune_threshold(score, frame, funding_cost, higher_is_better, grid):
    """Pick the cut-off on `score` that maximises realised total profit on `frame` (validation)."""
    p = realised_profit(frame, funding_cost).values
    best, best_t, curve = -np.inf, None, []
    for t in grid:
        appr = score >= t if higher_is_better else score <= t
        tot = p[appr].sum()
        curve.append(tot)
        if tot > best:
            best, best_t = tot, t
    return best_t, np.array(curve)

PD_GRID = np.round(np.arange(0.02, 0.60, 0.005), 3)
ER_GRID = np.round(np.arange(-0.15, 0.15, 0.0025), 4)

class AnalyticReturn:
    """No-ML return model: return if repaid is linear in the interest rate (OLS on training repaid loans);
    return if defaulted is a constant (training mean). Same interface as the fitted return models."""
    def __init__(self, funding_cost):
        r = realised_profit(df.loc[tr], funding_cost) / df.loc[tr, "funded_amnt"]
        rep_ = (y_tr == 0).values
        self.b, self.a = np.polyfit(X_tr["int_rate"].values[rep_], r.values[rep_], 1)
        self.loss = r.values[~rep_].mean()
    def paid(self, X):
        return self.a + self.b * X["int_rate"].values
    def __getitem__(self, outcome):
        obj = self
        class _M:
            def predict(self_, X):
                return obj.paid(X) if outcome == 0 else np.full(len(X), obj.loss)
        return _M()

def run_strategies(funding_cost, ret_models_xgb, ret_models_lin, verbose=True, return_decisions=False):
    fv, ft = df.loc[va], df.loc[te]
    res, thr, decisions = {}, {}, {}
    res["Approve all"] = portfolio_metrics(np.ones(te.sum(), bool), ft, funding_cost)
    # naive grade rule, learned on training period
    g_ret = (realised_profit(df.loc[tr], funding_cost).groupby(df.loc[tr, "grade"]).sum()
             / df.loc[tr].groupby("grade")["funded_amnt"].sum())
    good_grades = sorted(g_ret[g_ret > 0].index)
    thr["Naive grade rule"] = "grades " + ",".join(good_grades)
    res["Naive grade rule"] = portfolio_metrics(ft["grade"].isin(good_grades).values, ft, funding_cost)
    res["Logistic, PD < 0.5"] = portfolio_metrics(pd_scores["Logistic"]["test"] < 0.5, ft, funding_cost)
    thr["Logistic, PD < 0.5"] = 0.5
    res["XGBoost, course profit rule (+1/-5)"] = portfolio_metrics(pd_scores["XGBoost"]["test"] < 1 / 6, ft, funding_cost)
    thr["XGBoost, course profit rule (+1/-5)"] = round(1 / 6, 4)
    for name in ("Logistic", "Random forest", "MLP", "XGBoost"):
        t, _ = tune_threshold(pd_scores[name]["valid"], fv, funding_cost, False, PD_GRID)
        thr[f"{name}, profit-tuned PD cut-off"] = t
        res[f"{name}, profit-tuned PD cut-off"] = portfolio_metrics(pd_scores[name]["test"] <= t, ft, funding_cost)
    decisions["XGBoost, profit-tuned PD cut-off"] = pd_scores["XGBoost"]["test"] <= thr["XGBoost, profit-tuned PD cut-off"]
    analytic = AnalyticReturn(funding_cost)
    for name, pdn, rm in [("Analytic expected-profit rule (XGBoost PD)", "XGBoost", analytic),
                          ("Linear expected-profit rule", "Logistic", ret_models_lin),
                          ("XGBoost expected-profit rule", "XGBoost", ret_models_xgb)]:
        er_va = expected_return(pd_scores[pdn]["valid"], rm, X_va)
        er_te = expected_return(pd_scores[pdn]["test"], rm, X_te)
        t, _ = tune_threshold(er_va, fv, funding_cost, True, ER_GRID)
        thr[name] = t
        res[name] = portfolio_metrics(er_te >= t, ft, funding_cost)
        decisions[name] = er_te >= t
        if name == "XGBoost expected-profit rule":
            res[name + ", threshold 0 (untuned)"] = portfolio_metrics(er_te > 0, ft, funding_cost)
            thr[name + ", threshold 0 (untuned)"] = 0.0
    decisions["Approve all"] = np.ones(te.sum(), bool)
    decisions["Logistic, PD < 0.5"] = pd_scores["Logistic"]["test"] < 0.5
    out = pd.DataFrame(res).T
    out["threshold (tuned on validation)"] = pd.Series(thr)
    return (out, decisions) if return_decisions else out

results, dec = run_strategies(FUNDING_COST, ret_xgb, ret_lin, return_decisions=True)
results.to_csv(os.path.join(RES_DIR, "main_results_test.csv"))
show = results.copy()
for c_ in ["approval_rate", "default_rate_approved", "ann_excess_return", "worst_vintage_return"]:
    show[c_] = (show[c_].astype(float) * 100).round(1).astype(str) + "%"
for c_ in ["volume_lent_musd", "net_profit_musd"]:
    show[c_] = show[c_].astype(float).round(3)
for c_ in ["profit_per_1m_lent", "profit_per_1m_applied"]:
    show[c_] = show[c_].astype(float).round(0).astype(int)
show["vintage_sharpe"] = show["vintage_sharpe"].astype(float).round(2)
show

# %% [markdown]
# **Reading the table.** `profit_per_1m_lent` is the return on the money actually lent; `profit_per_1m_applied`
# divides the same profit by the volume of *all* applications, so it measures total value created and cannot be
# inflated by approving only a handful of very safe loans.
#
# **The two headline numbers, stated precisely.** (1) *Per USD 1M lent*: profit divided by the money the strategy
# actually lends; a return measure. (2) *Uplift per USD 1M of applications*: the difference in total profit between
# two strategies divided by the volume of all applications in the test period; a value-added measure. Unless stated
# otherwise, the uplift is always measured **against approving every application**. Logistic regression with a
# 0.5 cut-off is reported as the textbook machine-learning benchmark.
#
# Besides profit, three portfolio metrics are reported. `ann_excess_return` is profit
# divided by capital-years deployed: an annualised return *in excess of the funding cost*, comparable across
# strategies with different loan lives. `vintage_sharpe` treats each monthly origination cohort of the test period
# as one period of a lending book and reports mean / standard deviation of the cohort excess returns. It is a
# Sharpe-type ratio across 11 cohorts, not an annualised market Sharpe ratio, so compare it only across rows.
# `worst_vintage_return` is the worst cohort, the lending analogue of a drawdown. With 11 cohorts the Sharpe-type
# ratio is noisy and should not be used to rank strategies. The course's own Session 3 rule (+1 per repaid loan,
# -5 per default) is included: it is a profit-aware cut-off, but with the same payoff for every loan, whereas the
# expected-profit rules use each loan's own interest rate.
#
# **The analytic rule.** The analytic expected-profit rule keeps the XGBoost PD but replaces both return models by
# the simplest economics: return if repaid linear in the interest rate, and a constant loss if default (the training
# mean). It earns more than the XGBoost expected-profit rule at 4%. Section 6.2 tests whether the gap is
# significant and Section 8.1 repeats the test at every funding cost. The two XGBoost return models add nothing over
# this formula: the default-return model has no predictive power (Section 5.2) and the repaid-return model mostly
# recovers the interest rate. What creates value is the economic decision criterion applied to a calibrated PD,
# not the complexity of the return models.

# %% [markdown]
# ### 6.1 Profit curves
# Total realised profit on the test period as a function of the share of applications approved, ranking loans by
# each model's score. A pure statistical metric (AUC) says nothing about **where** to stop approving; the profit
# curve does.

# %%
ft = df.loc[te]
p_te = ft["profit"].values
er_te_xgb = expected_return(pd_scores["XGBoost"]["test"], ret_xgb, X_te)
rankings = {"XGBoost expected return": -er_te_xgb, "XGBoost PD": pd_scores["XGBoost"]["test"],
            "Logistic PD": pd_scores["Logistic"]["test"], "LC sub-grade": X_te["sub_grade_num"].values + 1e-6 * np.random.RandomState(SEED).rand(te.sum())}
cols = {"XGBoost expected return": C["blue"], "XGBoost PD": C["aqua"], "Logistic PD": C["orange"], "LC sub-grade": C["grey"]}
fig, ax = plt.subplots(figsize=(7.2, 4))
share = np.arange(1, len(p_te) + 1) / len(p_te)
for name, score in rankings.items():
    order = np.argsort(score, kind="stable")
    ax.plot(share * 100, np.cumsum(p_te[order]) / 1e6, color=cols[name], label=name, lw=2 if "return" in name else 1.6)
ax.axhline(p_te.sum() / 1e6, color="#191919", lw=0.8, ls=":")
ax.text(2, p_te.sum() / 1e6, "approve all", va="bottom", fontsize=8, color="#666666")
ap = results.loc["XGBoost expected-profit rule", "approval_rate"] * 100
ax.axvline(ap, color=C["blue"], lw=0.8, ls="--")
ax.text(ap + 1, ax.get_ylim()[0] + 0.05 * np.ptp(ax.get_ylim()), "validation-tuned\nthreshold", fontsize=8, color="#666666")
ax.set_xlabel("share of applications approved (%) - best-ranked first")
ax.set_ylabel("cumulative realised profit (\\$M)")
ax.set_title(f"Test-period profit curve (funding cost {FUNDING_COST:.0%})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
savefig(fig, "fig3_profit_curves.png")

# %% [markdown]
# ### 6.2 Bootstrap confidence intervals
# With the decisions held fixed, the test period is resampled 2,000 times to get a 95% confidence interval for the
# profit uplift of the expected-profit rule over each benchmark, per USD 1M of applications. Two schemes are
# reported. The *loan* bootstrap resamples individual loans. The *vintage* bootstrap resamples whole monthly
# origination cohorts, so loans that share the same macro shock stay together; it does not assume that loans are
# independent. In these data the two schemes give intervals of similar width (the vintage interval is often the
# narrower one), so treating loans as independent does not overstate the precision of the results.
# The interval bounds move by a few hundred dollars with the random seed, so read them to the nearest few hundred.

# %%
F_te = ft["funded_amnt"].values
month_te = ft["issue_dt"].values
B = 2000

def bootstrap_uplift(profit, decisions, main, others, seed=SEED, B=B):
    """Uplift of `main` over each strategy in `others`, per USD 1M of applications, with two resampling schemes:
    'loan'    - resample individual test loans (assumes independent loans);
    'vintage' - resample whole monthly origination cohorts (keeps the common macro shock of a vintage)."""
    months = np.unique(month_te)
    m_idx = [np.where(month_te == m)[0] for m in months]
    # per-month sums make the vintage bootstrap exact and fast
    P = {k: np.array([(profit[ix] * decisions[k][ix]).sum() for ix in m_idx]) for k in [main] + others}
    Fm = np.array([F_te[ix].sum() for ix in m_idx])
    rows = []
    for scheme in ("loan", "vintage"):
        rng = np.random.RandomState(seed)
        draws = {k: [] for k in others}
        for _ in range(B):
            if scheme == "loan":
                idx = rng.randint(0, len(profit), len(profit))
                denom = F_te[idx].sum() / 1e6
                pm = (profit[idx] * decisions[main][idx]).sum() / denom
                for k in others:
                    draws[k].append(pm - (profit[idx] * decisions[k][idx]).sum() / denom)
            else:
                mi = rng.randint(0, len(months), len(months))
                denom = Fm[mi].sum() / 1e6
                for k in others:
                    draws[k].append((P[main][mi].sum() - P[k][mi].sum()) / denom)
        for k in others:
            v = np.array(draws[k])
            point = ((profit * decisions[main]).sum() - (profit * decisions[k]).sum()) / F_te.sum() * 1e6
            rows.append({"comparison": f"{main} vs {k}", "resampling": scheme, "point_uplift_per_1m_applied": point,
                         "mean": v.mean(), "ci_2.5%": np.percentile(v, 2.5), "ci_97.5%": np.percentile(v, 97.5),
                         "share_positive": (v > 0).mean()})
    return pd.DataFrame(rows)

MAIN = "XGBoost expected-profit rule"
OTHERS = ["Approve all", "Logistic, PD < 0.5", "XGBoost, profit-tuned PD cut-off",
          "Analytic expected-profit rule (XGBoost PD)"]
ci = bootstrap_uplift(p_te, dec, MAIN, OTHERS)
ci.to_csv(os.path.join(RES_DIR, "bootstrap_uplift.csv"), index=False)
ci.round({"point_uplift_per_1m_applied": 0, "mean": 0, "ci_2.5%": 0, "ci_97.5%": 0, "share_positive": 3})

# %% [markdown]
# **Is XGBoost's ranking better than the logistic regression's?** A paired bootstrap of the AUC difference on the
# same test loans answers it.

# %%
rng = np.random.RandomState(SEED)
pl, px = pd_scores["Logistic"]["test"], pd_scores["XGBoost"]["test"]
yv = y_te.values
d_auc = []
for _ in range(500):
    idx = rng.randint(0, len(yv), len(yv))
    d_auc.append(roc_auc_score(yv[idx], px[idx]) - roc_auc_score(yv[idx], pl[idx]))
auc_diff_ci = (float(np.mean(d_auc)), float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5)))
print("AUC(XGBoost) - AUC(Logistic): mean %.4f, 95%% CI [%.4f, %.4f]" % auc_diff_ci)

# %% [markdown]
# ### 6.3 Error analysis: which loans does the rule get wrong?
# The test loans are split by the decision of the XGBoost expected-profit rule and the realised outcome. *Approved
# and defaulted* loans are the costly errors (credit losses); *rejected and repaid* loans are the opportunity cost
# (forgone interest). The table compares their profiles and realised profit.

# %%
ea = ft.assign(approved=dec[MAIN], int_rate=X_te["int_rate"].values, sub_grade=X_te["sub_grade_num"].values,
               annual_inc=ft["annual_inc"].values, inq=X_te["inq_last_6mths"].values,
               small_business=X_te["purpose=small_business"].values,
               pd_hat=pd_scores["XGBoost"]["test"], er_hat=er_te_xgb)
ea["group"] = np.select([ea.approved & (ea.default == 0), ea.approved & (ea.default == 1),
                         ~ea.approved & (ea.default == 0), ~ea.approved & (ea.default == 1)],
                        ["approved, repaid", "approved, DEFAULTED (loss)", "rejected, REPAID (forgone)", "rejected, defaulted"], default="")
error_table = ea.groupby("group").agg(loans=("id", "size"), volume_musd=("funded_amnt", lambda v: v.sum() / 1e6),
                                      realised_profit_musd=("profit", lambda v: v.sum() / 1e6),
                                      mean_int_rate=("int_rate", "mean"), mean_sub_grade=("sub_grade", "mean"),
                                      median_income=("annual_inc", "median"), mean_inquiries=("inq", "mean"),
                                      share_small_business=("small_business", "mean"),
                                      mean_pd_hat=("pd_hat", "mean"), mean_expected_return=("er_hat", "mean"))
error_table.to_csv(os.path.join(RES_DIR, "error_analysis.csv"))
error_table.round(3)

# %% [markdown]
# ## 7. Interpretation: Shapley values, permutation importance and partial dependence
# Following Session 3, three complementary tools are used on the XGBoost PD model:
# * **Shapley values** (TreeSHAP): each prediction (in log-odds) is split into additive feature contributions that
#   sum to the prediction minus the average. Global view (beeswarm) and one applicant (waterfall).
# * **Permutation importance** on held-out data (test AUC lost when a feature is shuffled). Session 3 recommends it
#   over impurity importance, which favours continuous features with many thresholds.
# * **Partial dependence**: the average predicted PD as one feature varies. It describes the model, not a causal
#   effect, and can mislead when features are correlated (as `int_rate` and `sub_grade_num` are).

# %%
explainer = shap.TreeExplainer(xgb_pd)
X_shap = X_te.sample(5000, random_state=SEED)
sv = explainer.shap_values(X_shap)
imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
# global SHAP importance is saved with permutation importance in results/feature_importance.csv

shap.summary_plot(sv, X_shap, max_display=12, show=False, plot_size=(7, 5))
plt.title("SHAP values - XGBoost PD model (test period)")
plt.gcf().savefig(os.path.join(FIG_DIR, "fig4_shap_beeswarm.png"), bbox_inches="tight", dpi=200)
plt.show()

from sklearn.inspection import permutation_importance, PartialDependenceDisplay
perm = permutation_importance(xgb_pd, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
perm_imp = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)
pd.DataFrame({"mean_abs_shap": imp, "permutation_auc_drop": perm_imp}).sort_values("mean_abs_shap", ascending=False) \
  .to_csv(os.path.join(RES_DIR, "feature_importance.csv"))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
top = imp.head(12)[::-1]
axes[0].barh(top.index, top.values, color=C["blue"], height=0.6)
axes[0].set_xlabel("mean |SHAP| (log-odds of default)"); axes[0].set_title("Shapley importance")
topp = perm_imp.head(12)[::-1]
axes[1].barh(topp.index, topp.values * 100, color=C["aqua"], height=0.6)
axes[1].set_xlabel("test AUC lost when shuffled (AUC points)"); axes[1].set_title("Permutation importance (held-out)")
for a in axes:
    a.grid(axis="y", visible=False)
savefig(fig, "fig5_feature_importance.png")

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
PartialDependenceDisplay.from_estimator(xgb_pd, X_te.sample(4000, random_state=SEED),
                                        ["int_rate", "dti", "log_annual_inc"], ax=axes, response_method="predict_proba",
                                        line_kw={"color": C["blue"]}, percentiles=(0.02, 0.98))
for a in np.ravel(axes):
    a.set_ylabel("average predicted PD")
fig.suptitle("Partial dependence - XGBoost PD (monotonic constraints visible as non-decreasing / non-increasing curves)", fontsize=10)
savefig(fig, "fig8_partial_dependence.png")

# %% [markdown]
# **Adverse-action reasons for one applicant.** Consumer-credit regulation (US Equal Credit Opportunity Act; in the
# EU, the Consumer Credit Directive, GDPR Art. 22 and the AI Act, which classifies credit scoring as high-risk)
# requires that a declined applicant can be told the main reasons. The Shapley waterfall of the test applicant
# with the lowest expected return gives exactly that list.

# %%
er_test_tmp = expected_return(pd_scores["XGBoost"]["test"], ret_xgb, X_te)
i_worst = int(np.argmin(er_test_tmp))
one = X_te.iloc[[i_worst]]
ex = explainer(one)
print(f"applicant {df.loc[te].iloc[i_worst]['id']}: predicted PD {pd_scores['XGBoost']['test'][i_worst]:.1%}, "
      f"expected return {er_test_tmp[i_worst]:+.1%}, actual outcome: {df.loc[te].iloc[i_worst]['loan_status']}")
shap.plots.waterfall(ex[0], max_display=10, show=False)
plt.title("Why this applicant is declined (SHAP, log-odds of default)", fontsize=10)
plt.gcf().savefig(os.path.join(FIG_DIR, "fig9_shap_waterfall_declined.png"), bbox_inches="tight", dpi=200)
plt.show()

# %% [markdown]
# **Beyond LC's own pricing.** `int_rate`, `sub_grade_num` and `installment` encode Lending Club's own price. The
# cell reports their share of the SHAP mass and the AUC the model adds over the sub-grade alone: the model adds
# some information beyond the price, but the price remains its two most important inputs.

# %%
lc_pricing = imp[["int_rate", "sub_grade_num", "installment"]].sum() / imp.sum()
print(f"Share of mean |SHAP| from LC pricing variables (int_rate, sub_grade, installment): {lc_pricing:.1%}")
auc_gain_over_subgrade = pd_table.loc["XGBoost", "auc_test"] - pd_table.loc["LC sub-grade only (rank)", "auc_test"]
print(f"Test AUC gain of XGBoost over the LC sub-grade alone: {auc_gain_over_subgrade:.3f}")

# %% [markdown]
# ## 8. Sensitivity to the funding cost
# The approval decision is an economic choice. As the cost of funds rises, fewer loans clear the hurdle and the
# value of a good model grows. For each funding cost the return models and thresholds are re-estimated on the
# train/validation periods and evaluated on the test period.

# %%
sens_rows, boot_rows = [], []
for c_ in [0.00, 0.02, 0.04, 0.06, 0.08]:
    rx = fit_return_models(c_, "xgb"); rl = fit_return_models(c_, "linear")
    r, dec_c = run_strategies(c_, rx, rl, verbose=False, return_decisions=True)
    b_ = bootstrap_uplift(realised_profit(ft, c_).values, dec_c, MAIN,
                          ["Approve all", "XGBoost, profit-tuned PD cut-off", "Analytic expected-profit rule (XGBoost PD)"])
    b_.insert(0, "funding_cost", c_)
    b_["approval_rate_main"] = r.loc[MAIN, "approval_rate"]
    b_["approval_rate_other"] = [r.loc[c.split(" vs ")[1], "approval_rate"] for c in b_["comparison"]]
    boot_rows.append(b_)
    for strat in ["Approve all", "Logistic, PD < 0.5", "Naive grade rule", "XGBoost, profit-tuned PD cut-off",
                  "Analytic expected-profit rule (XGBoost PD)", "XGBoost expected-profit rule"]:
        sens_rows.append({"funding_cost": c_, "strategy": strat,
                          "profit_per_1m_applied": r.loc[strat, "profit_per_1m_applied"],
                          "profit_per_1m_lent": r.loc[strat, "profit_per_1m_lent"],
                          "approval_rate": r.loc[strat, "approval_rate"]})
sens = pd.DataFrame(sens_rows)
sens.to_csv(os.path.join(RES_DIR, "funding_cost_sensitivity.csv"), index=False)
boot_fc = pd.concat(boot_rows, ignore_index=True)
boot_fc.to_csv(os.path.join(RES_DIR, "bootstrap_by_funding_cost.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
scols = {"Approve all": "#191919", "Logistic, PD < 0.5": C["orange"], "Naive grade rule": C["grey"],
         "XGBoost, profit-tuned PD cut-off": C["aqua"], "Analytic expected-profit rule (XGBoost PD)": C["magenta"],
         "XGBoost expected-profit rule": C["blue"]}
for strat, g in sens.groupby("strategy", sort=False):
    ls = ":" if strat == "Logistic, PD < 0.5" else "-"
    axes[0].plot(g.funding_cost * 100, g.profit_per_1m_applied / 1e3, marker="o", ms=4, color=scols[strat], ls=ls, label=strat)
    axes[1].plot(g.funding_cost * 100, g.approval_rate * 100, marker="o", ms=4, color=scols[strat], ls=ls)
axes[0].axhline(0, color="#666666", lw=0.8)
axes[0].set_xlabel("annual funding cost (%)"); axes[0].set_ylabel("profit per \\$1M of applications (\\$k)")
axes[0].set_title("Test-period profit vs funding cost")
axes[1].set_xlabel("annual funding cost (%)"); axes[1].set_ylabel("approval rate (%)")
axes[1].set_title("Approval rate vs funding cost")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
savefig(fig, "fig6_funding_cost_sensitivity.png")
sens.pivot(index="funding_cost", columns="strategy", values="profit_per_1m_applied").round(0)

# %% [markdown]
# ### 8.1 Is the advantage significant at every funding cost?
# The same two bootstraps as in Section 6.2, repeated at each funding cost (decisions re-estimated at each cost).
# The comparison with the profit-tuned PD cut-off is the demanding one: it is the best benchmark at 4%. At 8% that
# benchmark approves almost nobody, so 6% is the cleanest high-cost comparison (approval rates are in the table).

# %%
show_b = boot_fc[boot_fc["resampling"] == "vintage"].copy()
show_b["comparison"] = show_b["comparison"].str.replace(MAIN + " vs ", "vs ", regex=False)
show_b[["funding_cost", "comparison", "point_uplift_per_1m_applied", "ci_2.5%", "ci_97.5%", "share_positive",
        "approval_rate_main", "approval_rate_other"]].round(3)

# %% [markdown]
# **Reading the table (vintage bootstrap; the loan bootstrap in the CSV gives the same signs).**
# * Against approving everyone, the expected-profit rule adds value at every cost from 4% up, and the gain grows
#   with the funding cost. At 0-2% almost every loan is profitable, so there is little to filter and the gain is
#   not significant.
# * Against the profit-tuned PD cut-off, the best benchmark at low cost, the advantage is not significant at 0-4%
#   and becomes large and significant at 6% and 8%. A PD-only cut-off cannot see that a high-rate loan can carry a
#   high PD and still be profitable, so when funding is expensive it either approves almost everything or almost
#   nothing (approval rates in the table).
# * Against the analytic rule, the XGBoost return models never win significantly. The decision criterion, not the
#   model complexity, is what creates value.

# %% [markdown]
# ## 9. Robustness: temporal validation by origination cohort
# ### 9.1 Random split vs out-of-time split
# A random split mixes vintages: each test loan has training loans issued in the same month, under the same credit
# conditions (the leakage mechanism shown in Session 5). Session 3 states: "Random k-fold splits are adequate
# for loans; for dated observations the folds must respect time order". To compare like with like, both schemes are
# run on the same data (the training period, Jun 2007 - Dec 2010) with the same tuned XGBoost: a shuffled 5-fold CV
# against the walk-forward CV of Section 5.1. For reference, the cell also prints the AUC of a random 80/20 split of
# the full sample, which is not comparable with the test AUC (different test loans and twice the training data).

# %%
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_all, df["default"], test_size=0.2, random_state=SEED, stratify=df["default"])
p_ = {k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"}
p_["n_estimators"] = BEST_ROUNDS
rand_model = xgb.XGBClassifier(**p_).fit(Xr_tr, yr_tr)
auc_random = roc_auc_score(yr_te, rand_model.predict_proba(Xr_te)[:, 1])
auc_oot = roc_auc_score(y_te, pd_scores["XGBoost"]["test"])
print(f"[not like-for-like] XGBoost AUC - random 80/20 split of all loans: {auc_random:.4f} | out-of-time test: {auc_oot:.4f}")

from sklearn.model_selection import StratifiedKFold
kf_auc = []
for f_tr, f_va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr):
    m_ = xgb.XGBClassifier(**p_).fit(X_tr.iloc[f_tr], y_tr.iloc[f_tr])
    kf_auc.append(roc_auc_score(y_tr.iloc[f_va], m_.predict_proba(X_tr.iloc[f_va])[:, 1]))
auc_kfold_train = float(np.mean(kf_auc))
auc_wf_train = float(cv_table[(cv_table.model == "XGBoost") &
                              (cv_table.params == str(best_params["XGBoost"]))]["cv_auc"].iloc[0])
print(f"[like-for-like, training period] shuffled 5-fold CV AUC: {auc_kfold_train:.4f} | "
      f"walk-forward CV AUC: {auc_wf_train:.4f} | gap: {auc_kfold_train - auc_wf_train:.4f}")

# %% [markdown]
# ### 9.2 Rolling-origin evaluation and degradation across the cycle
# This is the walk-forward validation of Session 5 applied to loan vintages. For each half-year origination
# cohort from 2010H1 to 2012H1 we evaluate three models:
#
# * **Expanding window** - retrained on every loan issued before the cohort (the standard backtest, no embargo).
# * **Information-consistent window** - retrained only on loans whose final outcome was already *known*
#   (repaid or charged off) before the cohort started. This is the stricter, deployable version: in real time a
#   lender cannot learn from loans that are still running. It removes a subtle form of look-ahead present in most
#   published Lending Club studies.
# * **Frozen crisis model** - trained once on 2007-2009 vintages and never updated, to show how a model fitted
#   in the crisis degrades (miscalibrates) as credit conditions change.
#
# The expected-profit rule uses a fixed threshold of zero (approve when expected return > 0) so that no cohort
# uses tuned parameters.

# %%
df["resolved_dt"] = to_month(df["last_pymnt_d"]).fillna(df["issue_dt"]) + pd.to_timedelta(
    np.where(df["default"] == 1, CHARGEOFF_LAG_M * 30, 0), unit="D")
df["half"] = df["issue_dt"].dt.year.astype(str) + "H" + np.where(df["issue_dt"].dt.month <= 6, "1", "2")
p_fixed = {k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"}
p_fixed["n_estimators"] = BEST_ROUNDS

def fit_pd(mask):
    return xgb.XGBClassifier(**p_fixed).fit(X_all[mask], df.loc[mask, "default"])

def fit_ret(mask):
    ms = {}
    for o in (0, 1):
        m2 = mask & (df["default"] == o)
        ms[o] = xgb.XGBRegressor(**REG_PARAMS).fit(X_all[m2], df.loc[m2, "ret"])
    return ms

frozen_mask = df["issue_dt"] < "2010-01-01"
frozen_pd, frozen_ret = fit_pd(frozen_mask), fit_ret(frozen_mask)

rows = []
for h in ["2010H1", "2010H2", "2011H1", "2011H2", "2012H1"]:
    cm = df["half"] == h
    start = df.loc[cm, "issue_dt"].min()
    windows = {"Expanding window": df["issue_dt"] < start,
               "Information-consistent window": df["resolved_dt"] < start,
               "Frozen crisis model (2007-2009)": frozen_mask}
    yc, Xc, fc = df.loc[cm, "default"], X_all[cm], df.loc[cm]
    for wname, wmask in windows.items():
        if wname.startswith("Frozen"):
            pdm, rm = frozen_pd, frozen_ret
        else:
            pdm, rm = fit_pd(wmask), fit_ret(wmask)
        ph = pdm.predict_proba(Xc)[:, 1]
        er = expected_return(ph, rm, Xc)
        m_all = portfolio_metrics(np.ones(cm.sum(), bool), fc, FUNDING_COST)
        m_ep = portfolio_metrics(er > 0, fc, FUNDING_COST)
        rows.append({"cohort": h, "model": wname, "train_loans": int(wmask.sum()),
                     "train_default_rate": df.loc[wmask, "default"].mean(), "auc": roc_auc_score(yc, ph),
                     "observed_dr": yc.mean(), "mean_pred_pd": ph.mean(),
                     "approval_rate": m_ep["approval_rate"],
                     "uplift_per_1m_applied": m_ep["profit_per_1m_applied"] - m_all["profit_per_1m_applied"]})
cohort_res = pd.DataFrame(rows)
cohort_res.to_csv(os.path.join(RES_DIR, "cohort_robustness.csv"), index=False)
cohort_res.round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
mcols = {"Expanding window": C["blue"], "Information-consistent window": C["orange"], "Frozen crisis model (2007-2009)": C["violet"]}
for wname, g in cohort_res.groupby("model", sort=False):
    axes[0].plot(g.cohort, g.auc, marker="o", ms=5, color=mcols[wname], label=wname)
    axes[1].plot(g.cohort, (g.mean_pred_pd - g.observed_dr) * 100, marker="o", ms=5, color=mcols[wname])
    if not wname.startswith("Information"):   # off-scale (approves ~nothing), see text
        axes[2].plot(g.cohort, g.uplift_per_1m_applied / 1e3, marker="o", ms=5, color=mcols[wname])
axes[1].axhline(0, color="#666666", lw=0.8); axes[2].axhline(0, color="#666666", lw=0.8)
axes[0].set_title("Discrimination (AUC)"); axes[0].set_ylabel("AUC")
axes[1].set_title("Calibration gap"); axes[1].set_ylabel("mean predicted PD - observed DR (pp)")
axes[2].set_title("Profit uplift vs approve-all"); axes[2].set_ylabel("\\$k per \\$1M of applications")
for a in axes:
    a.set_xlabel("origination cohort")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
savefig(fig, "fig7_cohort_robustness.png")

# %% [markdown]
# **Interpretation.**
# * *Expanding window*: AUC stays in the 0.66-0.69 band and the profit uplift over approve-all is positive in every
#   cohort from 2010H2 onwards, growing as the training history lengthens.
# * *Frozen crisis model*: in 2010H1 it is the same model as the expanding window (both use all loans issued before
#   2010). From 2010H2 onwards it ranks loans worse than the updated model and destroys value relative to
#   approve-all in every cohort except 2012H1, where it is roughly break-even: it was fitted to crisis-era risk and rejects loans that were
#   profitable in the recovery. Periodic re-estimation is necessary.
# * *Information-consistent window*: ranking power survives (AUC 0.63-0.66) but calibration collapses. Loans that
#   have already *resolved* early are disproportionately early defaults (19-29% default rate vs ~11% in the
#   population), so the model's PD is roughly double the truth and the expected-profit rule rejects almost every
#   application (uplift between -28k and -41k USD per USD 1M, omitted from the right panel for scale). This is a
#   concrete demonstration that **outcome-maturity bias** - training on resolved loans only - is as dangerous as
#   feature look-ahead: a profit-based rule is only as good as the calibration of its probabilities.

# %% [markdown]
# ## 10. Headline numbers for the manuscript
# All figures below are computed above; they are collected here (and saved to `results/headline.json`) so the
# manuscript can cite them directly.

# %%
r = results
headline = {
    "sample_loans": int(len(df)), "sample_period": f"{df.issue_dt.min():%b %Y} - {df.issue_dt.max():%b %Y}",
    "test_loans": int(te.sum()), "test_default_rate": float(y_te.mean()),
    "funding_cost": FUNDING_COST, "servicing_fee": SERVICING_FEE,
    "auc_test_logistic": float(roc_auc_score(y_te, pd_scores["Logistic"]["test"])),
    "auc_test_xgboost": float(auc_oot), "auc_random_split_xgboost": float(auc_random),
    "profit_per_1m_applied": {k: float(v) for k, v in r["profit_per_1m_applied"].items()},
    "profit_per_1m_lent": {k: float(v) for k, v in r["profit_per_1m_lent"].items()},
    "approval_rate": {k: float(v) for k, v in r["approval_rate"].items()},
    "bootstrap_uplift_per_1m_applied_4pct": ci.round(3).to_dict(orient="records"),
    "bootstrap_by_funding_cost": boot_fc.round(3).to_dict(orient="records"),
    "auc_diff_xgb_minus_logit_ci": auc_diff_ci,
    "pd_model_comparison": pd_table.round(4).to_dict(orient="index"),
    "xgb_tuned_params": {k: v for k, v in XGB_PARAMS.items() if k in ("max_depth", "min_child_weight", "n_estimators", "learning_rate")},
    "logit_tuned_params": best_params["Logistic"],
    "ann_excess_return": {k: float(v) for k, v in r["ann_excess_return"].items()},
    "vintage_sharpe": {k: float(v) for k, v in r["vintage_sharpe"].items()},
    "worst_vintage_return": {k: float(v) for k, v in r["worst_vintage_return"].items()},
    "uplift_vs_approve_all_per_1m_applied": float(r.loc[MAIN, "profit_per_1m_applied"] - r.loc["Approve all", "profit_per_1m_applied"]),
    "uplift_vs_approve_all_pct_of_application_volume": float((r.loc[MAIN, "profit_per_1m_applied"] - r.loc["Approve all", "profit_per_1m_applied"]) / 1e4),
    "profit_per_1m_lent_gain_vs_approve_all_pct": float((r.loc[MAIN, "profit_per_1m_lent"] / r.loc["Approve all", "profit_per_1m_lent"] - 1) * 100),
    "embargo_loans_available_jul2011": n_embargo,
    "auc_kfold_train_period": auc_kfold_train, "auc_walk_forward_train_period": auc_wf_train,
    "auc_gain_xgb_over_subgrade": float(auc_gain_over_subgrade),
    "runtime_seconds": round(time.time() - T_START, 1),
    "lc_pricing_share_of_shap": float(lc_pricing),
    "top5_shap_features": list(imp.index[:5]),
}
with open(os.path.join(RES_DIR, "headline.json"), "w") as f:
    json.dump(headline, f, indent=2, default=str)
print(json.dumps(headline, indent=2, default=str))

# %% [markdown]
# ## 11. Limitations
# * **Accepted loans only.** Lending Club publishes funded loans; rejected applicants have no outcome, so the
#   model learns within LC's approval region (classic reject-inference problem). The strategy is therefore a
#   *second-stage* filter on top of LC's own screening, as an investor on the platform would use it.
# * **Cash-flow approximation.** Funding cost uses a trapezoid approximation of the outstanding balance and a fixed
#   charge-off lag; payment-level schedules are not in the public file. Cash flows are not discounted beyond the
#   funding-cost charge.
# * **One lender, one cycle.** 2007-2012 US unsecured consumer credit; results may not transfer to other products
#   or to a rising-rate environment without recalibration (Section 9 quantifies this drift).
# * **Fairness.** Geography and free-text fields were excluded; a full fair-lending review (disparate impact by
#   protected class) is not possible because the data contain no protected attributes.
# * **Statistical strength and economic size.** At 4%, the uplift of the expected-profit rule over approving
#   everyone and over logistic regression with a 0.5 cut-off is significant under both the loan and the vintage
#   bootstrap, but small in volume terms (see `uplift_vs_approve_all_pct_of_application_volume` in
#   `headline.json`). Against the profit-tuned PD cut-off it is significant only at high funding costs (6% and 8%,
#   Section 8.1); at 0-2% the PD cut-off is as good or better. The analytic rule is never significantly worse than
#   the XGBoost return models and is significantly better at 4% and 8%.
# * **Overfitting control.** Hyper-parameters chosen by walk-forward CV inside the training period, thresholds on
#   a separate validation period, the test period scored once; still, twelve strategies are compared on the same test
#   set, so the best one is slightly favoured by selection.
# * **Computational cost.** The full notebook runs in one to two minutes on a laptop CPU (the exact time of the
#   last run is `runtime_seconds` in `headline.json`); scoring a new applicant takes milliseconds. Cost is not a deployment constraint; monitoring and
#   periodic re-estimation (Section 9.2) are.
# * **Regulation and governance.** Credit scoring is a high-risk use under the EU AI Act. The design supports the
#   main requirements: origination-only data (look-ahead audit), monotonic constraints consistent with credit
#   policy, per-applicant Shapley reasons for adverse-action notices, and a documented, reproducible pipeline.
#
# ## 12. Course methods considered and not used
# * **Unsupervised learning (Session 4).** Clustering borrowers or isolation-forest anomaly scores add no
#   information the supervised PD model does not already use; they were not included.
# * **Time-series models (Session 5).** There is one cross-section of loans per month, not a long series to forecast;
#   the time dimension enters through walk-forward validation and cohort analysis instead.
# * **Sequence / convolutional networks (Session 7).** The inputs are a static table; an MLP (Session 6) is the
#   appropriate deep-learning benchmark and is included.
# * **Reinforcement learning (Session 8).** Loan approval can be framed as a contextual bandit (approve or not,
#   observe the payoff), but with only approved loans observed and a 3-year reward delay this would add complexity
#   without testable gains here; left as an extension.
# * **Generative and agentic AI (Sessions 9-10).** Used only as coding and writing assistants, as acknowledged in
#   the manuscript; LLM features from the free-text loan description were not used (sparse and partly post-2012).
