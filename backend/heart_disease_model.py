#!/usr/bin/env python3
"""
Empirical Model of Heart Disease Risk Factors  (state-level multiple regression)
=================================================================================
Course project, Computational Science (BCS42). Textbook: Gordon & Guilfoos (2017),
Introduction to Modeling and Simulation with MATLAB and Python, Chapter 14.

What the program does
---------------------
1. Reads the 1998 CDC table CDCHeartRisk.xlsx (50 states and D.C.): the percent of adults who
   smoke, are overweight, eat fewer than five fruits and vegetables a day, and are physically
   inactive, and the heart disease rate of each state ("Rate").
2. Fits a multiple linear regression of Rate on the four risk factors, tests which factors are
   significant, drops the ones that are not, and refits the final equation.
3. Verifies the code (independent solution, hand calculation, predicted vs actual for all states).
4. Validates the model on states it has not seen (leave-one-out cross-validation).
5. Simulation: converts a cigarette price increase into a lower smoking percentage (Bader et al.,
   2011: a 10% price rise lowers cigarette demand by about 4%), then recomputes the predicted rate.
6. Sensitivity analysis: the same simulation over a range of price increases and elasticities.
7. OUR ADDITIONS (beyond the textbook project):
   a. Risk gap analysis: how much lower would a state's predicted rate be if each risk factor were
      no worse than a benchmark (the best quartile of the 51 rows), and which factor matters most there?
   b. Multi-factor scenario: a cigarette price rise plus percentage-point cuts in Overweight and Inactive.
   c. Uncertainty: a 95% interval for the predicted fall in the rate, from the covariance of the
      coefficients and an elasticity range (random draws with a fixed seed), checked against the exact t interval.

PSEUDOCODE
----------
  read the table; check title, columns, 51 rows, no missing values, plausible ranges
  fit full model:   Rate = b0 + b1*Smoking + b2*Overweight + b3*LowFruitVeg + b4*Inactive
  for each predictor: if its p-value >= 0.05 then drop it
  fit final model:  Rate = b0 + b1*Smoking + b2*Overweight + b3*Inactive
  verify:  solve the normal equations (X'X) b = X'y with numpy and compare with statsmodels;
           compute the Alaska prediction by hand; compare predicted and actual for every state
  validate: for each state i: refit on the other 50 states, predict state i;
            compare the errors with the errors of "predict the average" (baseline)
  simulate: new_smoking = max(0, smoking * (1 - (elasticity/10) * price_increase/100))
            new_rate    = b0 + b1*new_smoking + b2*Overweight + b3*Inactive
            reduction   = old_rate - new_rate
            (Overweight and Inactive are held fixed; warn if new_smoking leaves the observed range)
  sensitivity: repeat the simulation for price increases 0..100% and elasticities 3, 4, 5
  risk gap:  benchmark_f = 25th percentile of factor f over the 51 rows
             gap_f = max(0, value_f - benchmark_f);  avoidable_f = b_f * gap_f;  total = sum(avoidable_f)
             priority factor = the factor with the largest avoidable_f
  scenario:  Smoking_new from the price rule; Overweight_new = Overweight - cut1; Inactive_new = Inactive - cut2
             reduction = sum over factors of b_f * (old_f - new_f)
  uncertainty: repeat 50,000 times (fixed seed): draw b from the t distribution with the estimated covariance,
             draw the elasticity uniformly from 3 to 5, compute the reduction; report the 2.5th and 97.5th percentiles

Run:  python heart_disease_model.py                       (full report, figures, CSV tables)
      python heart_disease_model.py --state Texas --price 30 --elasticity 4
      python heart_disease_model.py --list-states
      python heart_disease_model.py --gap --state Alaska                (risk gap, Answer / Steps / Summary)
      python heart_disease_model.py --scenario --state Alaska --price 20 --overweight-cut 2 --inactive-cut 2
Needs: pandas, numpy, scipy, statsmodels, openpyxl (to read .xlsx), matplotlib (figures, optional).
"""
import argparse
import textwrap
import math
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ----------------------------------------------------------------------------- constants
RAW_COLUMNS = ["State", "Current Smoking", "Overweight", "<5 Fruit/Vegs", "Physically Inactive", "Rate"]
COLUMNS = ["State", "Smoking", "Overweight", "LowFruitVeg", "Inactive", "Rate"]
ALL_PREDICTORS = ["Smoking", "Overweight", "LowFruitVeg", "Inactive"]
ALPHA = 0.05                      # a predictor is kept if its p-value is below this
ELASTICITY = 4.0                  # % fall in cigarette use per 10% price rise (Bader et al. 2011, p. 4119)
ELASTICITY_RANGE = (3.0, 4.0, 5.0)  # sensitivity range chosen by the group (not a published range)
EXPECTED_TITLE = "Total Cardiovascular Disease"
EXPECTED_ROWS = 51                # 50 states and the District of Columbia
EXPECTED_SUMS = {"Smoking": 1184.5, "Overweight": 1628.4, "LowFruitVeg": 3903.5,
                 "Inactive": 1469.8, "Rate": 8144.135}   # fingerprint of the official file


# ----------------------------------------------------------------------------- data
def read_sheet(path):
    """Read the first sheet as a table of raw values. A cell stored as a simple formula such as
    '=29.9' (one cell in the official file, Idaho / Overweight) is converted to the number 29.9."""
    import openpyxl
    ws = openpyxl.load_workbook(path, data_only=False).worksheets[0]
    rows, n_formula = [], 0
    for r in ws.iter_rows(values_only=True):
        row = []
        for v in r:
            if isinstance(v, str) and v.startswith("="):
                try:
                    v = float(v[1:])
                    n_formula += 1
                except ValueError:
                    pass
            row.append(v)
        rows.append(row)
    return pd.DataFrame(rows), n_formula


def load_data(path):
    """Read CDCHeartRisk.xlsx (or the cleaned csv), clean it, and check that it is the right file.

    Returns (DataFrame with COLUMNS, list of (check, passed, detail))."""
    checks = []
    if str(path).lower().endswith(".xls"):
        raise ValueError("this is an old .xls file: open it in Excel and use Save As .xlsx first.")
    if str(path).lower().endswith(".xlsx"):
        raw, n_formula = read_sheet(path)
        title = str(raw.iloc[0, 0])
        hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "State"]
        if len(hdr) == 0:
            raise ValueError("No header row starting with 'State' was found: this is not the CDC Heart Risk table.")
        h = hdr[0]
        header = [str(x).strip() for x in raw.iloc[h].tolist()]
        body = raw.iloc[h + 1:].copy()
        body.columns = header
        checks.append(("title row mentions 'Total Cardiovascular Disease'", EXPECTED_TITLE in title, title.strip()))
        checks.append(("column headers are State, Current Smoking, Overweight, <5 Fruit/Vegs, Physically Inactive, Rate",
                       header == RAW_COLUMNS, ", ".join(header)))
        body = body[body["State"].notna()]
        footer = body[body["State"].astype(str).str.startswith("Source")]
        body = body[~body["State"].astype(str).str.startswith("Source")]
        checks.append(("'Source:' footer row removed", len(footer) <= 1, f"{len(footer)} footer row(s) removed"))
        checks.append(("cells stored as simple formulas (such as =29.9) were read as numbers", True,
                       f"{n_formula} cell(s)"))
        df = body[RAW_COLUMNS].copy()
        df.columns = COLUMNS
    else:
        df = pd.read_csv(path)
        if list(df.columns) != COLUMNS:
            raise ValueError("this csv is not the cleaned CDC table. Expected columns: " + ", ".join(COLUMNS))
        checks.append(("cleaned csv has the 6 expected columns", list(df.columns) == COLUMNS, ", ".join(df.columns)))
    for c in COLUMNS[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["State"] = df["State"].astype(str).str.strip()
    df = df.reset_index(drop=True)
    checks.append((f"{EXPECTED_ROWS} rows (50 states + D.C.)", len(df) == EXPECTED_ROWS, f"{len(df)} rows"))
    checks.append(("no missing values", int(df.isna().sum().sum()) == 0, f"{int(df.isna().sum().sum())} missing"))
    checks.append(("no duplicate states and no 'Total' row",
                   df["State"].is_unique and not df["State"].str.contains("Total|United States", case=False).any(),
                   "ok"))
    checks.append(("percentages between 0 and 100", bool(df[COLUMNS[1:5]].apply(lambda s: s.between(0, 100)).all().all()),
                   "ok"))
    sums = {c: round(float(df[c].sum()), 3) for c in EXPECTED_SUMS}
    same = all(abs(sums[c] - EXPECTED_SUMS[c]) < 0.01 for c in EXPECTED_SUMS)
    checks.append(("column totals match the official CDCHeartRisk.xlsx", same, str(sums)))
    return df, checks


# ----------------------------------------------------------------------------- model
def fit_ols(df, predictors):
    X = sm.add_constant(df[predictors])
    return sm.OLS(df["Rate"], X).fit()


def select_predictors(full_model, alpha=ALPHA):
    """Keep the predictors whose p-value is below alpha."""
    return [p for p in ALL_PREDICTORS if full_model.pvalues[p] < alpha]


def predict_rate(params, row):
    """Rate = b0 + sum(b_i * x_i) for the predictors found in params."""
    return float(params["const"] + sum(params[p] * row[p] for p in params.index if p != "const"))


def standardized_coefficients(model, df, predictors):
    return {p: float(model.params[p] * df[p].std() / df["Rate"].std()) for p in predictors}


def vif_table(df, predictors):
    """Variance inflation factors: how much each predictor is explained by the others."""
    out = {}
    for p in predictors:
        others = [q for q in predictors if q != p]
        r2 = sm.OLS(df[p], sm.add_constant(df[others])).fit().rsquared
        out[p] = 1.0 / (1.0 - r2)
    return out


# ----------------------------------------------------------------------------- verification
def verification(df, model, predictors):
    """Is the code right? (Different from validation: is the model a good description of the world?)"""
    X = sm.add_constant(df[predictors]).values
    y = df["Rate"].values
    beta_np = np.linalg.solve(X.T @ X, X.T @ y)               # independent solution
    diff = float(np.max(np.abs(beta_np - model.params.values)))
    resid = y - X @ beta_np
    r2_hand = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    state = "Alaska"
    row = df[df["State"] == state].iloc[0]
    b = model.params
    hand = float(b["const"] + b["Smoking"] * row["Smoking"] + b["Overweight"] * row["Overweight"]
                 + b["Inactive"] * row["Inactive"])
    table = df[["State", "Rate"]].copy()
    table["Predicted"] = model.fittedvalues.values
    table["Difference"] = table["Predicted"] - table["Rate"]
    return {"max_coef_diff": diff, "r2_hand": r2_hand, "r2_statsmodels": float(model.rsquared),
            "residual_sum": float(resid.sum()), "alaska_hand": hand, "alaska_actual": float(row["Rate"]),
            "table": table}


# ----------------------------------------------------------------------------- validation
def loocv(df, predictors):
    """Leave-one-out cross-validation: each state is predicted by a model that never saw it."""
    preds = []
    for i in df.index:
        train = df.drop(index=i)
        m = fit_ols(train, predictors)
        preds.append(predict_rate(m.params, df.loc[i]))
    preds = np.array(preds)
    actual = df["Rate"].values
    base = np.array([df["Rate"].drop(index=i).mean() for i in df.index])   # "predict the average"
    full = fit_ols(df, predictors)
    h = sm.OLS(df["Rate"], sm.add_constant(df[predictors])).fit().get_influence().hat_matrix_diag
    press_pred = actual - full.resid.values / (1.0 - h)                      # shortcut, used as a check
    rm = lambda a, p: float(np.sqrt(np.mean((a - p) ** 2)))
    ma = lambda a, p: float(np.mean(np.abs(a - p)))
    sst = float(((actual - actual.mean()) ** 2).sum())
    return {"pred": preds, "base": base,
            "rmse_in": rm(actual, full.fittedvalues.values), "mae_in": ma(actual, full.fittedvalues.values),
            "rmse_loo": rm(actual, preds), "mae_loo": ma(actual, preds),
            "rmse_base": rm(actual, base), "mae_base": ma(actual, base),
            "q2": 1.0 - float(((actual - preds) ** 2).sum()) / sst, "r2": float(full.rsquared),
            "press_check": float(np.max(np.abs(press_pred - preds)))}


# ----------------------------------------------------------------------------- policy simulation
def smoking_after_price_rise(smoking, price_increase, elasticity=ELASTICITY):
    """Relative fall in smoking: elasticity % per 10% price rise; cannot go below 0."""
    return max(0.0, smoking * (1.0 - (elasticity / 10.0) * price_increase / 100.0))


def simulate_policy(df, params, state, price_increase, elasticity=ELASTICITY):
    """Recompute the predicted rate after a cigarette price increase (Overweight, Inactive fixed)."""
    if state not in set(df["State"]):
        close = [s for s in df["State"] if state.lower() in s.lower()]
        raise ValueError(f"Unknown state '{state}'." + (f" Did you mean: {', '.join(close)}?" if close else ""))
    if price_increase < 0:
        raise ValueError("The price increase cannot be negative.")
    if elasticity < 0:
        raise ValueError("The elasticity cannot be negative.")
    row = df[df["State"] == state].iloc[0]
    new_s = smoking_after_price_rise(row["Smoking"], price_increase, elasticity)
    before = predict_rate(params, row)
    changed = row.copy()
    changed["Smoking"] = new_s            # only smoking changes; Overweight and Inactive stay fixed
    after = predict_rate(params, changed)
    lo, hi = float(df["Smoking"].min()), float(df["Smoking"].max())
    return {"state": state, "price": price_increase, "elasticity": elasticity, "smoking_before": float(row["Smoking"]),
            "smoking_after": new_s, "relative_fall": 100.0 * (1 - new_s / row["Smoking"]), "rate_before": before,
            "rate_after": after, "reduction": before - after, "actual_rate": float(row["Rate"]),
            "outside_range": new_s < lo, "smoking_min": lo, "smoking_max": hi}


def sensitivity_table(df, params, state, prices=range(0, 101, 10), elasticities=ELASTICITY_RANGE):
    rows = []
    for e in elasticities:
        for p in prices:
            r = simulate_policy(df, params, state, p, e)
            rows.append({"Elasticity (% per 10% price)": e, "Price increase (%)": p,
                         "Smoking after (%)": r["smoking_after"], "Predicted rate": r["rate_after"],
                         "Reduction": r["reduction"], "Outside observed range": r["outside_range"]})
    return pd.DataFrame(rows)


def all_states_policy(df, params, prices=(10, 20, 30, 50), elasticity=ELASTICITY):
    """Average effect over the 51 rows (simple average, not weighted by population)."""
    rows = []
    for p in prices:
        res = [simulate_policy(df, params, s, p, elasticity) for s in df["State"]]
        red = np.array([r["reduction"] for r in res])
        rows.append({"Price increase (%)": p, "Mean reduction": red.mean(), "Smallest": red.min(),
                     "Largest": red.max(), "Rows outside observed smoking range": int(sum(r["outside_range"] for r in res))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
# ----------------------------------------------------------------------------- our additions
# The textbook project stops at the regression and the cigarette-price policy. The functions below are the
# group's own layer: (1) a benchmark RISK GAP analysis, (2) multi-factor SCENARIOS, (3) UNCERTAINTY intervals.
BENCHMARK_QUANTILE = 0.25            # best quartile: the 25th percentile of each risk factor (lower is better)
BENCHMARK_QUANTILES = (0.10, 0.25, 0.50)
ELASTICITY_UNCERTAIN = (3.0, 5.0)    # elasticity range used for the uncertainty interval (group's range, not published)
MC_DRAWS = 50000                     # random draws for the uncertainty interval
MC_SEED = 2026                       # fixed seed, so the same numbers come out every run
EXAMPLE_CUT = 2.0                    # example scenario: lower Overweight and Inactive by 2 percentage points


def _factors(params):
    return [p for p in params.index if p != "const"]


def _row_for(df, state):
    if state not in set(df["State"]):
        close = [s for s in df["State"] if str(state).lower() in s.lower()]
        raise ValueError(f"Unknown state '{state}'." + (f" Did you mean: {', '.join(close)}?" if close else ""))
    return df[df["State"] == state].iloc[0]


def benchmark_values(df, factors, q=BENCHMARK_QUANTILE):
    """Benchmark of each risk factor = its q-quantile over the 51 rows (q = 0.25: the best quartile)."""
    if not 0 < q < 1:
        raise ValueError("The benchmark quantile must be between 0 and 1 (for example 0.25).")
    return {f: float(df[f].quantile(q)) for f in factors}


def risk_gap(df, model, state, q=BENCHMARK_QUANTILE):
    """How much lower would the predicted rate be if the state matched the benchmark on each risk factor?

    gap_f = max(0, value_f - benchmark_f);  avoidable_f = b_f * gap_f;  total = sum of avoidable_f.
    The interval is the 95% interval of the total from the covariance of the coefficients (t distribution)."""
    from scipy import stats
    params = model.params
    factors = _factors(params)
    row = _row_for(df, state)
    bench = benchmark_values(df, factors, q)
    items = []
    for f in factors:
        gap = max(0.0, float(row[f]) - bench[f])
        items.append({"factor": f, "value": float(row[f]), "benchmark": bench[f], "gap": gap,
                      "coef": float(params[f]), "avoidable": float(params[f]) * gap})
    total = sum(i["avoidable"] for i in items)
    g = np.array([i["gap"] for i in items])
    cov = model.cov_params().loc[factors, factors].values
    half = float(stats.t.ppf(0.975, model.df_resid) * np.sqrt(g @ cov @ g))
    before = predict_rate(params, row)
    top = max(items, key=lambda i: i["avoidable"])
    return {"state": state, "q": q, "items": items, "total": total, "low": total - half, "high": total + half,
            "priority": top["factor"] if total > 0 else None, "rate_before": before,
            "rate_benchmark": before - total, "actual_rate": float(row["Rate"])}


def gap_table(df, model, q=BENCHMARK_QUANTILE):
    """Risk gap of all 51 rows, largest total first."""
    rows = []
    for s in df["State"]:
        r = risk_gap(df, model, s, q)
        d = {"State": s, "Actual rate": r["actual_rate"], "Predicted rate": r["rate_before"]}
        for i in r["items"]:
            d[f"Avoidable: {i['factor']}"] = i["avoidable"]
        d.update({"Total avoidable": r["total"], "Low (95%)": r["low"], "High (95%)": r["high"],
                  "Priority factor": r["priority"] or "none"})
        rows.append(d)
    return pd.DataFrame(rows).sort_values("Total avoidable", ascending=False).reset_index(drop=True)


def benchmark_sensitivity(df, model, quantiles=BENCHMARK_QUANTILES):
    """Does the choice of benchmark change the picture? One row per benchmark quantile."""
    factors = _factors(model.params)
    rows = []
    for q in quantiles:
        t = gap_table(df, model, q)
        b = benchmark_values(df, factors, q)
        counts = t["Priority factor"].value_counts()
        row = {"Benchmark quantile": q}
        for f in factors:
            row[f"{f} benchmark"] = b[f]
        row["Mean avoidable"] = float(t["Total avoidable"].mean())
        row["Largest avoidable"] = float(t["Total avoidable"].iloc[0])
        row["Largest in"] = t["State"].iloc[0]
        for f in factors:
            row[f"Priority: {f}"] = int(counts.get(f, 0))
        row["No gap"] = int(counts.get("none", 0))
        rows.append(row)
    return pd.DataFrame(rows)


def gap_ranking_check(df, model, q=BENCHMARK_QUANTILE):
    """Spearman rank correlation between the predicted avoidable rate and the actual rate (same data, so descriptive)."""
    from scipy import stats
    t = gap_table(df, model, q)
    rho, p = stats.spearmanr(t["Total avoidable"], t["Actual rate"])
    return float(rho), float(p)


def simulate_scenario(df, params, state, price_increase=0.0, elasticity=ELASTICITY, overweight_cut=0.0, inactive_cut=0.0):
    """Multi-factor scenario: a cigarette price rise lowers Smoking (as before), and Overweight and Inactive are
    lowered by a chosen number of percentage points. The cuts are inputs of the user, not published effects."""
    row = _row_for(df, state)
    for name, val in (("price increase", price_increase), ("elasticity", elasticity),
                      ("Overweight cut", overweight_cut), ("Inactive cut", inactive_cut)):
        if val < 0:
            raise ValueError(f"The {name} cannot be negative.")
    factors = _factors(params)
    old = {f: float(row[f]) for f in factors}
    new = dict(old)
    if "Smoking" in new:
        new["Smoking"] = smoking_after_price_rise(old["Smoking"], price_increase, elasticity)
    if "Overweight" in new:
        new["Overweight"] = max(0.0, old["Overweight"] - overweight_cut)
    if "Inactive" in new:
        new["Inactive"] = max(0.0, old["Inactive"] - inactive_cut)
    before = predict_rate(params, row)
    changed = row.copy()
    for f in factors:
        changed[f] = new[f]
    after = predict_rate(params, changed)
    outside = [f for f in factors if new[f] < float(df[f].min())]
    return {"state": state, "price": price_increase, "elasticity": elasticity, "overweight_cut": overweight_cut,
            "inactive_cut": inactive_cut, "old": old, "new": new, "rate_before": before, "rate_after": after,
            "reduction": before - after, "contributions": {f: float(params[f]) * (old[f] - new[f]) for f in factors},
            "actual_rate": float(row["Rate"]), "outside": outside}


def _coef_draws(model, n, seed):
    """Random coefficient sets from a multivariate t distribution (the sampling distribution of OLS estimates)."""
    rng = np.random.default_rng(seed)
    mean = model.params.values
    z = rng.multivariate_normal(np.zeros(len(mean)), model.cov_params().values, size=n, method="cholesky")
    w = np.sqrt(model.df_resid / rng.chisquare(model.df_resid, size=n))
    return mean + z * w[:, None], rng


def _reduction_draws(df, model, state, price_increase, elasticity_range, overweight_cut, inactive_cut, n, seed):
    cols = list(model.params.index)
    row = _row_for(df, state)
    draws, rng = _coef_draws(model, n, seed)
    lo, hi = elasticity_range
    e = rng.uniform(lo, hi, size=n) if hi > lo else np.full(n, float(lo))
    s0 = float(row["Smoking"])
    s1 = np.maximum(0.0, s0 * (1.0 - (e / 10.0) * price_increase / 100.0))
    d_over = min(overweight_cut, float(row["Overweight"]))
    d_inact = min(inactive_cut, float(row["Inactive"]))
    return (draws[:, cols.index("Smoking")] * (s0 - s1) + draws[:, cols.index("Overweight")] * d_over
            + draws[:, cols.index("Inactive")] * d_inact)


def scenario_uncertainty(df, model, state, price_increase=0.0, elasticity=ELASTICITY, overweight_cut=0.0,
                         inactive_cut=0.0, n=MC_DRAWS, seed=MC_SEED, elasticity_range=None):
    """95% interval of the predicted fall in the rate, from random draws of the coefficients (their estimated
    covariance) and of the elasticity (uniform over the group's range). Not a forecast: model uncertainty only."""
    lo, hi = elasticity_range or (min(ELASTICITY_UNCERTAIN[0], elasticity), max(ELASTICITY_UNCERTAIN[1], elasticity))
    red = _reduction_draws(df, model, state, price_increase, (lo, hi), overweight_cut, inactive_cut, n, seed)
    q = np.percentile(red, [2.5, 50, 97.5])
    return {"low": float(q[0]), "median": float(q[1]), "high": float(q[2]), "n": n, "seed": seed,
            "elasticity_range": (float(lo), float(hi))}


def uncertainty_curve(df, model, state, prices=range(0, 101, 5), n=MC_DRAWS, seed=MC_SEED):
    """Median and 95% interval of the predicted fall in the rate, price rise only, for each price increase."""
    rows = []
    for p in prices:
        u = scenario_uncertainty(df, model, state, p, n=n, seed=seed, elasticity_range=ELASTICITY_UNCERTAIN)
        rows.append({"Price increase (%)": p, "Reduction, median": u["median"], "Reduction, low (2.5%)": u["low"],
                     "Reduction, high (97.5%)": u["high"]})
    return pd.DataFrame(rows)


def verification_new(df, model, state="Alaska", price=20.0):
    """Checks of the new parts (are they computed correctly?)."""
    params = model.params
    factors = _factors(params)
    # 1. a scenario with no Overweight / Inactive cut is the price-only simulation of the textbook part
    d1 = max(abs(simulate_scenario(df, params, s, price, ELASTICITY)["reduction"]
                 - simulate_policy(df, params, s, price, ELASTICITY)["reduction"]) for s in df["State"])
    # 2. the avoidable amounts add up to the change of the model's own prediction when all factors move to the benchmark
    bench = benchmark_values(df, factors)
    d2 = 0.0
    for _, row in df.iterrows():
        moved = row.copy()
        for f in factors:
            moved[f] = min(float(row[f]), bench[f])
        d2 = max(d2, abs(risk_gap(df, model, row["State"])["total"] - (predict_rate(params, row) - predict_rate(params, moved))))
    # 3. the random-draw interval agrees with the exact t interval when the elasticity is fixed
    u = scenario_uncertainty(df, model, state, price, elasticity_range=(ELASTICITY, ELASTICITY))
    ds = float(_row_for(df, state)["Smoking"]) - smoking_after_price_rise(float(_row_for(df, state)["Smoking"]), price, ELASTICITY)
    ci = model.conf_int().loc["Smoking"].values
    exact = (ds * ci[0], ds * ci[1])
    d3 = max(abs(u["low"] - exact[0]) / exact[0], abs(u["high"] - exact[1]) / exact[1])
    # 4. the benchmarks lie inside the observed range (no extrapolation)
    inside = all(float(df[f].min()) <= bench[f] <= float(df[f].max()) for f in factors)
    return {"scenario_equals_policy": d1, "avoidable_additivity": d2, "mc_low": u["low"], "mc_high": u["high"],
            "exact_low": float(exact[0]), "exact_high": float(exact[1]), "mc_relative_difference": float(d3),
            "benchmarks_inside_range": bool(inside)}


def hr(ch="-"):
    return ch * 74


def _wrap(text, width=96):
    return textwrap.fill(text, width=width, initial_indent="  ", subsequent_indent="  ")


def _terms(params, values):
    """'-39.2354 + 2.6989(26.10) + ...' : the regression equation with numbers put in."""
    text = f"{params['const']:.4f}"
    for p in params.index:
        if p != "const":
            text += f" {'+' if params[p] >= 0 else '-'} {abs(params[p]):.4f}({values[p]:.2f})"
    return text


def _equation_symbols(params):
    names = [p for p in params.index if p != "const"]
    return "Rate = b0 + " + " + ".join(f"b{k + 1}({p})" for k, p in enumerate(names))


def _range_warnings(df, values):
    lines = []
    for name, val in values.items():
        lo, hi = float(df[name].min()), float(df[name].max())
        if val < lo or val > hi:
            lines.append(f"WARNING: {name} = {val:.1f}% is outside the range seen in the data ({lo:.1f}% to {hi:.1f}%); "
                         "the model extrapolates, so the result is less reliable.")
    return lines


def policy_report(df, params, sim):
    """Answer / Calculation Steps / Summary for a cigarette price increase (the layout asked for in class)."""
    row = df[df["State"] == sim["state"]].iloc[0]
    base = {p: float(row[p]) for p in params.index if p != "const"}
    after = dict(base)
    after["Smoking"] = sim["smoking_after"]
    e, price = sim["elasticity"], sim["price"]
    frac = (e / 10.0) * (price / 100.0)
    lines = ["Answer:",
             f"  Predicted heart disease rate in {sim['state']} after a {price:g}% cigarette price increase = {sim['rate_after']:.1f}",
             f"  Before the price increase: {sim['rate_before']:.1f}     Reduction: {sim['reduction']:.1f}"
             f"     (actual rate in the file: {sim['actual_rate']:.1f})",
             "", "Calculation Steps:",
             "  First, convert the price increase to a decimal and find the relative fall in smoking",
             f"    p = P/100 = {price:g}/100 = {price / 100:g}",
             f"    relative fall = (e/10) x p = ({e:g}/10) x {price / 100:g} = {frac:.4g}",
             "  Then find the new smoking percentage" + (" (it cannot go below 0)" if frac >= 1 else ""),
             f"    Smoking_new = Smoking x (1 - relative fall) = {base['Smoking']:.2f} x (1 - {frac:.4g}) = {sim['smoking_after']:.2f}",
             "  Then put the values into the regression equation (Overweight and Inactive stay fixed)",
             f"    {_equation_symbols(params)}",
             f"    Before: Rate = {_terms(params, base)} = {sim['rate_before']:.1f}",
             f"    After:  Rate = {_terms(params, after)} = {sim['rate_after']:.1f}",
             "", "Summary:",
             _wrap(f"Using the 1998 CDC data, the model predicts a heart disease rate of {sim['rate_before']:.1f} for {sim['state']}. "
                   f"If cigarette prices rose by {price:g}% and cigarette use fell by {e:g}% for every 10% rise in price, smoking would fall "
                   f"from {sim['smoking_before']:.1f}% to {sim['smoking_after']:.1f}% of adults and the predicted rate would fall by "
                   f"{sim['reduction']:.1f}, to {sim['rate_after']:.1f}. This is a change in the model's prediction, not a forecast: "
                   "the data describe states, not people, and show association, not cause.")]
    if sim["outside_range"]:
        lines.append(f"WARNING: the new smoking value is below the lowest value in the data ({sim['smoking_min']:.1f}%); the model extrapolates.")
    return "\n".join(lines)


def prediction_report(df, params, smoking, overweight, inactive, state=None):
    """Answer / Calculation Steps / Summary for the predicted rate from the three risk-factor percentages."""
    values = {"Smoking": float(smoking), "Overweight": float(overweight), "Inactive": float(inactive)}
    values = {p: values[p] for p in params.index if p != "const"}
    rate = float(params["const"] + sum(params[p] * values[p] for p in values))
    who = f" for {state}" if state else ""
    lines = ["Answer:", f"  Predicted heart disease rate{who} = {rate:.1f}"]
    if state:
        lines.append(f"  (actual rate in the file: {float(df.loc[df['State'] == state, 'Rate'].iloc[0]):.1f})")
    parts = [f"{values[p]:.1f}% {n}" for p, n in [("Smoking", "of adults smoke"), ("Overweight", "are overweight"),
                                                  ("Inactive", "are physically inactive")] if p in values]
    lines += ["", "Calculation Steps:", "  Put the values into the regression equation",
              f"    {_equation_symbols(params)}",
              f"    Rate = {_terms(params, values)} = {rate:.1f}", "", "Summary:",
              _wrap("Using the 1998 CDC data, a state where " + ", ".join(parts) + f" has a predicted heart disease rate of {rate:.1f}. "
                    "This is association between states, not cause, and the unit of the rate is the one used in the file.")]
    lines += _range_warnings(df, values)
    return "\n".join(lines)


def gap_report(df, model, gap):
    """Answer / Calculation Steps / Summary for the risk gap of one state."""
    params = model.params
    q = gap["q"]
    items = gap["items"]
    pct = f"{q * 100:g}th percentile"
    lines = ["Answer:",
             f"  Predicted avoidable rate in {gap['state']} if Smoking, Overweight and Inactive reached the benchmark = {gap['total']:.1f}",
             f"  95% interval (coefficient uncertainty only): {gap['low']:.1f} to {gap['high']:.1f}"
             + (f"     Largest part: {gap['priority']} ({max(i['avoidable'] for i in items):.1f})" if gap["priority"] else ""),
             f"  Predicted rate now: {gap['rate_before']:.1f}     At the benchmark: {gap['rate_benchmark']:.1f}     (actual rate in the file: {gap['actual_rate']:.1f})",
             "", "Calculation Steps:",
             f"  First, find the benchmark of each risk factor: its {pct} over the 51 rows (lower is better)",
             "    " + "   ".join(f"{i['factor']} {i['benchmark']:.2f}" for i in items),
             "  Then find each gap = max(0, value of the state - benchmark)"]
    lines += [f"    {i['factor']}: {i['value']:.2f} - {i['benchmark']:.2f} = {i['gap']:.2f}" if i["gap"] > 0
              else f"    {i['factor']}: {i['value']:.2f} is at or better than {i['benchmark']:.2f}, so the gap is 0" for i in items]
    lines += ["  Then multiply each gap by its coefficient (the change of the predicted rate for one percentage point)"]
    lines += [f"    {i['factor']}: {i['coef']:.4f} x {i['gap']:.2f} = {i['avoidable']:.1f}" for i in items]
    lines += ["  Then add the amounts",
              f"    Total = " + " + ".join(f"{i['avoidable']:.1f}" for i in items) + f" = {gap['total']:.1f}",
              f"    Predicted rate at the benchmark = {gap['rate_before']:.1f} - {gap['total']:.1f} = {gap['rate_benchmark']:.1f}",
              "", "Summary:"]
    if gap["priority"]:
        top = max(items, key=lambda i: i["avoidable"])
        lines.append(_wrap(
            f"Using the 1998 CDC data, the model predicts that the rate of {gap['state']} ({gap['rate_before']:.1f}) would be about "
            f"{gap['total']:.1f} lower (95% interval {gap['low']:.1f} to {gap['high']:.1f}) if each risk factor were no worse than the "
            f"{pct} of the 51 rows. The largest part, {top['avoidable']:.1f}, comes from {top['factor']}, so {top['factor']} is the "
            "priority factor for this state. This compares the state with the data of the other states; it is not a forecast, and "
            "it shows association, not cause."))
    else:
        lines.append(_wrap(f"{gap['state']} is already at or better than the benchmark on every risk factor, so the model "
                           "predicts no avoidable rate against this benchmark."))
    return "\n".join(lines)


def scenario_report(df, model, sim, unc):
    """Answer / Calculation Steps / Summary for a multi-factor scenario with its uncertainty interval."""
    params = model.params
    old, new = sim["old"], sim["new"]
    e, price = sim["elasticity"], sim["price"]
    frac = (e / 10.0) * (price / 100.0)
    lo, hi = unc["elasticity_range"]
    lines = ["Answer:",
             f"  Predicted heart disease rate in {sim['state']} after the scenario = {sim['rate_after']:.1f}",
             f"  Before: {sim['rate_before']:.1f}     Reduction: {sim['reduction']:.1f}     "
             f"95% interval of the reduction: {unc['low']:.1f} to {unc['high']:.1f}     (actual rate in the file: {sim['actual_rate']:.1f})",
             "", "Calculation Steps:",
             f"  First, the cigarette price increase of {price:g}% lowers smoking",
             f"    relative fall = (e/10) x (P/100) = ({e:g}/10) x ({price:g}/100) = {frac:.4g}",
             f"    Smoking_new = Smoking x (1 - relative fall) = {old['Smoking']:.2f} x (1 - {frac:.4g}) = {new['Smoking']:.2f}",
             "  Then Overweight and Inactive are lowered by the number of percentage points chosen for the scenario",
             f"    Overweight_new = {old['Overweight']:.2f} - {sim['overweight_cut']:g} = {new['Overweight']:.2f}",
             f"    Inactive_new = {old['Inactive']:.2f} - {sim['inactive_cut']:g} = {new['Inactive']:.2f}",
             "  Then put the values into the regression equation",
             f"    {_equation_symbols(params)}",
             f"    Before: Rate = {_terms(params, old)} = {sim['rate_before']:.1f}",
             f"    After:  Rate = {_terms(params, new)} = {sim['rate_after']:.1f}",
             "  Then the contribution of each factor to the reduction = coefficient x change"]
    lines += [f"    {f}: {params[f]:.4f} x ({old[f]:.2f} - {new[f]:.2f}) = {sim['contributions'][f]:.1f}" for f in _factors(params)]
    lines += [_wrap(f"Finally, the uncertainty: {unc['n']:,} random sets of coefficients (from their estimated covariance, t distribution) "
                    f"and elasticities (uniform from {lo:g} to {hi:g}) were drawn with seed {unc['seed']}; the 2.5th and 97.5th "
                    f"percentiles of the reduction are {unc['low']:.1f} and {unc['high']:.1f} (median {unc['median']:.1f})."),
              "", "Summary:",
              _wrap(f"Using the 1998 CDC data, the model predicts a rate of {sim['rate_before']:.1f} for {sim['state']}. In this scenario "
                    f"(cigarette prices up {price:g}% with {e:g}% less cigarette use per 10% rise, and Overweight and Inactive each lowered "
                    f"by the stated percentage points) the predicted rate falls by {sim['reduction']:.1f}, to {sim['rate_after']:.1f}; "
                    f"the 95% interval of the fall is {unc['low']:.1f} to {unc['high']:.1f}. The percentage-point cuts are inputs chosen "
                    "for the scenario, not published effects, so this is a what-if comparison and not a forecast; the data describe "
                    "states, not people, and show association, not cause.")]
    if sim["outside"]:
        lines.append("WARNING: " + ", ".join(f"{f} ({new[f]:.1f}%)" for f in sim["outside"])
                     + " is below the lowest value in the data; the model extrapolates.")
    return "\n".join(lines)


def calculator_text(df, model, mode, state=None, price=0.0, elasticity=ELASTICITY, smoking=None, overweight=None,
                    inactive=None, overweight_cut=0.0, inactive_cut=0.0, quantile=BENCHMARK_QUANTILE):
    """One entry point for the calculator. mode: 'policy' (price rise), 'predict' (three percentages),
    'gap' (risk gap against the benchmark) or 'scenario' (price rise + cuts, with an interval). Raises ValueError."""
    params = getattr(model, "params", model)
    if mode == "policy":
        return policy_report(df, params, simulate_policy(df, params, state, price, elasticity))
    if mode == "predict":
        if None in (smoking, overweight, inactive):
            raise ValueError("Enter Smoking, Overweight and Inactive.")
        if min(smoking, overweight, inactive) < 0 or max(smoking, overweight, inactive) > 100:
            raise ValueError("Percentages must be between 0 and 100.")
        return prediction_report(df, params, smoking, overweight, inactive, state if state in set(df["State"]) else None)
    if mode in ("gap", "scenario") and not hasattr(model, "cov_params"):
        raise ValueError("This mode needs the fitted model, not only its coefficients.")
    if mode == "gap":
        return gap_report(df, model, risk_gap(df, model, state, quantile))
    if mode == "scenario":
        sim = simulate_scenario(df, params, state, price, elasticity, overweight_cut, inactive_cut)
        unc = scenario_uncertainty(df, model, state, price, elasticity, overweight_cut, inactive_cut)
        return scenario_report(df, model, sim, unc)
    raise ValueError("mode must be 'policy', 'predict', 'gap' or 'scenario'.")


def run_report(df, checks, outdir, plots=True, state="Alaska", price=20.0, elasticity=ELASTICITY,
               overweight_cut=EXAMPLE_CUT, inactive_cut=EXAMPLE_CUT, quantile=BENCHMARK_QUANTILE):
    os.makedirs(outdir, exist_ok=True)
    out = {}
    print(hr("="))
    print("EMPIRICAL MODEL OF HEART DISEASE RISK FACTORS  (state level, multiple regression)")
    print(hr("="))
    print("\nSTEP 1. DATA CHECK (is this the required file?)")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok, _ in checks):
        print("  WARNING: at least one check failed; confirm that the correct CDCHeartRisk.xlsx was used.")
    print(f"  Rows: {len(df)}   Columns: {', '.join(df.columns)}")
    desc = df[COLUMNS[1:]].describe().loc[["min", "max", "mean"]].T
    print("  Observed ranges (min, max, mean):")
    for c, r in desc.iterrows():
        print(f"    {c:12s} {r['min']:8.1f} {r['max']:8.1f} {r['mean']:8.1f}")
    desc.to_csv(os.path.join(outdir, "data_summary.csv"))

    print("\nSTEP 2. FULL MODEL (four predictors) and significance tests")
    full = fit_ols(df, ALL_PREDICTORS)
    ci = full.conf_int()
    tab = pd.DataFrame({"b": full.params, "std err": full.bse, "t": full.tvalues, "p": full.pvalues,
                        "CI low": ci[0], "CI high": ci[1]})
    print(tab.round(4).to_string())
    print(f"  R2 = {full.rsquared:.3f}   adjusted R2 = {full.rsquared_adj:.3f}   F = {full.fvalue:.2f} (p = {full.f_pvalue:.2e})   n = {int(full.nobs)}")
    tab.to_csv(os.path.join(outdir, "coefficients_full.csv"))
    keep = select_predictors(full)
    dropped = [p for p in ALL_PREDICTORS if p not in keep]
    print(f"  Kept (p < {ALPHA}): {', '.join(keep)}    Dropped: {', '.join(dropped) if dropped else 'none'}")

    print("\nSTEP 3. FINAL MODEL")
    fin = fit_ols(df, keep)
    ci2 = fin.conf_int()
    tab2 = pd.DataFrame({"b": fin.params, "std err": fin.bse, "t": fin.tvalues, "p": fin.pvalues,
                         "CI low": ci2[0], "CI high": ci2[1]})
    print(tab2.round(4).to_string())
    eq = " + ".join(f"{fin.params[p]:.2f} x {p}" for p in keep)
    print(f"  Rate = {fin.params['const']:.2f} + {eq}")
    print(f"  R2 = {fin.rsquared:.3f}   adjusted R2 = {fin.rsquared_adj:.3f}   F = {fin.fvalue:.2f}   AIC full {full.aic:.1f} vs final {fin.aic:.1f}")
    tab2.to_csv(os.path.join(outdir, "coefficients_final.csv"))
    std = standardized_coefficients(fin, df, keep)
    vif = {k: float(v) for k, v in vif_table(df, keep).items()}
    print("  Standardized coefficients:", {k: round(v, 2) for k, v in std.items()})
    print("  Variance inflation factors:", {k: round(float(v), 2) for k, v in vif.items()})
    from statsmodels.stats.stattools import jarque_bera
    jb = jarque_bera(fin.resid)
    print(f"  Residual normality (Jarque-Bera) p = {jb[1]:.3f}")
    pd.DataFrame({"standardized": std, "VIF": vif}).to_csv(os.path.join(outdir, "standardized_and_vif.csv"))

    print("\nSTEP 4. VERIFICATION (is the code right?)")
    ver = verification(df, fin, keep)
    print(f"  Normal equations (numpy) vs statsmodels: largest coefficient difference = {ver['max_coef_diff']:.1e}")
    print(f"  R2 recomputed by hand = {ver['r2_hand']:.6f}   statsmodels R2 = {ver['r2_statsmodels']:.6f}")
    print(f"  Sum of residuals = {ver['residual_sum']:.1e} (should be about 0)")
    print(f"  Hand calculation, Alaska: predicted rate = {ver['alaska_hand']:.1f}   (actual {ver['alaska_actual']:.1f})")
    t = ver["table"].copy()
    t["Abs"] = t["Difference"].abs()
    t = t.sort_values("Abs", ascending=False)
    print("  Largest differences between predicted and actual:")
    for _, r in t.head(5).iterrows():
        print(f"    {r['State']:22s} predicted {r['Predicted']:6.1f}  actual {r['Rate']:6.1f}  difference {r['Difference']:+6.1f}")
    print(f"  Smallest: " + ", ".join(f"{r['State']} ({r['Difference']:+.1f})" for _, r in t.tail(3).iterrows()))
    t.drop(columns="Abs").to_csv(os.path.join(outdir, "verification_by_state.csv"), index=False)

    print("\nSTEP 5. VALIDATION (leave-one-out cross-validation: states the model has not seen)")
    cv = loocv(df, keep)
    print(f"  {'':34s}{'RMSE':>8s}{'MAE':>8s}")
    print(f"  {'Model on the states it saw':34s}{cv['rmse_in']:8.1f}{cv['mae_in']:8.1f}")
    print(f"  {'Model on unseen states (LOOCV)':34s}{cv['rmse_loo']:8.1f}{cv['mae_loo']:8.1f}")
    print(f"  {'Baseline (predict the average)':34s}{cv['rmse_base']:8.1f}{cv['mae_base']:8.1f}")
    print(f"  R2 = {cv['r2']:.3f}   cross-validated Q2 = {cv['q2']:.3f}   (shortcut check, largest difference {cv['press_check']:.1e})")
    full_cv = loocv(df, ALL_PREDICTORS)
    print(f"  Full four-predictor model: Q2 = {full_cv['q2']:.3f}, RMSE (LOOCV) = {full_cv['rmse_loo']:.1f}")
    pd.DataFrame([
        ["Model, states it saw", cv["rmse_in"], cv["mae_in"]], ["Model, unseen states (LOOCV)", cv["rmse_loo"], cv["mae_loo"]],
        ["Baseline (average only)", cv["rmse_base"], cv["mae_base"]]], columns=["Model", "RMSE", "MAE"]
    ).to_csv(os.path.join(outdir, "validation_summary.csv"), index=False)
    pd.DataFrame({"R2": [cv["r2"]], "Q2": [cv["q2"]], "Q2 full": [full_cv["q2"]], "adj R2": [fin.rsquared_adj],
                  "adj R2 full": [full.rsquared_adj]}).to_csv(os.path.join(outdir, "fit_summary.csv"), index=False)
    p = df.copy()
    p["LOO_Pred"] = cv["pred"]
    p.to_csv(os.path.join(outdir, "loocv_by_state.csv"), index=False)

    print(f"\nSTEP 6. POLICY SIMULATION  ({price:g}% cigarette price increase in {state}, elasticity {elasticity:g}% per 10%)")
    sim = simulate_policy(df, fin.params, state, price, elasticity)
    print("\n".join("  " + line if line else "" for line in policy_report(df, fin.params, sim).splitlines()))

    print(f"\nSTEP 7. SENSITIVITY ANALYSIS ({state})")
    sens = sensitivity_table(df, fin.params, state)
    show = sens.pivot(index="Price increase (%)", columns="Elasticity (% per 10% price)", values="Predicted rate").round(1)
    print("  Predicted rate by price increase (rows) and elasticity (columns):")
    print(show.to_string())
    sens.to_csv(os.path.join(outdir, f"sensitivity_{state.replace(' ', '_')}.csv"), index=False)
    allp = all_states_policy(df, fin.params, elasticity=ELASTICITY)
    print("  All 51 rows, elasticity 4 (simple average, not population-weighted):")
    print(allp.round(1).to_string(index=False))
    allp.to_csv(os.path.join(outdir, "policy_all_states.csv"), index=False)

    out.update(full=full, final=fin, keep=keep, cv=cv, ver=ver, sim=sim, sens=sens, allp=allp, std=std, vif=vif)

    print(f"\nSTEP 8. RISK GAP ANALYSIS (our addition): how much of the predicted rate is avoidable? Benchmark = {quantile * 100:g}th percentile")
    bm = benchmark_values(df, keep, quantile)
    print("  Benchmarks (lower is better): " + ", ".join(f"{k} {v:.2f}" for k, v in bm.items()))
    gt = gap_table(df, fin, quantile)
    print("  The 8 rows with the largest avoidable predicted rate:")
    print(gt.head(8)[["State", "Actual rate", "Total avoidable", "Low (95%)", "High (95%)", "Priority factor"]].round(1).to_string(index=False))
    pri = gt["Priority factor"].value_counts()
    print("  Priority factor over the 51 rows: " + ", ".join(f"{k} {v}" for k, v in pri.items()))
    rho, rho_p = gap_ranking_check(df, fin, quantile)
    print(f"  Spearman rank correlation, avoidable rate vs actual rate: {rho:.2f} (descriptive; same data as the fit)")
    bs = benchmark_sensitivity(df, fin)
    print("  Does the benchmark choice matter? (10th, 25th and 50th percentile)")
    print(bs[["Benchmark quantile", "Mean avoidable", "Largest avoidable", "Largest in"]
             + [c for c in bs.columns if c.startswith("Priority:")]].round({"Benchmark quantile": 2, "Mean avoidable": 1, "Largest avoidable": 1}).to_string(index=False))
    gt.to_csv(os.path.join(outdir, "risk_gap_all_states.csv"), index=False)
    bs.to_csv(os.path.join(outdir, "risk_gap_benchmark_sensitivity.csv"), index=False)
    print("  Example, " + state + ":")
    print("\n".join("  " + line if line else "" for line in gap_report(df, fin, risk_gap(df, fin, state, quantile)).splitlines()))

    print(f"\nSTEP 9. MULTI-FACTOR SCENARIO WITH UNCERTAINTY (our addition): {state}")
    scen = simulate_scenario(df, fin.params, state, price, elasticity, overweight_cut, inactive_cut)
    unc = scenario_uncertainty(df, fin, state, price, elasticity, overweight_cut, inactive_cut)
    print("\n".join("  " + line if line else "" for line in scenario_report(df, fin, scen, unc).splitlines()))
    uc = uncertainty_curve(df, fin, state)
    print("  Price rise only, 95% interval of the fall in the rate (elasticity 3 to 5, fixed seed):")
    print(uc[uc["Price increase (%)"].isin([10, 20, 30, 50, 100])].round(1).to_string(index=False))
    uc.to_csv(os.path.join(outdir, f"uncertainty_{state.replace(' ', '_')}.csv"), index=False)

    print("\nSTEP 10. VERIFICATION OF THE NEW PARTS (is the new code right?)")
    vn = verification_new(df, fin, state, price)
    print(f"  Scenario with no Overweight/Inactive cut equals the price-only simulation, largest difference over 51 rows = {vn['scenario_equals_policy']:.1e}")
    print(f"  Avoidable amounts add up to the model's own change when every factor moves to the benchmark, largest difference = {vn['avoidable_additivity']:.1e}")
    print(f"  Random-draw interval with fixed elasticity: {vn['mc_low']:.2f} to {vn['mc_high']:.2f}; exact t interval: {vn['exact_low']:.2f} to {vn['exact_high']:.2f} "
          f"(relative difference {vn['mc_relative_difference']:.1%})")
    print(f"  Benchmarks inside the observed range (no extrapolation): {'yes' if vn['benchmarks_inside_range'] else 'NO'}")
    out.update(gap_table=gt, gap_bench=bs, scenario=scen, unc=unc, unc_curve=uc, verification_new=vn, rho=rho, bench=bm, quantile=quantile)

    print("\nLIMITS: the data describe states, not people; association, not cause; 1998 data; the price effect is a")
    print("literature value for cigarette use applied to the smoking percentage; the Overweight and Inactive cuts and the benchmark")
    print("are choices of the user, not published effects; the intervals show model uncertainty only; heart disease rate units are as given in the file.")
    if plots:
        try:
            make_figures(df, out, outdir, state)
            print(f"\nFigures and tables written to {outdir}")
        except ImportError:
            print("\n(matplotlib is not installed: figures skipped.)")
    return out


def make_figures(df, out, outdir, state="Alaska"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fin, cv, keep = out["final"], out["cv"], out["keep"]
    actual = df["Rate"].values
    # Figure 1: predicted vs actual
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    lo, hi = actual.min() - 8, actual.max() + 8
    for a, pv, title in [(ax[0], fin.fittedvalues.values, "States the model saw"), (ax[1], cv["pred"], "Leave-one-out (unseen states)")]:
        a.scatter(actual, pv, s=18, color="#1f4e79", alpha=0.85)
        a.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect prediction")
        for j in np.argsort(-np.abs(pv - actual))[:3]:
            a.annotate(df["State"].iloc[j], (actual[j], pv[j]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        a.set_title(title, fontsize=10)
        a.set_xlabel("Actual rate")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Predicted rate")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_predicted_vs_actual.png"), dpi=200)
    plt.close(fig)
    # Figure 2: sensitivity to the price increase for one state
    row = df[df["State"] == state].iloc[0]
    prices = np.arange(0, 101, 5)
    curves = {}
    for e in ELASTICITY_RANGE:
        sm_new = np.array([smoking_after_price_rise(row["Smoking"], p, e) for p in prices])
        curves[e] = fin.params["const"] + fin.params["Smoking"] * sm_new + fin.params["Overweight"] * row["Overweight"] + fin.params["Inactive"] * row["Inactive"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.fill_between(prices, curves[5.0], curves[3.0], color="#9ec5e8", alpha=0.6, label="elasticity 3% to 5% (assumed range)")
    ax.plot(prices, curves[4.0], color="#1f4e79", lw=2, label="elasticity 4% (Bader et al.)")
    ax.set_xlabel("Cigarette price increase (%)")
    ax.set_ylabel("Predicted rate")
    ax.set_title(f"Policy sensitivity: {state}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_price_sensitivity.png"), dpi=200)
    plt.close(fig)
    # Figure 3: standardized coefficients
    std = sorted(out["std"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ax.barh([k for k, _ in std], [v for _, v in std], color="#1f4e79")
    for i, (_, v) in enumerate(std):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("Standardized coefficient")
    ax.set_xlim(0, max(v for _, v in std) + 0.1)
    ax.set_title("Relative influence of each risk factor", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_risk_factor_ranking.png"), dpi=200)
    plt.close(fig)
    # Figure 4: reduction by price for all 51 rows
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    prices = np.arange(0, 101, 5)
    red = np.array([[simulate_policy(df, fin.params, s, p, ELASTICITY)["reduction"] for p in prices] for s in df["State"]])
    ax.fill_between(prices, red.min(axis=0), red.max(axis=0), color="#9ec5e8", alpha=0.6, label="lowest to highest of the 51 rows")
    ax.plot(prices, red.mean(axis=0), color="#1f4e79", lw=2, label="average of the 51 rows")
    ax.set_xlabel("Cigarette price increase (%)")
    ax.set_ylabel("Predicted fall in rate")
    ax.set_title("Predicted fall in the rate, elasticity 4%", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig4_policy_all_states.png"), dpi=200)
    plt.close(fig)
    # Figure 5: avoidable predicted rate by risk factor, the 12 rows with the largest total (our addition)
    gt = out["gap_table"].head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    left = np.zeros(len(gt))
    colors = {"Smoking": "#c0504d", "Overweight": "#1f4e79", "Inactive": "#7f9f3f"}
    for f in keep:
        v = gt[f"Avoidable: {f}"].values
        ax.barh(gt["State"], v, left=left, color=colors.get(f, "#888888"), label=f)
        left += v
    ax.set_xlabel("Avoidable predicted rate (benchmark: %gth percentile)" % (100 * out["quantile"]))
    ax.set_title("Where the avoidable rate comes from", fontsize=10)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig5_risk_gap.png"), dpi=200)
    plt.close(fig)
    # Figure 6: 95% interval of the fall in the rate for a price rise (our addition)
    uc = out["unc_curve"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.fill_between(uc["Price increase (%)"], uc["Reduction, low (2.5%)"], uc["Reduction, high (97.5%)"], color="#9ec5e8", alpha=0.6,
                    label="95% interval (coefficients + elasticity 3 to 5)")
    ax.plot(uc["Price increase (%)"], uc["Reduction, median"], color="#1f4e79", lw=2, label="median")
    ax.set_xlabel("Cigarette price increase (%)")
    ax.set_ylabel("Predicted fall in rate")
    ax.set_title(f"Uncertainty of the policy effect: {state}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig6_uncertainty.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- command line
def find_data(arg):
    if arg:
        return arg
    for name in ("CDCHeartRisk.xlsx", "CDC_Heart_Risk_Copy.xlsx", "cdc_heart_clean.csv"):
        if os.path.exists(name):
            return name
    sys.exit("Data file not found. Put CDCHeartRisk.xlsx in this folder or use --data PATH.")


def main():
    ap = argparse.ArgumentParser(description="State-level empirical model of heart disease risk factors (1998 CDC data).")
    ap.add_argument("--data", help="path to CDCHeartRisk.xlsx (or the cleaned csv)")
    ap.add_argument("--state", default="Alaska", help="state for the policy simulation (default Alaska)")
    ap.add_argument("--price", type=float, default=20.0, help="cigarette price increase in percent (default 20)")
    ap.add_argument("--elasticity", type=float, default=ELASTICITY, help="percent fall in smoking per 10 percent price rise (default 4)")
    ap.add_argument("--outdir", default="results", help="folder for tables and figures")
    ap.add_argument("--no-plots", action="store_true", help="skip the figures")
    ap.add_argument("--list-states", action="store_true", help="print the valid state names and stop")
    ap.add_argument("--overweight-cut", type=float, default=EXAMPLE_CUT, help="scenario: lower Overweight by this many percentage points (default 2)")
    ap.add_argument("--inactive-cut", type=float, default=EXAMPLE_CUT, help="scenario: lower Inactive by this many percentage points (default 2)")
    ap.add_argument("--benchmark", type=float, default=BENCHMARK_QUANTILE, help="risk gap: benchmark quantile, 0.25 = best quartile (default)")
    ap.add_argument("--gap", action="store_true", help="print the risk gap of --state (Answer, Calculation Steps, Summary) and stop")
    ap.add_argument("--scenario", action="store_true", help="print the multi-factor scenario of --state with its 95%% interval and stop")
    ap.add_argument("--predict", nargs=3, type=float, metavar=("SMOKING", "OVERWEIGHT", "INACTIVE"),
                    help="print the predicted rate for these three percentages (Answer, Calculation Steps, Summary) and stop")
    args = ap.parse_args()
    path = find_data(args.data)
    try:
        df, checks = load_data(path)
    except Exception as e:
        sys.exit(f"Could not read the data file: {e}")
    if args.list_states:
        print("\n".join(df["State"]))
        return
    if args.predict:
        try:
            print(calculator_text(df, fit_ols(df, ["Smoking", "Overweight", "Inactive"]).params, "predict",
                                  smoking=args.predict[0], overweight=args.predict[1], inactive=args.predict[2]))
        except ValueError as e:
            sys.exit(f"Input error: {e}")
        return
    final = fit_ols(df, ["Smoking", "Overweight", "Inactive"])
    if args.gap or args.scenario:
        try:
            print(calculator_text(df, final, "gap" if args.gap else "scenario", state=args.state, price=args.price,
                                  elasticity=args.elasticity, overweight_cut=args.overweight_cut,
                                  inactive_cut=args.inactive_cut, quantile=args.benchmark))
        except ValueError as e:
            sys.exit(f"Input error: {e}")
        return
    try:
        simulate_scenario(df, final.params, args.state, args.price, args.elasticity, args.overweight_cut, args.inactive_cut)
        benchmark_values(df, ["Smoking"], args.benchmark)
    except ValueError as e:
        sys.exit(f"Input error: {e}")
    print(f"Data file: {path}\n")
    run_report(df, checks, args.outdir, plots=not args.no_plots, state=args.state, price=args.price, elasticity=args.elasticity,
               overweight_cut=args.overweight_cut, inactive_cut=args.inactive_cut, quantile=args.benchmark)


if __name__ == "__main__":
    main()
