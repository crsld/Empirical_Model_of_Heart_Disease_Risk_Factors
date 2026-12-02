"""Backend: serves the heart disease model results to the frontend.

It reuses heart_disease_model.py (the same code as the Colab notebook), so the web page can only
show numbers that the program really computes. Run from the project folder:
    python backend/app.py
"""
import os
import sys
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import heart_disease_model as hdm  # noqa: E402

DATA_FILE = os.path.join(ROOT, "data", "CDCHeartRisk.xlsx")
RESULTS_DIR = os.path.join(ROOT, "results")
FRONTEND_DIR = os.path.join(ROOT, "frontend")

app = Flask(__name__, static_folder=None)
CORS(app)  # lets the page work even if it is opened from another port (for example Live Server)

# Load and fit once, when the server starts (the data has only 51 rows, so this is instant).
df, checks = hdm.load_data(DATA_FILE)
full = hdm.fit_ols(df, hdm.ALL_PREDICTORS)
keep = hdm.select_predictors(full)
final = hdm.fit_ols(df, keep)
cv = hdm.loocv(df, keep)

# CSV tables from Colab / the .py (results folder) that the page may show.
TABLES = {"coefficients_final", "coefficients_full", "validation_summary", "fit_summary", "verification_by_state",
          "loocv_by_state", "sensitivity_Alaska", "policy_all_states", "standardized_and_vif", "data_summary",
          "risk_gap_all_states", "risk_gap_benchmark_sensitivity", "uncertainty_Alaska"}


@app.get("/api/health")
def health():
    return jsonify(ok=True, rows=len(df), data_checks_passed=all(ok for _, ok, _ in checks))


@app.get("/api/model")
def model():
    """The fitted model: equation, coefficients, fit and validation numbers."""
    return jsonify(
        predictors=keep,
        dropped=[p for p in hdm.ALL_PREDICTORS if p not in keep],
        coefficients={k: float(v) for k, v in final.params.items()},
        p_values={k: float(v) for k, v in final.pvalues.items()},
        r2=float(final.rsquared), adj_r2=float(final.rsquared_adj),
        q2=float(cv["q2"]), rmse_loo=float(cv["rmse_loo"]), rmse_baseline=float(cv["rmse_base"]),
        n=int(len(df)), data_checks=[{"check": c, "passed": bool(ok), "detail": d} for c, ok, d in checks],
    )


@app.get("/api/states")
def states():
    ranges = {c: [float(df[c].min()), float(df[c].max())] for c in ["Smoking", "Overweight", "Inactive"]}
    rows = df[["State", "Smoking", "Overweight", "Inactive", "Rate"]].to_dict(orient="records")
    return jsonify(states=list(df["State"]), rows=rows, observed_ranges=ranges)


@app.post("/api/calculate")
def calculate():
    """Body: {mode: 'policy'|'predict'|'gap'|'scenario', state, price, elasticity, smoking, overweight, inactive,
    overweight_cut, inactive_cut, quantile}."""
    b = request.get_json(force=True, silent=True) or {}
    mode = b.get("mode")
    try:
        elasticity = float(b.get("elasticity") if b.get("elasticity") not in (None, "") else hdm.ELASTICITY)
        quantile = float(b.get("quantile") if b.get("quantile") not in (None, "") else hdm.BENCHMARK_QUANTILE)
        text = hdm.calculator_text(
            df, final, mode, state=b.get("state"), price=float(b.get("price") or 0), elasticity=elasticity,
            smoking=_num(b.get("smoking")), overweight=_num(b.get("overweight")), inactive=_num(b.get("inactive")),
            overweight_cut=float(b.get("overweight_cut") or 0), inactive_cut=float(b.get("inactive_cut") or 0), quantile=quantile)
        out = {"text": text}
        if mode == "gap":
            g = hdm.risk_gap(df, final, b.get("state"), quantile)
            out["numbers"] = {"total": g["total"], "low": g["low"], "high": g["high"], "priority": g["priority"],
                              "avoidable": {i["factor"]: i["avoidable"] for i in g["items"]}}
        if mode == "scenario":
            s = hdm.simulate_scenario(df, final.params, b.get("state"), float(b.get("price") or 0), elasticity,
                                      float(b.get("overweight_cut") or 0), float(b.get("inactive_cut") or 0))
            u = hdm.scenario_uncertainty(df, final, b.get("state"), float(b.get("price") or 0), elasticity,
                                         float(b.get("overweight_cut") or 0), float(b.get("inactive_cut") or 0))
            out["numbers"] = {"rate_before": s["rate_before"], "rate_after": s["rate_after"], "reduction": s["reduction"],
                              "low": u["low"], "high": u["high"], "median": u["median"], "contributions": s["contributions"]}
        if mode == "policy":
            sim = hdm.simulate_policy(df, final.params, b.get("state"), float(b.get("price") or 0),
                                      float(b.get("elasticity") or hdm.ELASTICITY))
            out["numbers"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in sim.items()
                              if not hasattr(v, "shape")}
        return jsonify(out)
    except (ValueError, KeyError) as e:
        return jsonify(error=str(e)), 400


def _num(x):
    return None if x in (None, "") else float(x)


@app.get("/api/results/<name>")
def results_table(name):
    if name not in TABLES:
        return jsonify(error="unknown table"), 404
    table = pd.read_csv(os.path.join(RESULTS_DIR, name + ".csv"))
    columns = ["" if str(c).startswith("Unnamed") else c for c in table.columns]
    return jsonify(columns=columns, rows=table.where(table.notna(), None).values.tolist())


@app.get("/figures/<path:filename>")
def figures(filename):
    return send_from_directory(RESULTS_DIR, filename)


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/<path:filename>")
def static_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
