#!/usr/bin/env python3
# safedata_pipeline.py
# End-to-end SafeData pipeline:
# 1) ML-assisted linkage attack (risk audit)
# 2) Adaptive privacy enhancer (novel)
# 3) Outputs + HTML report

import os, json, argparse, math, warnings
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def parse_dates(df, col="dob"):
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        df["birth_year"] = df[col].dt.year
        df["birth_month"] = df[col].dt.month
        df["birth_day"] = df[col].dt.day
    return df

def block_keys(df):
    # gender + zip prefix + year-of-birth (robust blockers)
    zblk = df["zip"].astype(str).str[:3] if "zip" in df.columns else ""
    yob = df["birth_year"].astype("Int64") if "birth_year" in df.columns else pd.Series([pd.NA]*len(df))
    g = df["gender"].astype(str) if "gender" in df.columns else ""
    return pd.DataFrame({"zip_blk": zblk, "yob": yob.astype(str), "gender": g})

def date_diff_days(a, b):
    a = pd.to_datetime(a, errors="coerce")
    b = pd.to_datetime(b, errors="coerce")
    if pd.isna(a) or pd.isna(b): return 9999
    return abs((a - b).days)

def feature_table(micro, aux, pairs):
    rows = []
    for (i, j) in pairs:
        A, B = micro.iloc[i], aux.iloc[j]
        zip_exact = int(str(A.get("zip","")) == str(B.get("zip","")))
        zip_prefix_eq = int(str(A.get("zip",""))[:3] == str(B.get("zip",""))[:3])
        ageA, ageB = A.get("age", np.nan), B.get("age", np.nan)
        try: age_diff = abs(int(ageA) - int(ageB))
        except: age_diff = 99
        ddiff = date_diff_days(A.get("dob", pd.NaT), B.get("dob", pd.NaT))
        gender_eq = int(str(A.get("gender","")) == str(B.get("gender","")))
        rows.append([i, j, zip_exact, zip_prefix_eq, age_diff, ddiff, gender_eq])
    ft = pd.DataFrame(rows, columns=[
        "i_micro","j_aux","zip_exact","zip_prefix_eq","age_diff","dob_day_diff","gender_eq"
    ])
    return ft

def laplace_noise(scale, size):
    # simple Laplace for DP-ish numeric perturbation
    u = np.random.rand(size) - 0.5
    return -scale * np.sign(u) * np.log(1 - 2*abs(u) + 1e-12)

# -----------------------------
# Model loading / training
# -----------------------------
def get_model(X, y, model_path=None, retrain=False):
    """
    Returns (model, was_trained). If model_path exists and retrain=False, loads it.
    Otherwise trains a RandomForest and (if path given) saves it.
    """
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    if model_path and os.path.exists(model_path) and not retrain:
        model = joblib.load(model_path)
        return model, False

    # Train new model
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, roc_auc_score

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y if y.sum()>0 and y.sum()<len(y) else None
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    # quick eval (if labels exist)
    metrics = {}
    try:
        proba = model.predict_proba(X_test)[:,1]
        pred = (proba >= 0.5).astype(int)
        from sklearn.metrics import precision_recall_fscore_support
        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(y_test, proba)
        except:
            auc = float("nan")
        metrics.update({"precision": float(p), "recall": float(r), "f1": float(f1), "auc": float(auc)})
    except Exception:
        pass

    if model_path:
        ensure_dir(os.path.dirname(model_path) or ".")
        import joblib
        joblib.dump(model, model_path)

    return model, True

# -----------------------------
# Adaptive privacy (novelty)
# -----------------------------
def protect_microdata(micro, risk_scores, epsilon=3.0):
    """
    Column-level, risk-adaptive transformations:
      - High risk (>=0.90): strong generalization/suppression
      - Medium risk (>=0.75): moderate generalization/noise
      - Low risk: pass-through
    DOB generalization, ZIP truncation, age Laplace noise (epsilon controls scale)
    """
    out = micro.copy()

    # Working columns
    if "dob" in out.columns:
        out["dob"] = pd.to_datetime(out["dob"], errors="coerce")
    if "zip" in out.columns:
        out["zip"] = out["zip"].astype(str)

    # scales
    # Laplace scale ~ sensitivity/epsilon. Here sensitivity≈2 years for age; tune as needed.
    lap_scale = 2.0 / max(epsilon, 1e-6)

    for idx, r in enumerate(risk_scores):
        # default: keep as is
        # medium risk
        if r >= 0.75 and r < 0.90:
            # DOB -> YYYY-MM
            if "dob" in out.columns and not pd.isna(out.at[idx, "dob"]):
                dt = out.at[idx, "dob"]
                out.at[idx, "dob"] = pd.to_datetime(f"{int(dt.year)}-{int(dt.month):02d}-01", errors="coerce")
            # ZIP -> first 4
            if "zip" in out.columns and isinstance(out.at[idx,"zip"], str):
                out.at[idx, "zip"] = out.at[idx, "zip"][:4] + "X"
            # Age -> small Laplace noise ±1-ish
            if "age" in out.columns and pd.notna(out.at[idx,"age"]):
                try:
                    v = float(out.at[idx,"age"])
                    out.at[idx,"age"] = max(0, round(v + laplace_noise(lap_scale, 1)[0]))
                except: pass

        # high risk
        if r >= 0.90:
            # Suppress last name
            if "last_name" in out.columns:
                out.at[idx, "last_name"] = None
            # DOB -> YYYY (coarse)
            if "dob" in out.columns and not pd.isna(out.at[idx, "dob"]):
                dt = out.at[idx, "dob"]
                out.at[idx, "dob"] = pd.to_datetime(f"{int(dt.year)}-01-01", errors="coerce")
            # ZIP -> first 3
            if "zip" in out.columns and isinstance(out.at[idx,"zip"], str):
                out.at[idx, "zip"] = out.at[idx, "zip"][:3] + "XX"
            # Age -> stronger noise
            if "age" in out.columns and pd.notna(out.at[idx,"age"]):
                try:
                    v = float(out.at[idx,"age"])
                    out.at[idx,"age"] = max(0, round(v + laplace_noise(2*lap_scale, 1)[0]))
                except: pass

    return out

# -----------------------------
# Report (NEW AND IMPROVED)
# -----------------------------
def write_report(outdir, meta):
    """Generates a comprehensive, modern HTML report."""
    
    # --- Prepare dynamic values for the template ---
    reid_p = (meta.get('n_reidentified', 0) / meta.get('n_micro', 1)) if meta.get('n_micro', 0) > 0 else 0
    reid_percentage = round(reid_p * 100, 1)
    
    # For the SVG donut chart arc
    circumference = 2 * math.pi * 20 # 2 * pi * radius
    reid_percentage_arc = reid_p * circumference
    arc_remainder = circumference - reid_percentage_arc

    # Model status text
    model_status_text = "trained" if meta.get('model_trained') else "loaded from file"

    # --- Build the risk distribution bar chart HTML ---
    risk_counts = meta.get('risk_counts', {})
    total_risk_records = sum(risk_counts.values()) or 1
    
    risk_bars = []
    bar_styles = {
        "low": "background-color: var(--success-color);",
        "medium": "background-color: var(--warning-color);",
        "high": "background-color: var(--danger-color);"
    }
    for tier in ["low", "medium", "high"]:
        count = risk_counts.get(tier, 0)
        percentage = round((count / total_risk_records) * 100)
        bar_html = f"""
        <div style="display: flex; align-items: center; margin-bottom: 8px;">
            <div style="width: 100px; font-weight: 500;">{tier.capitalize()}</div>
            <div style="flex-grow: 1; background: var(--light-gray); border-radius: 4px; overflow: hidden;">
                <div style="width: {percentage}%; {bar_styles[tier]} text-align: right; padding: 4px 8px; color: white; min-width: 30px;">
                    {percentage}%
                </div>
            </div>
            <div style="width: 80px; text-align: right; font-family: monospace; color: #6c757d;">{count:,}</div>
        </div>
        """
        risk_bars.append(bar_html)

    risk_distribution_html = "\n".join(risk_bars)

    # Sanitize model metrics to avoid errors if they don't exist
    model_metrics = meta.get('model_metrics', {})
    metrics_safe = {
        "auc": model_metrics.get('auc', 0.0),
        "precision@thr": model_metrics.get('precision@thr', 0.0),
        "recall@thr": model_metrics.get('recall@thr', 0.0),
        "f1@thr": model_metrics.get('f1@thr', 0.0),
    }

    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>SafeData — Risk & Utility Report</title>
        <style>
            :root {{
                --bg-color: #f8f9fa;
                --card-bg: #ffffff;
                --text-color: #343a40;
                --heading-color: #212529;
                --primary-color: #007bff;
                --success-color: #28a745;
                --warning-color: #ffc107;
                --danger-color: #dc3545;
                --light-gray: #e9ecef;
                --border-color: #dee2e6;
                --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
                --border-radius: 12px;
                --box-shadow: 0 4px 8px rgba(0,0,0,0.05);
            }}
            body {{ font-family: var(--font-family); background-color: var(--bg-color); color: var(--text-color); margin: 0; padding: 24px; }}
            .container {{ max-width: 960px; margin: auto; }}
            header {{ text-align: center; margin-bottom: 32px; }}
            header h1 {{ color: var(--heading-color); margin: 0; font-size: 2.25rem; }}
            header .subtitle {{ font-size: 1rem; color: #6c757d; }}
            .card {{ background: var(--card-bg); border-radius: var(--border-radius); box-shadow: var(--box-shadow); padding: 24px; margin-bottom: 24px; }}
            h2 {{ color: var(--heading-color); margin-top: 0; margin-bottom: 16px; font-size: 1.5rem; border-bottom: 1px solid var(--border-color); padding-bottom: 8px; }}
            .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 24px; }}
            .stat-card {{ text-align: center; padding: 20px; background: #fdfdff; border: 1px solid var(--border-color); border-radius: var(--border-radius); }}
            .stat-card .value {{ font-size: 2.5rem; font-weight: 700; color: var(--primary-color); }}
            .stat-card .label {{ font-size: 1rem; color: #6c757d; margin-top: 8px; }}
            .chart-container {{ position: relative; width: 150px; height: 150px; margin: 0 auto; }}
            .chart-container .chart-value {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); font-size: 2rem; font-weight: 700; }}
            .donut-chart {{ transform: rotate(-90deg); }}
            .donut-chart circle {{ fill: none; stroke-width: 12; }}
            .donut-chart .background {{ stroke: var(--light-gray); }}
            .donut-chart .foreground {{ stroke: var(--danger-color); stroke-dasharray: {reid_percentage_arc} {arc_remainder}; transition: stroke-dasharray 1s ease-in-out; }}
            .metric-list {{ list-style-type: none; padding: 0; }}
            .metric-list li {{ display: flex; justify-content: space-between; align-items: center; padding: 12px 0; border-bottom: 1px solid var(--light-gray); }}
            .metric-list li:last-child {{ border-bottom: none; }}
            .metric-list .metric-name {{ font-weight: 500; }}
            .metric-list .metric-value {{ font-weight: 700; font-size: 1.1rem; color: var(--primary-color); }}
            .metric-list .metric-help {{ font-size: 0.85rem; color: #6c757d; margin-top: 2px; }}
            .privacy-table {{ width: 100%; border-collapse: collapse; margin-top: 16px; }}
            .privacy-table th, .privacy-table td {{ border: 1px solid var(--border-color); padding: 12px; text-align: left; }}
            .privacy-table th {{ background-color: #f8f9fa; }}
            .tag {{ padding: 4px 8px; border-radius: 6px; font-weight: 700; font-size: 0.9rem; color: #fff; }}
            .tag.low {{ background-color: var(--success-color); }}
            .tag.medium {{ background-color: var(--warning-color); color: #212529; }}
            .tag.high {{ background-color: var(--danger-color); }}
            .file-list {{ list-style: none; padding: 0; }}
            .file-list li {{ background-color: #f8f9fa; border: 1px solid var(--border-color); border-radius: 8px; padding: 12px; margin-bottom: 8px; font-family: monospace; }}
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <h1>SafeData Report</h1>
                <p class="subtitle">Risk Analysis & Privacy Enhancement | Generated: {meta.get('run_datetime')}</p>
            </header>

            <div class="card">
                <h2>Executive Summary</h2>
                <div class="grid">
                    <div class="stat-card">
                        <div class="chart-container">
                            <svg width="150" height="150" viewBox="0 0 50 50" class="donut-chart">
                                <circle class="background" cx="25" cy="25" r="20"></circle>
                                <circle class="foreground" cx="25" cy="25" r="20"></circle>
                            </svg>
                            <div class="chart-value" style="color: var(--danger-color);">{reid_percentage}%</div>
                        </div>
                        <div class="label">of Records Re-identified</div>
                        <p style="font-size:0.9rem; color: #6c757d;">{meta.get('n_reidentified'):,} out of {meta.get('n_micro'):,} records were linked to the auxiliary dataset.</p>
                    </div>
                    <div class="stat-card">
                        <div class="value" style="color: var(--success-color);">{meta.get('precision_reid', 0.0):.1%}</div>
                        <div class="label">Re-identification Precision</div>
                        <p style="font-size:0.9rem; color: #6c757d;">Of the records flagged as re-identified, this many were confirmed as correct via ground truth.</p>
                    </div>
                     <div class="stat-card">
                        <div class="value">{meta.get('n_pairs'):,}</div>
                        <div class="label">Candidate Pairs Analyzed</div>
                        <p style="font-size:0.9rem; color: #6c757d;">Blocking reduced potential comparisons to this number, from a possible {meta.get('n_micro', 0) * meta.get('n_aux', 0):,} combinations.</p>
                    </div>
                </div>
            </div>

            <div class="card">
                <h2>Risk Score Distribution</h2>
                <p>Each record in the microdata was assigned a risk score. The chart below shows how many records fall into each risk category based on these scores.</p>
                {risk_distribution_html}
                <div style="display: flex; justify-content: space-around; font-size: 0.9em; margin-top: 10px; flex-wrap: wrap;">
                    <span style="padding: 5px;"><span class="tag low">Low Risk</span> &lt; 0.75</span>
                    <span style="padding: 5px;"><span class="tag medium">Medium Risk</span> 0.75 - 0.90</span>
                    <span style="padding: 5px;"><span class="tag high">High Risk</span> &ge; 0.90</span>
                </div>
            </div>
            
            <div class="card">
                <h2>Model Performance</h2>
                <p>The linkage model's performance on the test data. Model was <strong>{model_status_text}</strong> for this run.</p>
                <ul class="metric-list">
                    <li>
                        <div>
                            <div class="metric-name">AUC (Area Under Curve)</div>
                            <div class="metric-help">Overall model quality. 1.0 is perfect.</div>
                        </div>
                        <div class="metric-value">{metrics_safe['auc']:.4f}</div>
                    </li>
                    <li>
                        <div>
                            <div class="metric-name">Precision @ Threshold</div>
                            <div class="metric-help">Of predicted links, how many were correct?</div>
                        </div>
                        <div class="metric-value">{metrics_safe['precision@thr']:.4f}</div>
                    </li>
                    <li>
                        <div>
                            <div class="metric-name">Recall @ Threshold</div>
                            <div class="metric-help">Of all true links, how many did we find?</div>
                        </div>
                        <div class="metric-value">{metrics_safe['recall@thr']:.4f}</div>
                    </li>
                     <li>
                        <div>
                            <div class="metric-name">F1-Score @ Threshold</div>
                            <div class="metric-help">A balance of Precision and Recall.</div>
                        </div>
                        <div class="metric-value">{metrics_safe['f1@thr']:.4f}</div>
                    </li>
                </ul>
            </div>

            <div class="card">
                <h2>Adaptive Privacy Actions (ε={meta.get('epsilon')})</h2>
                <p>Based on the risk scores, the following privacy-enhancing transformations were applied to the microdata.</p>
                <table class="privacy-table">
                    <thead><tr><th>Risk Tier</th><th>Score</th><th>Actions Taken</th></tr></thead>
                    <tbody>
                        <tr><td><span class="tag high">High Risk</span></td><td>&ge; 0.90</td><td><strong>Suppressed</strong> Last Name, <strong>Generalized</strong> DOB to Year and ZIP to 3-digits, applied <strong>stronger</strong> noise to Age.</td></tr>
                        <tr><td><span class="tag medium">Medium Risk</span></td><td>0.75 - 0.90</td><td><strong>Generalized</strong> DOB to Month and ZIP to 4-digits, applied <strong>standard</strong> noise to Age.</td></tr>
                        <tr><td><span class="tag low">Low Risk</span></td><td>&lt; 0.75</td><td>No changes applied to preserve data utility.</td></tr>
                    </tbody>
                </table>
            </div>

            <div class="card">
                <h2>Generated Files</h2>
                <ul class="file-list">
                    <li><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-right: 8px;"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line><polyline points="10 9 9 9 8 9"></polyline></svg>reidentified_records.csv</li>
                    <li><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-right: 8px;"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line><polyline points="10 9 9 9 8 9"></polyline></svg>protected_microdata.csv</li>
                    <li><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-right: 8px;"><polyline points="4 7 4 4 20 4 20 7"></polyline><line x1="9" y1="20" x2="15" y2="20"></line><line x1="12" y1="4" x2="12" y2="20"></line></svg>metrics.json</li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """
    with open(os.path.join(outdir, "report.html"), "w", encoding="utf-8") as f:
        f.write(html)


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="SafeData pipeline: linkage risk audit + adaptive privacy")
    ap.add_argument("--micro", required=True, help="Path to microdata CSV (anonymised). Columns suggested: person_id, first_name, last_name, gender, zip, dob, age")
    ap.add_argument("--aux", required=True, help="Path to auxiliary CSV (ground truth or external registry). Suggest columns: person_id, gender, zip, dob, age, [sensitive fields]")
    ap.add_argument("--outdir", default="outputs", help="Output directory")
    ap.add_argument("--model", default="linkage_attack_model.joblib", help="Path to save/load model")
    ap.add_argument("--retrain", action="store_true", help="Force retraining even if model file exists")
    ap.add_argument("--threshold", type=float, default=None, help="Decision threshold for match probability (0-1). If not set, uses 98th percentile of scores.")
    ap.add_argument("--epsilon", type=float, default=3.0, help="Privacy noise level (bigger = less noise)")
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)

    # Load
    micro = pd.read_csv(args.micro)
    aux = pd.read_csv(args.aux)

    # Parse DOB and derive Y/M/D for blocking
    micro = parse_dates(micro, "dob")
    aux   = parse_dates(aux, "dob")

    # Blocking
    mb = block_keys(micro)
    ab = block_keys(aux)
    aux_index = {}
    for ridx, row in ab.iterrows():
        key = (row["gender"], row["zip_blk"], row["yob"])
        aux_index.setdefault(key, []).append(ridx)

    pairs = []
    for i, row in mb.iterrows():
        key = (row["gender"], row["zip_blk"], row["yob"])
        cand = aux_index.get(key, [])
        for j in cand:
            pairs.append((i,j))

    # Feature engineering
    feats = feature_table(micro, aux, pairs)
    X = feats[["zip_exact","zip_prefix_eq","age_diff","dob_day_diff","gender_eq"]].to_numpy()

    # Labels for supervised training IF we have aligned person_id in both (hackathon ground truth)
    y = None
    if "person_id" in micro.columns and "person_id" in aux.columns:
        y = (micro.iloc[feats["i_micro"]]["person_id"].to_numpy()
             == aux.iloc[feats["j_aux"]]["person_id"].to_numpy()).astype(int)
    else:
        # If no ground truth linkage, create a dummy all-zero vector (model will be trained weakly)
        y = np.zeros(len(X), dtype=int)

    # Model: load or train
    model, was_trained = get_model(X, y, args.model, retrain=args.retrain)

    # Score all pairs
    try:
        proba = model.predict_proba(X)[:,1]
    except Exception:
        # Fallback: simple rule-based scoring normalized to [0,1]
        score = (2*feats["zip_exact"] + 1*feats["zip_prefix_eq"]
                 + 1*(feats["age_diff"]<=1) + 1*(feats["dob_day_diff"]<=2)
                 + 1*feats["gender_eq"])
        proba = (score / max(score.max(), 1)).to_numpy()

    feats = feats.assign(match_score=proba)

    # Pick threshold
    if args.threshold is not None:
        thr = float(args.threshold)
    else:
        # high precision mode by default
        thr = float(np.quantile(proba, 0.98)) if len(proba)>0 else 0.99

    # Greedy top-1 per micro above threshold
    top = feats.sort_values("match_score", ascending=False).groupby("i_micro", as_index=False).first()
    links = top[top["match_score"] >= thr]

    # Build re-identified table: bring sensitive fields (if any) from aux
    keep_cols = [c for c in aux.columns if c not in {"zip_blk","yob"}]
    reidentified = (micro.iloc[links["i_micro"]]
                    .reset_index(drop=True)
                    .join(aux.iloc[links["j_aux"]][keep_cols].reset_index(drop=True),
                          rsuffix="_aux"))

    # Precision (if GT available)
    precision_reid = None
    if "person_id" in micro.columns and "person_id" in aux.columns and len(reidentified)>0:
        precision_reid = float(
            (reidentified["person_id"] == reidentified.get("person_id_aux", reidentified["person_id"])).mean()
        )

    # Save re-ID results
    reid_path = os.path.join(outdir, "reidentified_records.csv")
    reidentified.to_csv(reid_path, index=False)

    # Per-record risk (max candidate score for each micro row; 0 if none)
    # This is the `top` dataframe which has the highest score for each record.
    risk = np.zeros(len(micro), dtype=float)
    # We use `top` here to get the max score for *every* micro record that had at least one candidate pair.
    risk[top["i_micro"].to_numpy()] = top["match_score"].to_numpy()

    # --- ADDED: Calculate risk distribution for the new report ---
    risk_scores_series = pd.Series(risk)
    risk_counts = {
        "high": int((risk_scores_series >= 0.90).sum()),
        "medium": int(((risk_scores_series >= 0.75) & (risk_scores_series < 0.90)).sum()),
        "low": int((risk_scores_series < 0.75).sum())
    }
    # ---

    # Adaptive privacy protection
    protected = protect_microdata(micro, risk_scores=risk, epsilon=args.epsilon)
    protected_path = os.path.join(outdir, "protected_microdata.csv")
    protected.to_csv(protected_path, index=False)

    # Model metrics pack (if available)
    model_metrics = {}
    try:
        from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
        # quick internal check using available labels
        pred_bin = (proba >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y, pred_bin, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(y, proba)
        except:
            auc = float("nan")
        model_metrics = {"precision@thr": float(p), "recall@thr": float(r), "f1@thr": float(f1), "auc": float(auc)}
    except Exception:
        pass

    # Metrics JSON
    meta = {
        "n_micro": int(len(micro)),
        "n_aux": int(len(aux)),
        "n_pairs": int(len(feats)),
        "model_trained": bool(was_trained),
        "threshold": float(thr),
        "n_reidentified": int(len(reidentified)),
        "precision_reid": None if precision_reid is None else float(precision_reid),
        "model_metrics": model_metrics,
        "epsilon": float(args.epsilon),
        "run_datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "risk_counts": risk_counts
    }
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # HTML report
    write_report(outdir, meta)

    print(f"[OK] Reidentified: {reid_path}")
    print(f"[OK] Protected: {protected_path}")
    print(f"[OK] Metrics: {os.path.join(outdir,'metrics.json')}")
    print(f"[OK] Report: {os.path.join(outdir,'report.html')}")
    print(f"[INFO] Threshold={thr:.4f}  Epsilon={args.epsilon}")

if __name__ == "__main__":
    main()
