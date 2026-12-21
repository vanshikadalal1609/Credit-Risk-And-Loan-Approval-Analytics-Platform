from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.calibration import CalibratedClassifierCV
from .features import build_model_frame

SEED = 42

def make_models():
    models = {
        "logistic_regression": LogisticRegression(max_iter=2500, class_weight="balanced", C=0.5),
        "random_forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=4, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "extra_trees": ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, l2_regularization=2.0, random_state=SEED),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(n_estimators=450, max_depth=3, learning_rate=0.035,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=5, eval_metric="logloss",
            random_state=SEED, n_jobs=-1)
    except Exception as exc:
        warnings.warn(f"XGBoost unavailable; skipped: {exc}")
    return models

def split_data(df):
    # Prefer chronological holdout and remove customer overlap. This is more
    # conservative than a random row split for repeat applicants.
    dates = pd.to_datetime(df["application_date"], errors="coerce")
    cutoff = dates.quantile(0.80)
    test_mask = dates >= cutoff
    train_mask = dates < cutoff
    train_customers = set(df.loc[train_mask, "customer_id"])
    test_mask &= ~df["customer_id"].isin(train_customers)
    if train_mask.sum() >= 100 and test_mask.sum() >= 30:
        return train_mask, test_mask, str(cutoff.date()), "chronological_unseen_customers"
    # Explicit fallback if dataset structure cannot support a chronological
    # unseen-customer holdout. GroupShuffleSplit prevents customer leakage.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(df, df["loan_default"], groups=df["customer_id"]))
    a = pd.Series(False, index=df.index); a.iloc[tr] = True
    b = pd.Series(False, index=df.index); b.iloc[te] = True
    return a, b, None, "group_shuffle_fallback"

def make_pipeline(model, X):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if isinstance(model, LogisticRegression): num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(num_steps)
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5))])
    prep = ColumnTransformer([("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)], remainder="drop")
    return Pipeline([("preprocess", prep), ("model", model)])

def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {"roc_auc": float(roc_auc_score(y,p)), "pr_auc": float(average_precision_score(y,p)),
        "precision": float(precision_score(y,p,zero_division=0)), "recall": float(recall_score(y,p,zero_division=0)),
        "f1": float(f1_score(y,p,zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y,p)),
        "brier_score": float(brier_score_loss(y,p)), "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y,pred).tolist()}

def best_f1_threshold(y, p):
    candidates = np.linspace(0.10, 0.90, 81)
    scores = [(f1_score(y, p >= t, zero_division=0), t) for t in candidates]
    # Tie-break toward higher recall, then lower threshold.
    best = max(scores, key=lambda z: (z[0], recall_score(y, p >= z[1], zero_division=0), -z[1]))
    return float(best[1])

def run(data_dir, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(Path(data_dir)/"loan_applications.csv", parse_dates=["application_date"])
    labelled = raw[raw["loan_default"].notna() & raw["disbursed_flag"].eq(1)].copy()
    labelled["loan_default"] = labelled["loan_default"].astype(int)
    if labelled["loan_default"].nunique() != 2: raise ValueError("Training requires both default classes among disbursed applications.")
    frame = build_model_frame(data_dir)
    data = labelled[["application_id","customer_id","application_date","loan_default"]].merge(frame, on=["application_id","customer_id","application_date"], validate="one_to_one")
    train_mask, test_mask, cutoff, split_name = split_data(data)
    train = data.loc[train_mask].copy(); test = data.loc[test_mask].copy()
    if train.empty or test.empty: raise ValueError("Holdout split is empty; inspect dates and customer coverage.")
    # Validation split is group-aware and used only for threshold selection.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=SEED)
    tr_i, va_i = next(gss.split(train, train["loan_default"], groups=train["customer_id"]))
    fit_part, val_part = train.iloc[tr_i], train.iloc[va_i]
    excluded = {"loan_default","application_id","customer_id","application_date"}
    feature_cols = [c for c in data.columns if c not in excluded]
    X_fit, y_fit = fit_part[feature_cols], fit_part["loan_default"]
    X_val, y_val = val_part[feature_cols], val_part["loan_default"]
    X_train, y_train = train[feature_cols], train["loan_default"]
    X_test, y_test = test[feature_cols], test["loan_default"]
    leaderboard=[]; fitted={}
    for name, model in make_models().items():
        pipe=make_pipeline(model, X_fit)
        pipe.fit(X_fit,y_fit)
        p_val=pipe.predict_proba(X_val)[:,1]
        threshold=best_f1_threshold(y_val,p_val)
        # Refit on the complete training partition; threshold remains selected
        # on the held-out validation subset, never on the final test set.
        final_pipe=make_pipeline(model, X_train); final_pipe.fit(X_train,y_train)
        p_test=final_pipe.predict_proba(X_test)[:,1]
        row={"model":name, **metrics(y_test,p_test,threshold)}
        leaderboard.append(row); fitted[name]=(final_pipe,threshold)
    board=pd.DataFrame(leaderboard).sort_values(["roc_auc","pr_auc"],ascending=False)
    champion=str(board.iloc[0]["model"]); model,threshold=fitted[champion]
    probs=model.predict_proba(X_test)[:,1]
    result={"project":"Credora Finance","target":"loan_default","split":split_name,"temporal_cutoff":cutoff,
        "train_rows":int(len(train)),"test_rows":int(len(test)),"train_default_rate":float(y_train.mean()),
        "test_default_rate":float(y_test.mean()),"customer_overlap":int(len(set(train.customer_id)&set(test.customer_id))),
        "champion_model":champion,"champion_threshold":threshold,"metrics":metrics(y_test,probs,threshold),
        "leaderboard":board.to_dict(orient="records"),"feature_columns":feature_cols,
        "important_note":"Metrics are valid only for the supplied data version and this holdout; not a lending approval policy."}
    joblib.dump({"pipeline":model,"threshold":threshold,"feature_columns":feature_cols,"model_name":champion},out/"champion_model.joblib")
    board.to_csv(out/"model_leaderboard.csv",index=False)
    pd.DataFrame({"y_true":y_test.to_numpy(),"probability_of_default":probs,"risk_score":np.rint(probs*100).astype(int)}).to_csv(out/"holdout_predictions.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,default=str))
    (out/"model_card.md").write_text(f"# Credora model card\n\n- Champion: {champion}\n- Split: {split_name}\n- Train/test rows: {len(train)}/{len(test)}\n- ROC-AUC: {result['metrics']['roc_auc']:.4f}\n- PR-AUC: {result['metrics']['pr_auc']:.4f}\n- Recall: {result['metrics']['recall']:.4f}\n- Threshold: {threshold:.3f}\n\n## Intended use\nDecision support and portfolio analysis only. Not an autonomous approval or rejection system.\n\n## Data caveats\nThe single bureau snapshot is excluded because it may post-date application decisions. Transactions are aggregated only up to each application date. Evaluate subgroup performance and calibration before any operational use.\n")
    print(board.to_string(index=False)); print(json.dumps(result,indent=2,default=str))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",default="datasets"); ap.add_argument("--out-dir",default="artifacts")
    args=ap.parse_args(); run(args.data_dir,args.out_dir)
