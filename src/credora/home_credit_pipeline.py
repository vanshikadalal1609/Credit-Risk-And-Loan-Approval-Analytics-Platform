"""Credora Finance: Home Credit multi-table baseline pipeline.

Run from Colab after downloading the official Kaggle competition files.
Aggregates supporting tables by SK_ID_CURR, then trains a validation-only LightGBM model.
"""
from pathlib import Path
import gc, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, balanced_accuracy_score, brier_score_loss, confusion_matrix)
from lightgbm import LGBMClassifier, early_stopping

warnings.filterwarnings("ignore")
DATA_DIR = Path("/content/home-credit-default-risk")
OUT_DIR = Path("/content/credora_artifacts")
OUT_DIR.mkdir(exist_ok=True)

def aggregate_numeric(path, prefix, cols, chunksize=150_000):
    """Chunked numeric aggregations by applicant ID; avoids loading whole source table."""
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns
    use = ["SK_ID_CURR"] + [c for c in cols if c in header]
    if len(use) == 1:
        return pd.DataFrame()
    parts = []
    for chunk in pd.read_csv(path, usecols=use, chunksize=chunksize, low_memory=False):
        for c in use[1:]:
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
        grouped = chunk.groupby("SK_ID_CURR")[use[1:]].agg(["sum", "count", "min", "max"])
        grouped.columns = [f"{c}__{stat}" for c, stat in grouped.columns]
        grouped[f"{prefix}_records"] = chunk.groupby("SK_ID_CURR").size()
        parts.append(grouped)
        del chunk, grouped
    combined = pd.concat(parts).groupby(level=0).agg({
        **{f"{c}__sum": "sum" for c in use[1:]},
        **{f"{c}__count": "sum" for c in use[1:]},
        **{f"{c}__min": "min" for c in use[1:]},
        **{f"{c}__max": "max" for c in use[1:]},
        f"{prefix}_records": "sum"
    })
    for c in use[1:]:
        combined[f"{prefix}_{c}_mean"] = combined[f"{c}__sum"] / combined[f"{c}__count"].replace(0, np.nan)
        combined.rename(columns={f"{c}__min": f"{prefix}_{c}_min",
                                 f"{c}__max": f"{prefix}_{c}_max"}, inplace=True)
        combined.drop(columns=[f"{c}__sum", f"{c}__count"], inplace=True)
    return combined

def aggregate_bureau_balance():
    bureau = pd.read_csv(DATA_DIR / "bureau.csv", usecols=["SK_ID_BUREAU", "SK_ID_CURR"])
    mapping = bureau.drop_duplicates("SK_ID_BUREAU").set_index("SK_ID_BUREAU")["SK_ID_CURR"]
    parts = []
    for chunk in pd.read_csv(DATA_DIR / "bureau_balance.csv",
                             usecols=["SK_ID_BUREAU", "STATUS"], chunksize=250_000):
        chunk["SK_ID_CURR"] = chunk["SK_ID_BUREAU"].map(mapping)
        status = chunk["STATUS"].astype(str)
        chunk["late"] = status.isin(["1", "2", "3", "4", "5"]).astype("int8")
        chunk["severe"] = status.isin(["3", "4", "5"]).astype("int8")
        g = chunk.groupby("SK_ID_CURR").agg(rows=("STATUS", "size"),
              late=("late", "sum"), severe=("severe", "sum"))
        parts.append(g)
    result = pd.concat(parts).groupby(level=0).sum()
    result["bb_late_rate"] = result["late"] / result["rows"].replace(0, np.nan)
    result["bb_severe_rate"] = result["severe"] / result["rows"].replace(0, np.nan)
    return result

def build_features():
    train = pd.read_csv(DATA_DIR / "application_train.csv")
    test_file = DATA_DIR / "application_test.csv"
    if not test_file.exists():
        test_file = DATA_DIR / "application_test(2).csv"
    test = pd.read_csv(test_file)
    y = train.pop("TARGET").astype("int8")
    aggregates = [
      aggregate_numeric(DATA_DIR/"bureau.csv", "bur", ["DAYS_CREDIT","CREDIT_DAY_OVERDUE",
        "DAYS_CREDIT_ENDDATE","AMT_CREDIT_MAX_OVERDUE","AMT_CREDIT_SUM","AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT","AMT_CREDIT_SUM_OVERDUE","DAYS_CREDIT_UPDATE"]),
      aggregate_numeric(DATA_DIR/"previous_application.csv", "prev", ["AMT_ANNUITY",
        "AMT_APPLICATION","AMT_CREDIT","AMT_DOWN_PAYMENT","AMT_GOODS_PRICE","DAYS_DECISION",
        "CNT_PAYMENT","DAYS_FIRST_DUE","DAYS_LAST_DUE","DAYS_TERMINATION"]),
      aggregate_numeric(DATA_DIR/"installments_payments.csv.gz", "inst", ["NUM_INSTALMENT_VERSION",
        "NUM_INSTALMENT_NUMBER","DAYS_INSTALMENT","DAYS_ENTRY_PAYMENT","AMT_INSTALMENT","AMT_PAYMENT"], 200_000),
      aggregate_numeric(DATA_DIR/"credit_card_balance.csv", "cc", ["MONTHS_BALANCE","AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL","AMT_DRAWINGS_CURRENT","AMT_PAYMENT_CURRENT",
        "AMT_PAYMENT_TOTAL_CURRENT","AMT_RECEIVABLE_PRINCIPAL","SK_DPD","SK_DPD_DEF"]),
      aggregate_numeric(DATA_DIR/"POS_CASH_balance.csv", "pos", ["MONTHS_BALANCE",
        "CNT_INSTALMENT","CNT_INSTALMENT_FUTURE","SK_DPD","SK_DPD_DEF"]),
      aggregate_bureau_balance()
    ]
    for agg in aggregates:
        if not agg.empty:
            train = train.merge(agg, left_on="SK_ID_CURR", right_index=True, how="left", validate="one_to_one")
            test = test.merge(agg, left_on="SK_ID_CURR", right_index=True, how="left", validate="one_to_one")
        del agg
        gc.collect()
    ids = test["SK_ID_CURR"].copy()
    X = train.drop(columns=["SK_ID_CURR"])
    Xt = test.drop(columns=["SK_ID_CURR"])
    cats = X.select_dtypes(include=["object"]).columns.tolist()
    nums = [c for c in X.columns if c not in cats]
    for c in nums:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        Xt[c] = pd.to_numeric(Xt[c], errors="coerce")
    ni = SimpleImputer(strategy="median")
    X[nums] = ni.fit_transform(X[nums]); Xt[nums] = ni.transform(Xt[nums])
    if cats:
        ci = SimpleImputer(strategy="most_frequent")
        X[cats] = ci.fit_transform(X[cats].astype(object))
        Xt[cats] = ci.transform(Xt[cats].astype(object))
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cats] = enc.fit_transform(X[cats].astype(str))
        Xt[cats] = enc.transform(Xt[cats].astype(str))
    X = X.replace([np.inf, -np.inf], np.nan).fillna(-999)
    Xt = Xt.replace([np.inf, -np.inf], np.nan).fillna(-999)
    return X, y, Xt, ids

def main():
    expected = ["application_train.csv","bureau.csv","bureau_balance.csv",
      "previous_application.csv","installments_payments.csv.gz","credit_card_balance.csv","POS_CASH_balance.csv"]
    missing = [f for f in expected if not (DATA_DIR/f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing files in {DATA_DIR}: {missing}")
    X, y, Xt, ids = build_features()
    Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
    model = LGBMClassifier(n_estimators=2500, learning_rate=.025, num_leaves=31,
       colsample_bytree=.8, subsample=.8, reg_lambda=2, class_weight="balanced",
       random_state=42, n_jobs=-1, verbosity=-1)
    model.fit(Xtr, ytr, eval_set=[(Xv,yv)], callbacks=[early_stopping(100, verbose=False)])
    pv = model.predict_proba(Xv)[:,1]
    thresholds = np.linspace(.05,.80,151)
    f1s = [f1_score(yv, pv >= t) for t in thresholds]
    best_t = float(thresholds[int(np.argmax(f1s))])
    def metrics(t):
        pred = (pv >= t).astype(int)
        return {"threshold":float(t), "roc_auc":float(roc_auc_score(yv,pv)),
          "pr_auc":float(average_precision_score(yv,pv)),
          "precision":float(precision_score(yv,pred,zero_division=0)),
          "recall":float(recall_score(yv,pred)), "f1":float(f1_score(yv,pred)),
          "balanced_accuracy":float(balanced_accuracy_score(yv,pred)),
          "brier_score":float(brier_score_loss(yv,pv)),
          "confusion_matrix":confusion_matrix(yv,pred).tolist()}
    report = {"validation_at_0_5":metrics(.5), "validation_at_tuned_threshold":metrics(best_t),
       "selected_threshold":best_t, "feature_count":int(X.shape[1]),
       "train_rows":int(len(Xtr)), "validation_rows":int(len(Xv)),
       "note":"Validation metrics only; competition test labels are unavailable."}
    (OUT_DIR/"metrics.json").write_text(json.dumps(report,indent=2))
    pd.DataFrame({"feature":X.columns,"importance":model.feature_importances_}).sort_values(
      "importance",ascending=False).to_csv(OUT_DIR/"feature_importance.csv",index=False)
    probs = model.predict_proba(Xt)[:,1]
    pd.DataFrame({"SK_ID_CURR":ids,"TARGET":probs}).to_csv(OUT_DIR/"submission.csv",index=False)
    pd.DataFrame({"SK_ID_CURR":ids,"risk_score":probs*100,
       "risk_band":pd.cut(probs*100,[-.001,20,50,100],labels=["Low","Medium","High"])}).to_csv(
       OUT_DIR/"applicant_risk_scores.csv",index=False)
    print(json.dumps(report,indent=2))
    print(f"Artifacts saved to {OUT_DIR}")
if __name__ == "__main__":
    main()
