from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Credora Finance | Risk Intelligence",page_icon="🏦",layout="wide")
st.title("Credora Finance")
st.caption("Credit Risk & Loan Approval Intelligence · Decision-support prototype")
metrics_path=Path("artifacts/metrics.json")
leaderboard_path=Path("artifacts/model_leaderboard.csv")
if not metrics_path.exists():
    st.warning("No trained model artifacts found. Run the Colab notebook or training command first.")
    st.code("python -m src.credora.train --data-dir datasets --out-dir artifacts")
    st.stop()
metrics=json.loads(metrics_path.read_text())
m=metrics["metrics"]
a,b,c,d=st.columns(4)
a.metric("Champion model",metrics["champion_model"])
b.metric("ROC-AUC",f"{m['roc_auc']:.3f}")
c.metric("PR-AUC",f"{m['pr_auc']:.3f}")
d.metric("Recall",f"{m['recall']:.3f}")
st.caption(f"Validation design: {metrics['split']} · Train rows: {metrics['train_rows']:,} · Test rows: {metrics['test_rows']:,} · Customer overlap: {metrics['customer_overlap']}")
if leaderboard_path.exists():
    st.subheader("Model benchmark")
    board=pd.read_csv(leaderboard_path).sort_values("roc_auc",ascending=False)
    st.dataframe(board,use_container_width=True,hide_index=True)
    st.plotly_chart(px.bar(board,x="model",y="roc_auc",title="Holdout ROC-AUC comparison"),use_container_width=True)
pred_path=Path("artifacts/holdout_predictions.csv")
if pred_path.exists():
    pred=pd.read_csv(pred_path)
    st.subheader("Holdout risk-score distribution")
    st.plotly_chart(px.histogram(pred,x="risk_score",nbins=20,title="Predicted risk scores (holdout)"),use_container_width=True)
    st.dataframe(pred.head(100),use_container_width=True,hide_index=True)
st.info("Prototype only: model output is not an autonomous loan approval/rejection decision. Review calibration, fairness, governance and applicable regulation before operational use.")
