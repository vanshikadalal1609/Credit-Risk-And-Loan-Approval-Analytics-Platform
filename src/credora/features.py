from __future__ import annotations
import pandas as pd

LEAKAGE_COLUMNS = {
    "loan_default", "approval_status", "approved_amount", "decision_date",
    "disbursed_flag", "application_id", "customer_id", "first_name",
    "last_name", "email", "phone", "date_of_birth", "customer_since",
}


def build_model_frame(data_dir: str) -> pd.DataFrame:
    """Join application/customer data and build strictly pre-decision features.

    Credit bureau snapshots are intentionally excluded from this baseline because
    the PRD describes a single snapshot dated 2024-06-30, which is after many
    application dates. Transactions are aggregated only when dated on/before
    each application's date.
    """
    from pathlib import Path
    root = Path(data_dir)
    apps = pd.read_csv(root / "loan_applications.csv", parse_dates=["application_date"])
    customers = pd.read_csv(root / "customers.csv")
    tx = pd.read_csv(root / "transactions.csv", parse_dates=["transaction_date"])
    df = apps.merge(customers, on="customer_id", how="left", validate="many_to_one", suffixes=("", "_customer"))
    # Point-in-time transaction aggregates: one row per application, using only
    # transactions observed no later than that application date.
    tx["amount"] = pd.to_numeric(tx.get("amount"), errors="coerce")
    tx["is_credit"] = tx.get("transaction_type", pd.Series(index=tx.index, dtype="object")).astype(str).str.lower().eq("credit").astype(int)
    tx["is_debit"] = tx.get("transaction_type", pd.Series(index=tx.index, dtype="object")).astype(str).str.lower().eq("debit").astype(int)
    tx = tx.dropna(subset=["customer_id", "transaction_date"])
    records = []
    grouped = {k: g.sort_values("transaction_date") for k, g in tx.groupby("customer_id")}
    for row in df[["application_id", "customer_id", "application_date"]].itertuples(index=False):
        g = grouped.get(row.customer_id)
        if g is None:
            records.append({"application_id": row.application_id, "txn_count_prior": 0, "txn_credit_sum_prior": 0.0, "txn_debit_sum_prior": 0.0, "txn_net_flow_prior": 0.0, "txn_avg_balance_prior": float("nan")})
            continue
        prior = g[g["transaction_date"] <= row.application_date]
        credit = prior.loc[prior["is_credit"].eq(1), "amount"].sum()
        debit = prior.loc[prior["is_debit"].eq(1), "amount"].sum()
        records.append({"application_id": row.application_id, "txn_count_prior": len(prior), "txn_credit_sum_prior": credit, "txn_debit_sum_prior": debit, "txn_net_flow_prior": credit-debit, "txn_avg_balance_prior": pd.to_numeric(prior.get("balance_after"), errors="coerce").mean()})
    df = df.merge(pd.DataFrame(records), on="application_id", how="left", validate="one_to_one")
    # Application month is known at decision time and supports temporal patterns.
    df["application_year"] = df["application_date"].dt.year
    df["application_month"] = df["application_date"].dt.month
    # Remove direct identifiers, outcome, and post-decision variables.
    drop = [c for c in LEAKAGE_COLUMNS if c in df.columns and c not in {"application_id", "customer_id"}]
    df = df.drop(columns=drop)
    # Never use raw DOB or free-text identity fields. Keep only numeric and
    # low-cardinality business categories; the pipeline handles encoding.
    df = df.drop(columns=[c for c in ["date_of_birth", "email", "phone", "first_name", "last_name"] if c in df.columns])
    return df
