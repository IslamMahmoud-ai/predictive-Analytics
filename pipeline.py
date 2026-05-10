"""
pipeline.py — Predictive Analytics Dashboard
End-to-end ML pipeline: SQL ingestion → feature engineering → model → Power BI export
pip install pandas scikit-learn sqlalchemy pyodbc
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, mean_absolute_error
import sqlalchemy
import os

FEATURES = ["age", "tenure", "monthly_spend", "product_category",
            "spend_per_tenure", "ticket_rate"]


# ─── 1. Load from SQL ─────────────────────────────────────────────
def load_data(conn_str: str, chunksize: int = 50_000) -> pd.DataFrame:
    engine = sqlalchemy.create_engine(conn_str)
    query  = """
        SELECT customer_id, age, tenure, monthly_spend,
               product_category, support_tickets, churned,
               region, signup_channel
        FROM   customers
        WHERE  created_at >= '2022-01-01'
    """
    chunks = pd.read_sql(query, engine, chunksize=chunksize)
    df     = pd.concat(list(chunks), ignore_index=True)
    print(f"✅ Loaded {len(df):,} rows")
    return df


# ─── 2. Feature Engineering ──────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["spend_per_tenure"]   = df["monthly_spend"]  / (df["tenure"] + 1)
    df["ticket_rate"]        = df["support_tickets"] / (df["tenure"] + 1)
    df["high_value"]         = (df["monthly_spend"] > df["monthly_spend"].median()).astype(int)
    df["product_category"]   = LabelEncoder().fit_transform(
                                    df["product_category"].astype(str))
    df["region"]             = LabelEncoder().fit_transform(
                                    df["region"].astype(str))
    return df.dropna()


# ─── 3. Train Classification (Churn) ─────────────────────────────
def train_classifier(df: pd.DataFrame) -> Pipeline:
    X = df[FEATURES + ["region", "high_value"]]
    y = df["churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=42, stratify=y)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    GradientBoostingClassifier(
                        n_estimators=200, learning_rate=0.05,
                        max_depth=4, subsample=0.8,
                        random_state=42))
    ])
    pipe.fit(X_tr, y_tr)

    acc = accuracy_score(y_te, pipe.predict(X_te))
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    print(f"  Accuracy : {acc:.2%}  |  AUC : {auc:.4f}")
    return pipe


# ─── 4. Train Regression (Revenue Forecast) ──────────────────────
def train_regressor(df: pd.DataFrame) -> Pipeline:
    X = df[FEATURES + ["region"]]
    y = df["monthly_spend"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=42)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg",    RandomForestRegressor(n_estimators=100, random_state=42,
                                          n_jobs=-1))
    ])
    pipe.fit(X_tr, y_tr)
    mae = mean_absolute_error(y_te, pipe.predict(X_te))
    print(f"  Revenue MAE: ${mae:.2f}")
    return pipe


# ─── 5. Export for Power BI ───────────────────────────────────────
def export_for_powerbi(df: pd.DataFrame, clf, reg,
                        out_path: str = "predictions.csv"):
    feats = FEATURES + ["region", "high_value"]
    df    = df.copy()
    df["churn_probability"] = clf.predict_proba(df[feats])[:, 1].round(4)
    df["churn_prediction"]  = clf.predict(df[feats])
    df["revenue_forecast"]  = reg.predict(df[feats]).round(2)
    df["risk_segment"]      = pd.cut(
        df["churn_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"✅ Power BI file → {out_path}  ({len(df):,} rows)")
    return df


# ─── Run ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Replace with your actual connection string
    CONN = "mssql+pyodbc://user:pass@server/db?driver=ODBC+Driver+17+for+SQL+Server"
    df   = load_data(CONN)
    df   = engineer_features(df)
    clf  = train_classifier(df)
    reg  = train_regressor(df)
    export_for_powerbi(df, clf, reg, "output/predictions.csv")
