"""
Customer Churn Analysis — Retail Banking
========================================
Generates a realistic retail-banking customer base, runs the SQL
segmentation queries (via SQLite for portability), trains a churn
classifier, and produces a recommendation-ready summary.

Author: Juan Jacobo Mena Garcia
"""

import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

RNG = np.random.default_rng(11)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "outputs"
for d in (DATA_DIR, SQL_DIR, OUT_DIR):
    d.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


def generate_customers(n: int = 10_000) -> pd.DataFrame:
    age = RNG.normal(42, 14, n).clip(18, 85).round().astype(int)
    tenure_years = RNG.gamma(2.0, 3.0, n).clip(0, 30).round(1)
    balance_usd = RNG.lognormal(8.6, 1.2, n).round(2)
    monthly_tx = RNG.poisson(11, n)
    n_products = RNG.choice([1, 2, 3, 4], n, p=[.45, .35, .15, .05])
    has_credit_card = RNG.binomial(1, 0.68, n)
    is_active = RNG.binomial(1, 0.72, n)
    avg_balance_12m = (balance_usd * RNG.normal(1.0, 0.20, n)).clip(min=0).round(2)
    complaints_12m = RNG.poisson(0.3, n)
    salary_deposit = RNG.binomial(1, 0.55, n)
    digital_login_30d = RNG.poisson(8, n) * is_active
    country = RNG.choice(["DE", "CA", "UK", "US", "ES"], n, p=[.28, .22, .18, .22, .10])
    segment = RNG.choice(["Mass", "Affluent", "Private"], n, p=[.70, .25, .05])

    score = (
        -0.05 * tenure_years
        - 1.2 * is_active
        - 0.45 * has_credit_card
        - 0.08 * monthly_tx
        - 0.35 * n_products
        + 1.4 * complaints_12m
        - 0.8 * salary_deposit
        - 0.08 * digital_login_30d
        + 1.0 * (balance_usd < 500).astype(int)
        - 0.7 * (segment == "Private").astype(int)
        - 0.4 * (segment == "Affluent").astype(int)
        + RNG.normal(0, 0.3, n)
    )
    prob_churn = 1 / (1 + np.exp(-(score - 0.5)))
    churn = (RNG.uniform(0, 1, n) < prob_churn).astype(int)

    customer_id = np.arange(1, n + 1)
    return pd.DataFrame({
        "customer_id": customer_id,
        "country": country,
        "segment": segment,
        "age": age,
        "tenure_years": tenure_years,
        "balance_usd": balance_usd,
        "avg_balance_12m": avg_balance_12m,
        "monthly_tx": monthly_tx,
        "n_products": n_products,
        "has_credit_card": has_credit_card,
        "is_active": is_active,
        "complaints_12m": complaints_12m,
        "salary_deposit": salary_deposit,
        "digital_login_30d": digital_login_30d,
        "churn": churn,
    })


def write_sql_files() -> None:
    """Persist the SQL files that ship with the repo (also runnable in Postgres)."""

    (SQL_DIR / "01_schema.sql").write_text(
        """-- Schema for retail-banking churn analysis
-- Compatible with PostgreSQL and SQLite (no schema-only PG syntax used).

CREATE TABLE IF NOT EXISTS customers (
    customer_id        INTEGER PRIMARY KEY,
    country            TEXT NOT NULL,
    segment            TEXT NOT NULL CHECK (segment IN ('Mass','Affluent','Private')),
    age                INTEGER,
    tenure_years       REAL,
    balance_usd        REAL,
    avg_balance_12m    REAL,
    monthly_tx         INTEGER,
    n_products         INTEGER,
    has_credit_card    INTEGER,
    is_active          INTEGER,
    complaints_12m     INTEGER,
    salary_deposit     INTEGER,
    digital_login_30d  INTEGER,
    churn              INTEGER
);

CREATE INDEX IF NOT EXISTS ix_customers_country ON customers(country);
CREATE INDEX IF NOT EXISTS ix_customers_segment ON customers(segment);
""", encoding="utf-8")

    (SQL_DIR / "02_overall_churn.sql").write_text(
        """-- Headline churn rate
SELECT
    COUNT(*)                                            AS customers,
    SUM(churn)                                          AS churners,
    ROUND(100.0 * AVG(CAST(churn AS REAL)), 2)          AS churn_rate_pct
FROM customers;
""", encoding="utf-8")

    (SQL_DIR / "03_churn_by_segment_country.sql").write_text(
        """-- Churn by segment and country, sorted by absolute churners.
SELECT
    country,
    segment,
    COUNT(*)                                            AS customers,
    SUM(churn)                                          AS churners,
    ROUND(100.0 * AVG(CAST(churn AS REAL)), 2)          AS churn_rate_pct,
    ROUND(AVG(balance_usd), 0)                          AS avg_balance,
    ROUND(SUM(balance_usd) / 1e6, 2)                    AS book_usd_millions
FROM customers
GROUP BY country, segment
ORDER BY churners DESC;
""", encoding="utf-8")

    (SQL_DIR / "04_tenure_cohort.sql").write_text(
        """-- Vintage / tenure-cohort churn pattern.
SELECT
    CASE
        WHEN tenure_years < 1  THEN '0_lt_1y'
        WHEN tenure_years < 3  THEN '1_1to3y'
        WHEN tenure_years < 5  THEN '2_3to5y'
        WHEN tenure_years < 10 THEN '3_5to10y'
        ELSE                        '4_gte_10y'
    END                                                 AS tenure_bucket,
    COUNT(*)                                            AS customers,
    ROUND(100.0 * AVG(CAST(churn AS REAL)), 2)          AS churn_rate_pct
FROM customers
GROUP BY tenure_bucket
ORDER BY tenure_bucket;
""", encoding="utf-8")

    (SQL_DIR / "05_at_risk_high_value.sql").write_text(
        """-- High-value customers most at risk: Affluent or Private with
-- complaints or low activity, sorted by potential book at risk.
SELECT
    customer_id,
    country,
    segment,
    ROUND(balance_usd, 0)        AS balance_usd,
    tenure_years,
    complaints_12m,
    digital_login_30d,
    is_active
FROM customers
WHERE segment IN ('Affluent','Private')
  AND (complaints_12m >= 1 OR digital_login_30d <= 1 OR is_active = 0)
ORDER BY balance_usd DESC
LIMIT 25;
""", encoding="utf-8")


def run_sql_analysis(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load the dataframe into SQLite and run the SQL files end-to-end."""
    conn = sqlite3.connect(":memory:")
    df.to_sql("customers", conn, index=False, if_exists="replace")
    results = {}
    for f in sorted(SQL_DIR.glob("0*.sql")):
        if f.name.startswith("01_"):
            continue
        sql = f.read_text(encoding="utf-8")
        results[f.stem] = pd.read_sql_query(sql, conn)
    conn.close()
    return results


def plot_eda(df: pd.DataFrame, sql_results: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    seg = sql_results["03_churn_by_segment_country"].copy()
    seg_pivot = seg.pivot(index="country", columns="segment", values="churn_rate_pct").fillna(0)
    sns.heatmap(seg_pivot, annot=True, fmt=".1f", cmap="Reds", ax=axes[0, 0],
                cbar_kws={"label": "Churn rate %"})
    axes[0, 0].set_title("Churn rate (%) by country × segment")

    ten = sql_results["04_tenure_cohort"]
    sns.barplot(data=ten, x="tenure_bucket", y="churn_rate_pct",
                color="steelblue", ax=axes[0, 1])
    axes[0, 1].set_title("Churn by tenure bucket")
    axes[0, 1].set_ylabel("Churn rate (%)")

    comp_rate = df.groupby("complaints_12m")["churn"].mean()
    axes[1, 0].plot(comp_rate.index, comp_rate.values, "o-", color="crimson")
    axes[1, 0].set_title("Churn rate by # complaints in last 12m")
    axes[1, 0].set_xlabel("Complaints (12m)")
    axes[1, 0].set_ylabel("Churn rate")

    sns.boxplot(data=df, x="churn", y="balance_usd", ax=axes[1, 1])
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["Retained", "Churned"])
    axes[1, 1].set_title("Balance distribution by churn outcome")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_summary.png", dpi=130)
    plt.close()


def train_model(df: pd.DataFrame):
    feature_cols = [
        "age", "tenure_years", "balance_usd", "avg_balance_12m",
        "monthly_tx", "n_products", "has_credit_card", "is_active",
        "complaints_12m", "salary_deposit", "digital_login_30d",
    ]
    X = pd.get_dummies(
        df[feature_cols + ["country", "segment"]],
        columns=["country", "segment"],
        drop_first=True,
    )
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    model = GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.08, random_state=42
    ).fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    # Use a threshold tuned to the prior to keep recall meaningful
    preds = (probs >= 0.30).astype(int)
    auc = roc_auc_score(y_test, probs)
    print(f"\nGradient Boosting — Churn model")
    print(f"ROC AUC: {auc:.3f}")
    print(classification_report(y_test, preds, digits=3))

    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"GBM (AUC = {auc:.3f})", color="steelblue")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC — churn prediction"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / "roc_churn.png", dpi=130); plt.close()

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Retained", "Churn"], yticklabels=["Retained", "Churn"])
    plt.title("Confusion matrix — churn"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout(); plt.savefig(OUT_DIR / "confusion_churn.png", dpi=130); plt.close()

    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    importances.tail(12).plot(kind="barh", color="steelblue", figsize=(8, 6.5))
    plt.title("Top 12 churn drivers (Gradient Boosting)")
    plt.xlabel("Feature importance")
    plt.tight_layout(); plt.savefig(OUT_DIR / "feature_importance.png", dpi=130); plt.close()
    return model, X, y


def main() -> None:
    print("Generating synthetic retail-banking customers...")
    df = generate_customers(10_000)
    df.to_csv(DATA_DIR / "customers.csv", index=False)
    print(f"Rows: {len(df):,}   churn rate: {df['churn'].mean():.2%}")

    write_sql_files()
    print("SQL files written to:", SQL_DIR)

    print("\nRunning SQL analysis...")
    sql_results = run_sql_analysis(df)
    for name, frame in sql_results.items():
        out_csv = OUT_DIR / f"{name}.csv"
        frame.to_csv(out_csv, index=False)
        print(f"  - {name}: {len(frame)} rows -> {out_csv.name}")
        print(frame.head(8).to_string(index=False))
        print()

    plot_eda(df, sql_results)
    train_model(df)
    print("Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
