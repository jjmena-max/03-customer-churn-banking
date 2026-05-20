-- Schema for retail-banking churn analysis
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
