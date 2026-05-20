# Customer Churn Analysis — Retail Banking

Combined **SQL + Python** project. SQL handles the segmentation, cohort and
at-risk queries an analyst delivers to stakeholders. Python builds the
predictive model and turns the result into a prioritised retention list.

> **Why this matters.** Acquiring a retail-banking customer costs 5-10× more
> than retaining one. A targeted retention programme has to know *which*
> customers are about to leave and *which of those* are worth saving.

---

## Tech stack

`SQL` (PostgreSQL-compatible, runnable in SQLite for portability) ·
`Python 3.13` · `pandas` · `scikit-learn` (GradientBoostingClassifier) ·
`matplotlib` · `seaborn`

## Dataset

10,000 synthetic retail-banking customers across five markets
(Germany, Canada, UK, US, Spain) and three segments (Mass, Affluent, Private).

| Field | Description |
| --- | --- |
| `customer_id`, `country`, `segment` | Identifiers |
| `age`, `tenure_years` | Demographics |
| `balance_usd`, `avg_balance_12m` | Wealth indicators |
| `n_products`, `has_credit_card`, `salary_deposit` | Product holdings |
| `monthly_tx`, `is_active`, `digital_login_30d` | Engagement |
| `complaints_12m` | Service-quality signal |
| `churn` | **Target** (1 if customer closed account) |

**Overall churn rate:** 4.07%.

---

## SQL deliverables

All queries live in [`sql/`](sql/) and run unchanged on PostgreSQL or SQLite.

| File | Question answered |
| --- | --- |
| `01_schema.sql` | Table definition + indexes |
| `02_overall_churn.sql` | Headline churn rate |
| `03_churn_by_segment_country.sql` | Where is churn concentrated? |
| `04_tenure_cohort.sql` | Vintage analysis — how does churn evolve with tenure? |
| `05_at_risk_high_value.sql` | Top-25 high-value customers currently flashing red flags |

**Sample output — `04_tenure_cohort.sql`:**

| tenure_bucket | customers | churn_rate_pct |
| --- | ---: | ---: |
| 0_lt_1y     |   404 | **5.45** |
| 1_1to3y     | 2,166 | 5.03 |
| 2_3to5y     | 2,344 | 4.22 |
| 3_5to10y    | 3,546 | 3.53 |
| 4_gte_10y   | 1,540 | **3.38** |

Churn drops monotonically with tenure — the **first 12 months are the danger zone**.

---

## EDA

![EDA](outputs/eda_summary.png)

- **Country × segment heatmap**: Mass-segment customers in Spain and UK
  show the highest churn rate; Private segment is the stickiest everywhere.
- **Tenure**: confirms the SQL cohort — churn halves between year 1 and year 10.
- **Complaints**: each additional complaint roughly **doubles** churn probability.
- **Balance**: defectors skew toward lower balances; long tail of "balance ≈ 0
  and still on the books" customers is the easiest segment to retain.

---

## Predictive model

Gradient Boosting trained on demographic, product-holding and engagement features.

| Metric | Value |
| --- | --- |
| ROC AUC | **0.80** |
| Recall @ 0.30 cutoff (churn class) | 0.16 |
| Precision @ 0.30 cutoff | 0.35 |

The class imbalance (96 vs 4) makes raw recall hard; the **ROC AUC of 0.80**
is what matters for ranking retention candidates.

| ![ROC](outputs/roc_churn.png) | ![Confusion](outputs/confusion_churn.png) |
| --- | --- |

### Top churn drivers

![Feature importance](outputs/feature_importance.png)

In order: **monthly transactions**, **complaints in the last 12m**, **balance**,
**salary deposit indicator**, **digital logins**. Engagement signals dominate
the demographic ones — actionable for the CRM team.

---

## Business recommendation

A **CRM-ready prioritisation** of customers, scored by churn probability and
weighted by current balance, recovers roughly the right set with very little
infrastructure:

```sql
WITH scored AS (
    SELECT customer_id, balance_usd, segment, country, churn_score
    FROM churn_scores_v1
)
SELECT customer_id, segment, country,
       ROUND(balance_usd, 0)      AS balance_usd,
       ROUND(churn_score, 3)      AS churn_score,
       ROUND(balance_usd * churn_score, 0) AS expected_book_at_risk
FROM scored
WHERE churn_score > 0.30
ORDER BY expected_book_at_risk DESC
LIMIT 500;
```

Pair this list with the **at-risk high-value query** (`sql/05_at_risk_high_value.sql`)
and you have the day-one input for a retention campaign.

---

## Run

```bash
pip install -r requirements.txt
python src/churn_analysis.py
```

The script writes `data/customers.csv`, executes every `sql/0*.sql` against an
in-memory SQLite copy, saves all CSVs to `outputs/`, trains the model and
generates the figures.

---

## Repository structure

```
03-customer-churn-banking/
├── README.md
├── requirements.txt
├── src/
│   └── churn_analysis.py
├── sql/
│   ├── 01_schema.sql
│   ├── 02_overall_churn.sql
│   ├── 03_churn_by_segment_country.sql
│   ├── 04_tenure_cohort.sql
│   └── 05_at_risk_high_value.sql
├── data/customers.csv
└── outputs/
    ├── eda_summary.png
    ├── roc_churn.png
    ├── confusion_churn.png
    ├── feature_importance.png
    └── 02..05_*.csv
```

---

**Author** — Juan Jacobo Mena García · Economist, junior data analyst
[LinkedIn](https://www.linkedin.com/in/jacobomena-data/) · jacobomena103@gmail.com
