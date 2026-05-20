-- Vintage / tenure-cohort churn pattern.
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
