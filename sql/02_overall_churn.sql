-- Headline churn rate
SELECT
    COUNT(*)                                            AS customers,
    SUM(churn)                                          AS churners,
    ROUND(100.0 * AVG(CAST(churn AS REAL)), 2)          AS churn_rate_pct
FROM customers;
