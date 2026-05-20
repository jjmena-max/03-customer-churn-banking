-- Churn by segment and country, sorted by absolute churners.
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
