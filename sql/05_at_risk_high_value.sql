-- High-value customers most at risk: Affluent or Private with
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
