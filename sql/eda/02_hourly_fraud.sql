-- Fraud rate and amounts by hour of day. `Time` is seconds since the first transaction,
-- so hour 0 is the start of collection (the true clock offset is not published).
-- RANK() orders hours by fraud rate.
WITH hourly AS (
    SELECT
        CAST(FLOOR(Time / 3600) AS INTEGER) % 24       AS hour_of_day,
        COUNT(*)                                       AS transactions,
        SUM(Class)                                     AS frauds,
        ROUND(SUM(CASE WHEN Class = 1 THEN Amount END), 2) AS fraud_amount,
        ROUND(AVG(CASE WHEN Class = 1 THEN Amount END), 2) AS avg_fraud_amount,
        ROUND(AVG(CASE WHEN Class = 0 THEN Amount END), 2) AS avg_normal_amount
    FROM tx
    GROUP BY 1
)
SELECT
    *,
    ROUND(100.0 * frauds / transactions, 3)                     AS fraud_rate_pct,
    RANK() OVER (ORDER BY frauds * 1.0 / transactions DESC)     AS rate_rank
FROM hourly
ORDER BY hour_of_day;
