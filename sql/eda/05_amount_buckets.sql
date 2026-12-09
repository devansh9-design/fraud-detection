-- Amount buckets ranked by fraud rate (window RANK and share of all fraud money).
WITH bucketed AS (
    SELECT
        CASE
            WHEN Amount = 0      THEN '0 (zero)'
            WHEN Amount < 1      THEN '(0, 1)'
            WHEN Amount < 10     THEN '[1, 10)'
            WHEN Amount < 50     THEN '[10, 50)'
            WHEN Amount < 100    THEN '[50, 100)'
            WHEN Amount < 250    THEN '[100, 250)'
            WHEN Amount < 500    THEN '[250, 500)'
            WHEN Amount < 1000   THEN '[500, 1000)'
            ELSE '>= 1000'
        END AS amount_bucket,
        Amount, Class
    FROM tx
)
SELECT
    amount_bucket,
    COUNT(*)                                     AS transactions,
    SUM(Class)                                   AS frauds,
    ROUND(100.0 * SUM(Class) / COUNT(*), 3)      AS fraud_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END)
          / SUM(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END)) OVER (), 2) AS pct_of_fraud_money,
    RANK() OVER (ORDER BY SUM(Class) * 1.0 / COUNT(*) DESC) AS rate_rank
FROM bucketed
GROUP BY amount_bucket
ORDER BY rate_rank;
