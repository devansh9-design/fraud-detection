-- Amount distribution, fraud vs normal.
SELECT
    CASE WHEN Class = 1 THEN 'fraud' ELSE 'normal' END AS class,
    COUNT(*)                                     AS n,
    ROUND(MIN(Amount), 2)                        AS min,
    ROUND(QUANTILE_CONT(Amount, 0.25), 2)        AS p25,
    ROUND(MEDIAN(Amount), 2)                     AS median,
    ROUND(AVG(Amount), 2)                        AS mean,
    ROUND(QUANTILE_CONT(Amount, 0.75), 2)        AS p75,
    ROUND(QUANTILE_CONT(Amount, 0.99), 2)        AS p99,
    ROUND(MAX(Amount), 2)                        AS max,
    ROUND(100.0 * AVG(CASE WHEN Amount = 0 THEN 1 ELSE 0 END), 2) AS pct_zero_amount
FROM tx
GROUP BY 1
ORDER BY class;
