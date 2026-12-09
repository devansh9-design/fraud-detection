-- Day 1 vs day 2: is the fraud rate stable over the two days? (matters for a time split)
SELECT
    CASE WHEN Time < 86400 THEN 'day 1' ELSE 'day 2' END AS day,
    COUNT(*)                                AS transactions,
    SUM(Class)                              AS frauds,
    ROUND(100.0 * AVG(Class), 4)            AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END), 2) AS fraud_amount
FROM tx
GROUP BY 1
ORDER BY 1;
