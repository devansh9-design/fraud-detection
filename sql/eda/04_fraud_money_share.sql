-- How much money does fraud account for?
SELECT
    ROUND(SUM(Amount), 2)                                         AS total_amount,
    ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END), 2)     AS fraud_amount,
    ROUND(100.0 * SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END) / SUM(Amount), 4) AS fraud_pct_of_amount,
    ROUND(100.0 * AVG(Class), 4)                                  AS fraud_pct_of_count
FROM tx;
