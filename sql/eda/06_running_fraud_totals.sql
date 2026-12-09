-- Running fraud totals over the 48 elapsed hours (window SUM ... ROWS UNBOUNDED PRECEDING).
WITH per_hour AS (
    SELECT
        CAST(FLOOR(Time / 3600) AS INTEGER)  AS elapsed_hour,
        COUNT(*)                             AS transactions,
        SUM(Class)                           AS frauds,
        SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END) AS fraud_amount
    FROM tx
    GROUP BY 1
)
SELECT
    elapsed_hour,
    transactions,
    frauds,
    ROUND(fraud_amount, 2) AS fraud_amount,
    SUM(frauds)       OVER (ORDER BY elapsed_hour ROWS UNBOUNDED PRECEDING)            AS cum_frauds,
    ROUND(SUM(fraud_amount) OVER (ORDER BY elapsed_hour ROWS UNBOUNDED PRECEDING), 2) AS cum_fraud_amount,
    ROUND(AVG(frauds) OVER (ORDER BY elapsed_hour ROWS BETWEEN 5 PRECEDING AND CURRENT ROW), 2) AS frauds_6h_moving_avg
FROM per_hour
ORDER BY elapsed_hour;
