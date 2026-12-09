-- Class balance: how rare is fraud?
SELECT
    CASE WHEN Class = 1 THEN 'fraud' ELSE 'normal' END AS class,
    COUNT(*)                                            AS transactions,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4)  AS pct_of_transactions
FROM tx
GROUP BY 1
ORDER BY transactions DESC;
