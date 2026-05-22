-- ================================================================
-- analytics_queries.sql  |  12 business-intelligence queries
-- Run against a fully-loaded expenses_db (schema.sql + inserts.sql)
-- ================================================================

-- ── Q01_flagged_by_reason ────────────────────────────────────────
-- Count and total INR spend by flag reason (exploded on ';' separator)
SELECT
    TRIM(flag_part)                         AS flag_reason,
    COUNT(*)                                AS txn_count,
    SUM(amount_inr)                         AS total_inr,
    ROUND(AVG(amount_inr), 2)               AS avg_inr
FROM ledger_entries,
     LATERAL UNNEST(
         STRING_TO_ARRAY(flag_reason, ';')
     ) AS t(flag_part)
WHERE is_flagged = TRUE
  AND flag_reason IS NOT NULL
GROUP BY TRIM(flag_part)
ORDER BY txn_count DESC;


-- ── Q02_department_budget_utilisation ────────────────────────────
-- Budget vs actual spend per cost centre (uses pre-built view)
SELECT
    dept_name,
    cc_code,
    budget_inr,
    spent_inr,
    remaining_inr,
    utilisation_pct,
    CASE
        WHEN utilisation_pct  > 100 THEN 'OVER_BUDGET'
        WHEN utilisation_pct >= 80  THEN 'WARNING'
        WHEN utilisation_pct >= 50  THEN 'ON_TRACK'
        ELSE                             'UNDER_UTILISED'
    END AS budget_status
FROM v_department_budget_utilisation;


-- ── Q03_top_vendors_by_spend ─────────────────────────────────────
-- Top 20 vendors by total approved spend (de-duped)
SELECT
    v.canonical_name                        AS vendor,
    v.vendor_type,
    COUNT(le.entry_id)                      AS txn_count,
    SUM(le.amount_inr)                      AS total_inr,
    ROUND(AVG(le.amount_inr), 2)            AS avg_inr,
    MAX(le.entry_date)                      AS last_txn_date
FROM vendors v
JOIN ledger_entries le ON le.vendor_id = v.vendor_id
WHERE le.approval_status = 'approved'
  AND le.is_duplicate    = FALSE
  AND le.is_personal     = FALSE
GROUP BY v.canonical_name, v.vendor_type
ORDER BY total_inr DESC
LIMIT 20;


-- ── Q04_monthly_spend_trend ──────────────────────────────────────
-- Month-over-month spend trend (all approved, non-duplicate entries)
SELECT
    DATE_TRUNC('month', entry_date)::DATE   AS month,
    COUNT(*)                                AS txn_count,
    SUM(amount_inr)                         AS total_inr,
    SUM(amount_inr)
        - LAG(SUM(amount_inr)) OVER (ORDER BY DATE_TRUNC('month', entry_date))
                                            AS mom_delta_inr
FROM ledger_entries
WHERE approval_status = 'approved'
  AND is_duplicate = FALSE
  AND entry_date IS NOT NULL
GROUP BY DATE_TRUNC('month', entry_date)
ORDER BY month;


-- ── Q05_personal_expenses_by_employee ────────────────────────────
-- Personal (non-reimbursable) expenses per employee, flagged or not
SELECT
    e.full_name                             AS employee,
    d.dept_name                             AS department,
    COUNT(le.entry_id)                      AS personal_txn_count,
    SUM(le.amount_inr)                      AS total_personal_inr,
    MAX(le.entry_date)                      AS latest_txn_date
FROM ledger_entries le
JOIN employees   e ON le.submitted_by = e.employee_id
JOIN departments d ON e.dept_id       = d.dept_id
WHERE le.is_personal = TRUE
GROUP BY e.full_name, d.dept_name
ORDER BY total_personal_inr DESC;


-- ── Q06_high_value_transactions ──────────────────────────────────
-- Transactions ≥ ₹1 Cr — approval status and flag breakdown
SELECT
    le.txn_ref,
    le.entry_date,
    le.amount_inr,
    v.canonical_name                        AS vendor,
    ec.category_name                        AS category,
    e.full_name                             AS submitted_by,
    d.dept_name                             AS department,
    le.approval_status,
    le.is_flagged,
    le.flag_reason
FROM ledger_entries le
LEFT JOIN vendors            v  ON le.vendor_id    = v.vendor_id
LEFT JOIN expense_categories ec ON le.category_id  = ec.category_id
LEFT JOIN employees          e  ON le.submitted_by = e.employee_id
LEFT JOIN cost_centers       cc ON le.cost_center_id = cc.cc_id
LEFT JOIN departments        d  ON cc.dept_id       = d.dept_id
WHERE le.amount_inr >= 10000000   -- ₹1 Cr
  AND le.is_duplicate = FALSE
ORDER BY le.amount_inr DESC;


-- ── Q07_duplicate_transactions ───────────────────────────────────
-- All duplicate entries paired with their original
SELECT
    dup.txn_ref                             AS duplicate_txn,
    dup.entry_date                          AS dup_date,
    dup.amount_inr                          AS dup_amount_inr,
    orig.txn_ref                            AS original_txn,
    orig.entry_date                         AS orig_date,
    orig.amount_inr                         AS orig_amount_inr,
    v.canonical_name                        AS vendor,
    e.full_name                             AS submitted_by
FROM ledger_entries dup
JOIN ledger_entries orig ON orig.txn_ref    = dup.duplicate_of
LEFT JOIN vendors   v   ON dup.vendor_id   = v.vendor_id
LEFT JOIN employees e   ON dup.submitted_by = e.employee_id
WHERE dup.is_duplicate = TRUE;


-- ── Q08_receipt_compliance ───────────────────────────────────────
-- Receipt attachment compliance by department — % missing where required
WITH receipt_required AS (
    SELECT
        d.dept_name,
        COUNT(*)                            AS txns_above_threshold,
        SUM(CASE WHEN le.receipt_attached = FALSE THEN 1 ELSE 0 END)
                                            AS missing_receipts
    FROM ledger_entries le
    JOIN cost_centers  cc ON le.cost_center_id = cc.cc_id
    JOIN departments   d  ON cc.dept_id        = d.dept_id
    JOIN expense_categories ec ON le.category_id = ec.category_id
    WHERE le.amount_inr > ec.receipt_threshold_inr
      AND le.is_duplicate = FALSE
      AND le.is_personal  = FALSE
)
SELECT
    dept_name,
    txns_above_threshold,
    missing_receipts,
    ROUND(missing_receipts::NUMERIC / NULLIF(txns_above_threshold, 0) * 100, 2)
                                            AS missing_pct
FROM receipt_required
ORDER BY missing_pct DESC;


-- ── Q09_currency_exposure ────────────────────────────────────────
-- Foreign-currency exposure by currency and department (non-INR only)
SELECT
    le.original_currency                    AS currency,
    d.dept_name                             AS department,
    COUNT(*)                                AS txn_count,
    SUM(le.amount_raw_value)                AS total_foreign,
    SUM(le.amount_inr)                      AS total_inr_equivalent,
    ROUND(AVG(le.exchange_rate_used), 4)    AS avg_rate_used
FROM ledger_entries le
JOIN cost_centers  cc ON le.cost_center_id = cc.cc_id
JOIN departments   d  ON cc.dept_id        = d.dept_id
WHERE le.original_currency <> 'INR'
  AND le.is_duplicate = FALSE
GROUP BY le.original_currency, d.dept_name
ORDER BY total_inr_equivalent DESC;


-- ── Q10_category_spend_breakdown ─────────────────────────────────
-- Spend by expense category — approved, non-personal, non-duplicate
SELECT
    ec.category_code,
    ec.category_name,
    ec.is_reimbursable,
    COUNT(le.entry_id)                      AS txn_count,
    SUM(le.amount_inr)                      AS total_inr,
    ROUND(
        SUM(le.amount_inr) * 100.0
        / NULLIF(SUM(SUM(le.amount_inr)) OVER (), 0),
        2
    )                                       AS pct_of_total
FROM expense_categories ec
LEFT JOIN ledger_entries le
    ON le.category_id  = ec.category_id
    AND le.approval_status = 'approved'
    AND le.is_duplicate    = FALSE
    AND le.is_personal     = FALSE
GROUP BY ec.category_code, ec.category_name, ec.is_reimbursable
ORDER BY total_inr DESC NULLS LAST;


-- ── Q11_submitter_activity ───────────────────────────────────────
-- Per-employee submission stats: volume, total INR, flagged %, personal %
SELECT
    e.full_name                             AS employee,
    d.dept_name                             AS department,
    COUNT(le.entry_id)                      AS submissions,
    SUM(le.amount_inr)                      AS total_inr,
    ROUND(AVG(le.amount_inr), 2)            AS avg_inr,
    SUM(CASE WHEN le.is_flagged   THEN 1 ELSE 0 END)
                                            AS flagged_count,
    ROUND(
        SUM(CASE WHEN le.is_flagged   THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(le.entry_id), 0) * 100, 1
    )                                       AS flagged_pct,
    SUM(CASE WHEN le.is_personal  THEN 1 ELSE 0 END)
                                            AS personal_count
FROM ledger_entries le
JOIN employees   e ON le.submitted_by = e.employee_id
JOIN departments d ON e.dept_id       = d.dept_id
WHERE le.is_duplicate = FALSE
GROUP BY e.full_name, d.dept_name
ORDER BY total_inr DESC;


-- ── Q12_under_review_aging ───────────────────────────────────────
-- Under-review transactions grouped by age bucket (days since entry_date)
SELECT
    CASE
        WHEN (CURRENT_DATE - entry_date) <= 7   THEN '0–7 days'
        WHEN (CURRENT_DATE - entry_date) <= 30  THEN '8–30 days'
        WHEN (CURRENT_DATE - entry_date) <= 90  THEN '31–90 days'
        ELSE                                         '90+ days'
    END                                     AS age_bucket,
    COUNT(*)                                AS txn_count,
    SUM(amount_inr)                         AS total_inr,
    MIN(entry_date)                         AS oldest_txn,
    MAX(entry_date)                         AS newest_txn
FROM ledger_entries
WHERE approval_status = 'under_review'
  AND entry_date IS NOT NULL
GROUP BY 1
ORDER BY MIN(CURRENT_DATE - entry_date);

