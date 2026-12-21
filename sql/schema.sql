-- Credora Finance: PostgreSQL schema (non-destructive; run in a development database).
-- This file intentionally contains no DROP statements and no synthetic seed rows.
CREATE TABLE IF NOT EXISTS customers (
  customer_id VARCHAR(12) PRIMARY KEY,
  first_name VARCHAR(50), last_name VARCHAR(50), gender VARCHAR(10),
  date_of_birth DATE, age SMALLINT CHECK (age BETWEEN 18 AND 100),
  marital_status VARCHAR(20), dependents SMALLINT CHECK (dependents >= 0),
  education VARCHAR(40), employment_type VARCHAR(30), occupation VARCHAR(80),
  annual_income NUMERIC(14,2) CHECK (annual_income >= 0),
  city VARCHAR(60), state VARCHAR(60), residence_type VARCHAR(30),
  years_at_residence SMALLINT CHECK (years_at_residence >= 0),
  email VARCHAR(160), phone VARCHAR(24), kyc_status VARCHAR(20),
  customer_since DATE
);
CREATE TABLE IF NOT EXISTS credit_history (
  credit_id VARCHAR(12) PRIMARY KEY,
  customer_id VARCHAR(12) NOT NULL UNIQUE REFERENCES customers(customer_id),
  as_of_date DATE NOT NULL, credit_score SMALLINT CHECK (credit_score BETWEEN 300 AND 900),
  num_open_accounts SMALLINT, num_credit_inquiries_6m SMALLINT,
  credit_utilization_ratio NUMERIC(5,4) CHECK (credit_utilization_ratio BETWEEN 0 AND 1),
  num_late_payments_30d SMALLINT, num_late_payments_90d SMALLINT,
  num_defaults_prior SMALLINT, bankruptcies SMALLINT,
  total_credit_limit NUMERIC(14,2), total_outstanding_debt NUMERIC(14,2),
  oldest_account_age_months SMALLINT
);
CREATE TABLE IF NOT EXISTS loan_applications (
  application_id VARCHAR(12) PRIMARY KEY,
  customer_id VARCHAR(12) NOT NULL REFERENCES customers(customer_id),
  application_date DATE NOT NULL, loan_type VARCHAR(30) NOT NULL,
  loan_purpose VARCHAR(80), requested_amount NUMERIC(14,2) CHECK (requested_amount > 0),
  loan_term_months SMALLINT, interest_rate NUMERIC(6,3),
  applicant_monthly_income NUMERIC(14,2), existing_emi NUMERIC(14,2),
  debt_to_income_ratio NUMERIC(7,4), collateral_flag SMALLINT,
  approval_status VARCHAR(20), approved_amount NUMERIC(14,2),
  decision_date DATE, disbursed_flag SMALLINT,
  loan_default SMALLINT CHECK (loan_default IN (0,1)),
  CHECK (decision_date IS NULL OR decision_date >= application_date),
  CHECK (loan_default IS NULL OR disbursed_flag = 1)
);
CREATE TABLE IF NOT EXISTS transactions (
  transaction_id VARCHAR(14) PRIMARY KEY,
  customer_id VARCHAR(12) NOT NULL REFERENCES customers(customer_id),
  transaction_date DATE NOT NULL, transaction_type VARCHAR(12),
  category VARCHAR(40), channel VARCHAR(30),
  amount NUMERIC(14,2) CHECK (amount >= 0), balance_after NUMERIC(14,2)
);
CREATE INDEX IF NOT EXISTS idx_credit_customer ON credit_history(customer_id);
CREATE INDEX IF NOT EXISTS idx_loan_customer ON loan_applications(customer_id);
CREATE INDEX IF NOT EXISTS idx_loan_date ON loan_applications(application_date);
CREATE INDEX IF NOT EXISTS idx_loan_default ON loan_applications(loan_default);
CREATE INDEX IF NOT EXISTS idx_txn_customer_date ON transactions(customer_id,transaction_date);

-- Bulk-load order: customers -> credit_history -> loan_applications -> transactions.
-- Use parameterised ETL or psql \copy in a controlled development environment.
-- Never load the sample INSERT statements from the original draft blindly:
-- their foreign keys do not all reference the six sample customer rows.
