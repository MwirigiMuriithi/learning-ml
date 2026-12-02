# Model Card — ChurnGuard `churn` v__.__.__

> Fill in every section. "Unknown" is an acceptable answer; an empty section is not. Keep this file next to the model in your repo and update it with every release.

## 1. Purpose & intended use
- **Decision supported:** (e.g. *which customers should the retention team call this week?*)
- **Intended users:** 
- **Out-of-scope uses (do NOT use for):** (e.g. *pricing decisions, credit decisions, anything about individual employees*)

## 2. Data
- **Training data:** source, time period, number of rows, label definition (*what exactly does "churn = Yes" mean and when is it known?*)
- **Known gaps / biases:** (e.g. *synthetic course data; no customers outside the original regions; ~1.5% missing bills*)
- **Data hash / version:** (`training_data_hash` from `metadata.json`)

## 3. Model
- **Type & hyper-parameters:** 
- **Pipeline steps:** 
- **Library versions:** (copy from `metadata.json`)
- **Seed & git commit:** 

## 4. Performance
| Metric | Overall |
|---|---|
| ROC-AUC | |
| Log-loss | |
| Accuracy @ threshold | |
| Brier score | |

**By segment** (copy the table, fill the numbers — large gaps between segments are a finding, not a failure):

| Segment | n | churn rate | ROC-AUC | recall @ threshold |
|---|---|---|---|---|
| Month-to-month | | | | |
| One year | | | | |
| Two year | | | | |
| Fiber optic | | | | |
| Senior citizens | | | | |

**Calibration:** mean predicted probability vs actual churn rate: ______ vs ______

## 5. Limitations & risks
- Where does the model perform poorly? 
- What happens when it is wrong? (*A false positive costs ___; a false negative costs ___*)
- Which input changes would make it unreliable? (*new contract types, price changes, a competitor launch…*)

## 6. Monitoring & operations
- **What is monitored:** (latency, 5xx, input drift via PSI, prediction distribution, performance when labels arrive)
- **Alert thresholds & owner:** (e.g. *PSI > 0.25 for 2 consecutive weeks → page the on-call ML engineer*)
- **Retraining policy:** (schedule, triggers, promotion gate)
- **Rollback procedure:** (*how do I go back to the previous version in under 5 minutes?*)

## 7. Ethics & fairness
- Sensitive attributes present or inferable: (`senior_citizen`…)
- Who is advantaged/disadvantaged by the model's errors? Is the retention offer *fair* across segments?
- Human oversight: who reviews decisions that matter?

## 8. Version history
| Version | Date | Change | Metrics | Approved by |
|---|---|---|---|---|
| v1.0.0 | | initial | | |
