# Viewing the predictions table in DBeaver

Every call to `POST /predict`, `/explain` or `/compare` (from the PWA, Postman, JMeter or any client) is stored
in the table **`predictions`** of the FairCKD database.

## SQLite (default, nothing to install except DBeaver)
1. Start FairCKD with `start.bat` and make at least one prediction (PWA: http://localhost:8000/app/).
2. DBeaver → **Database → New Database Connection → SQLite → Next**.
3. **Path**: `data\fairckd.db` inside the FairCKD folder → **Finish** (accept the driver download the first time).
4. Open **Tables → predictions** → tab **Data**. Press **F5** to refresh after new predictions.
5. The readable view **`v_predictions`** (under *Views*) shows risk and threshold in %, and the decision as text.

## PostgreSQL (optional)
```
set DATABASE_URL=postgresql+psycopg://postgres:<password>@localhost:5432/fairckd
python -m pip install "psycopg[binary]"
start.bat
```
The table and view are created automatically. In DBeaver: **New Database Connection → PostgreSQL**.

## Useful queries
```sql
-- latest predictions
SELECT * FROM v_predictions ORDER BY id DESC LIMIT 20;

-- how often the unfair and fair model were used, and their flag rate per group
SELECT attribute, patient_group, model_kind, COUNT(*) AS n,
       ROUND(AVG(CASE WHEN ckd THEN 1.0 ELSE 0 END) * 100, 1) AS flagged_percent
FROM predictions GROUP BY attribute, patient_group, model_kind ORDER BY attribute, patient_group, model_kind;

-- API latency
SELECT model_kind, ROUND(AVG(latency_ms), 2) AS avg_ms, MAX(latency_ms) AS max_ms FROM predictions GROUP BY model_kind;
```

## Columns
| Column | Meaning |
|---|---|
| id, created_at | row number, time (UTC) |
| patient_id | optional ID typed by the user |
| dataset, feature_set, attribute | which model configuration was used |
| patient_group | the patient's group for the fairness attribute (given or inferred from age / sex) |
| model_kind, model_name | `fair` (FairCKD), `unfair`, `reweighing` or `expgrad` |
| probability, threshold, ckd | CKD probability, the threshold applied (group-specific for FairCKD), decision |
| latency_ms | model prediction time |
| inputs | the patient values (JSON) |
| top_factors | SHAP contributions in percentage points (JSON, for /explain and /compare) |
