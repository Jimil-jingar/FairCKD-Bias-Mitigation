# Sir ke saamne demo (~10 min), sab VS Code se

**Pehle se ready:** `start.bat` chala hua ho (2 kaali windows khuli rahein), VS Code mein `FairCKD` folder khula ho, aur notebook kernel **FairCKD (.venv)** select ho.

| # | VS Code mein kya kholna hai | Kya dikhana hai | Kya bolna hai |
|---|---|---|---|
| 1 | `README.md` + Explorer (folders) | `fairckd\`, `api\`, `app\`, `notebooks\`, `tests\` | "Har stage ka alag module hai: data, models, fairness, mitigation, proposed model, explain." |
| 2 | `notebooks\01_EDA.ipynb` | 3 datasets, KDIGO label, groups, heatmap, SMOTE, K-fold, 2021-23 data | "Training NHANES 2017-18 par, aur 2021-23 naya data jo model ne kabhi nahi dekha." |
| 3 | `notebooks\02_baselines.ipynb` | 7 models, group-wise detection, 8 methods, FairCKD-Select | "Accuracy achhi hai, lekin Asian aur Hispanic CKD patients zyada miss hote hain. **Ye bias hai.**" |
| 4 | ⭐ `notebooks\03_proposed_model.ipynb` → **Run All** (~30 sec) | Unfair vs FairCKD table, thresholds, `.joblib` save, ek patient | "Mera model: reweighing + Optuna + har group ka fixed threshold. Same patient ko hamesha same answer milta hai." |
| 5 | `fairckd\proposed.py` → `fit_group_thresholds` | Code | "Ye mera main formula hai." |
| 6 | `models\upgrade10\` | 32 saved models | "App aur API yahi models use karte hain." |
| 7 | `notebooks\04_evaluation.ipynb` | Summary, confusion matrix, group AUC, McNemar, **2021-23** | "Race gap 48% kam, statistically tested. 2021-23 par age gap 72% kam." |
| 8 | `notebooks\05_SHAP_ablation.ipynb` | Ablation, time, missed patients, SHAP | "Har component ka role, aur age par trade-off imaandari se." |
| 9 | Browser: `localhost:8501` → **Fair vs unfair** | Ek patient, do models | "Wahi saved model real use mein." |
| 10 | Browser: `localhost:8000/docs` → `/compare` → Try it out | Live API | "Koi bhi hospital software isse connect ho sakta hai." |
| 11 | VS Code: `data\fairckd.db` par click (SQLite Viewer) → `predictions` | Abhi wali prediction save hui dikhegi | "Har prediction database mein save hoti hai, audit ke liye." |
| 12 | Testing panel (flask icon) → ▶ | 100+ tests green | "Poora system tested hai." |
| 13 | Ctrl+Shift+P → Run Task → **Open website (offline)** | Naya "FairCKD model" + "System" section | "Saare results website par bhi hain." |

**Sir poochein tab hi dikhana:** PWA (`localhost:8000/app`), Postman (`testing\postman`), JMeter (`testing\jmeter`), Lighthouse, GitHub CI (`.github\workflows`), DBeaver, videos, aur paper outline (`Q1 Paper (upgrade-10)`).

**Closing line:** "Sir, research (notebooks, statistics, naye data par test) aur deployment (API, database, app), dono complete hain. Final 5-repeat results aur Q1 paper par kaam chal raha hai."

---

## Sir ke possible sawaal aur jawab
| Sawaal | Jawab |
|---|---|
| Aapka novelty kya hai? | Deterministic group thresholds (same patient = same answer, jabki ThresholdOptimizer randomised hai), nested Optuna tuning, aur **naye 2021-23 cohort par validation**, CDC assay bridging ke saath. |
| Group threshold kya hai? | Har group ka alag cut-off, taaki har group ke CKD patients ka detection rate barabar ho. Training folds ke out-of-fold scores se seekha jata hai, test data se nahi. |
| Age par accuracy kyun giri? | Buzurgon mein CKD bahut zyada common hai. Detection barabar karne ke liye jawanon ka threshold kam karna padta hai, jisse false alarms badhte hain. Ye fairness vs accuracy trade-off hai, aur report kiya hai. |
| Leakage to nahi? | Creatinine, ACR aur eGFR (label inputs) kabhi features nahi hain. Imputation, scaling aur Optuna sirf training folds ke andar hote hain (nested CV). |
| 2021-23 data alag kaise hai? | CDC ne urine albumin aur chemistry machines badli. Official bridging equations lagayi, jisse 55 labels badle. BP sirf oscillometric hai. |
| McNemar kyun? | Same patients par do models ka fark sach mein hai ya chance hai, ye check karne ke liye. b/c = sirf ek model sahi. |
| Results kitne pakke hain? | Abhi 1 CV repeat ke results hain (preliminary). Final 5 repeats ke saath chalega. Bootstrap 95% CI diye hain. |
| Reweighing ka kya role hai? | Ablation dikhata hai ki race par main fayda group thresholds se aata hai. Reweighing ka fayda kam hai. Ye honest finding hai. |
| Clinical use? | Decision curve: net benefit unfair model jitna hi hai. API + database se audit trail milta hai. Ye research prototype hai, medical device nahi. |
| Limitations? | Ek hi baar ka eGFR/ACR, sirf US data, 2021-23 mein Black patients ka risk kam predict hota hai (calibration), aur prediction ke waqt group pata hona chahiye. |
