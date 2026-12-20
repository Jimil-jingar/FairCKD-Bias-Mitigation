# FairCKD – Testing report

All results below were produced on 20 Dec 2026 against the local API (`start.bat`, http://localhost:8000).

| Level | Tool | What was tested | Result | Report |
|---|---|---|---|---|
| Unit + integration | pytest | model, statistics, data loaders, API, database | **103 passed** | `run_tests.bat` |
| API (functional) | Postman (run with newman) | 8 requests: /health, /predict, /explain, /compare, /fairness, /predictions, invalid input → 422 | **8/8 requests, 15/15 assertions passed**, mean response 87 ms | `postman/report/FairCKD_postman_report.html` |
| Load / performance | Apache JMeter 5.6.3 | 20 concurrent users × 25 loops, GET /health + POST /predict (1,000 requests) | **0 % errors**, mean 7 ms, 95th percentile 16 ms, ~102 requests/s | `jmeter/report/html/index.html` |
| Load (Python) | `load_test.py` | 10 concurrent clients | 20/20 OK | `load_test_results.csv` |
| Web quality | Google Lighthouse (desktop) | PWA (`/app/`) and project website (`/website/`) | PWA: Performance 100, Accessibility 100, Best practices 100, SEO 100. Website: 97 / 93 / 100 / 100 | `lighthouse/fairckd_app.report.html`, `lighthouse/fairckd_website.report.html` |
| Database | DBeaver 26.3 | SQLite prediction store `data/fairckd.db`, table `predictions` | every API prediction is stored (incl. the 500 JMeter requests) | `dbeaver/dbeaver_predictions_table.png` |
| Continuous integration | GitHub Actions | runs pytest on every push | configured | `.github/workflows/ci.yml` |

## How to re-run

```
start.bat                                   (API + app)
newman run testing/postman/FairCKD.postman_collection.json
jmeter -n -t testing/jmeter/fairckd_load_test.jmx -Jusers=20 -Jloops=25 -l results.jtl -e -o report
testing\lighthouse\run_lighthouse.bat
```

DBeaver: New connection → SQLite → file `data/fairckd.db` → open table `predictions`.
