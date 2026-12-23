# AI-Powered Vehicle Fault Diagnosis

Machine-learning system that reads a vehicle **Diagnostic Trouble Code (DTC)** such as `P0301` and predicts how **severe** the fault is, which **vehicle system** is affected, and what to **check first**. Results are combined into a vehicle **health score** and shown on a web dashboard.

**Live demo:** https://dtc-ai-fault-diagnosis.onrender.com/

## Why this project
A fault code alone does not tell a driver how serious the problem is or where to look. A lookup table only works for codes it already contains, while a car can send many more, including manufacturer-specific ones. This project uses text classification so that **unseen codes still get a best-effort answer**, clearly flagged when confidence is low.

## Features
- Predicts **severity** (Low / Medium / High) and **system** (24 classes, e.g. Ignition & misfire, Emission control) from the code description
- **Health score** (100 minus fault deductions) with a Normal / Warning / Critical status
- **Recommended first check**, taken from the most similar expert-labelled code in the same system (the source code is shown)
- **Confidence scores** and a "verify with a technician" flag for uncertain predictions
- Flask **web dashboard** with quick scenarios, history and print-to-PDF
- Script to **read live codes from a vehicle's OBD-II port** (ELM327 adapter)

## How unknown codes are handled
| Level | Situation | Answer comes from |
|---|---|---|
| 1 | Code is in the 158 expert-labelled codes | Exact lookup |
| 2 | Code is in the SAE generic table (2,066 codes) | Known description, ML predicts severity and system |
| 3 | A description is supplied | ML on the description text |
| 4 | Manufacturer-specific or unlisted code | ML on the code pattern only, flagged **low confidence** |

An unexplained code is never rated Low (safety floor: Medium). The real meaning of a manufacturer-specific code exists only in the carmaker's service data, so no model can fully decode it.

## Method
- **Features:** TF-IDF on the description (word 1-2-grams and character 2-5-grams) plus one-hot code-prefix features
- **Models compared:** majority baseline, Logistic Regression, Linear SVM, Random Forest
- **Deployed model:** Logistic Regression, because it outputs probabilities for the confidence flag
- **Leakage control:** `alert_level` and `health_deduction` are fixed functions of severity, so they are excluded from the inputs
- **Evaluation:** repeated (10x) grouped 5-fold cross-validation on the 158 expert-labelled codes. Near-duplicate codes (e.g. Bank 1 / Bank 2) are kept in the same fold. The extra codes are used for training only, never for testing.

## Results
Macro-averaged, mean of 10 repeated grouped 5-fold runs (accuracy standard deviation about 3 points).

| Model | Severity accuracy | Severity F1 | System accuracy (24 classes) | System F1 |
|---|---|---|---|---|
| Majority baseline | 48.5% | 22.2% | 10.8% | 0.9% |
| Logistic Regression | 81.2% | 77.7% | 76.6% | 74.2% |
| Linear SVM | 82.0% | 79.1% | 77.6% | 74.9% |
| Random Forest | 70.4% | 67.3% | 70.5% | 68.3% |

Using only the code pattern (no description): about 69% severity and 53% system accuracy.

The differences between Logistic Regression and Linear SVM are within the noise of a 158-sample test set. Full tables are in `reports/`.

## Data
| File | Contents |
|---|---|
| `data/shortlisted_dtc_project.csv` | 158 expert-labelled DTCs, 13 columns (the test set) |
| `data/sae_dtc_table.csv` | 2,066 SAE generic codes with descriptions |
| `data/dtc_corpus.csv` | Both merged (2,098 codes). The additional codes carry weaker rule-based labels, produced by `src/dtc_rules.py`, and are used for training only |

## Quick start
```bash
git clone <this-repository>
cd <repository-folder>
python3 -m pip install -r requirements.txt

python3 src/train.py             # evaluate, train and save models (about a minute)
python3 src/diagnose.py P0301 P0001 P1A2B
python3 src/test_engine.py       # sanity tests
python3 src/server.py            # dashboard at http://127.0.0.1:8000
```
Or open `dashboard.html` directly for the 158 expert codes (no server needed).

## Read codes from a real vehicle
Plug an ELM327 adapter into the OBD-II port, switch the ignition on, then:
```bash
python3 src/read_obd.py --port <your-port> --send     # then press "Load codes read from car" on the dashboard
python3 src/read_obd.py --simulate P0301 P1A2B        # no car needed
```
Reads stored and pending codes and never clears them. **Tested with simulated data only; not yet validated on a real vehicle.**

## Deploy (Render)
- Build command: `pip install -r requirements-deploy.txt && python src/train.py --final-only`
- Start command: `gunicorn --chdir src server:app`
- Environment variable: `PYTHON_VERSION=3.11.9`

## Project structure
```
data/                 datasets
src/train.py          evaluation and model training
src/diagnose.py       diagnosis engine (lookup, ML, solution retrieval)
src/dtc_rules.py      code-structure parsing and rule-based labels
src/build_corpus.py   builds the expanded corpus
src/read_obd.py       reads codes from a vehicle via ELM327
src/server.py         Flask API and dashboard server
src/eval_labels.py    independent test on hand-labelled codes
src/test_engine.py    tests
models/               saved models
reports/              result tables
dashboard.html        web dashboard
```

## Limitations
- Only 158 expert-labelled codes, so scores are uncertain by roughly 3-6 points
- Labels for the extra codes are rule-based, so results using them are optimistic. An independent test (`reports/label_me_100.csv`, then `python3 src/eval_labels.py`) is the proper check
- Manufacturer-specific codes get only a low-confidence estimate
- The suggestions are advice, not a replacement for a qualified technician

## Tech stack
Python, scikit-learn, pandas, NumPy, Flask, gunicorn, HTML/CSS/JavaScript

## Build By
Ankita Babar. MIT Academy of Engineering.

## Acknowledgements
The SAE generic code descriptions in `data/sae_dtc_table.csv` come from the [python-OBD](https://github.com/brendan-w/python-OBD) library (GPL-2.0).
