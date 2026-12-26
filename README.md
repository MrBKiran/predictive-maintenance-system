# Predictive Maintenance System

**Live page:** https://mrbkiran.github.io/predictive-maintenance-system/

## What it does

A machine reports its temperatures, speed, torque and tool wear. This project scores each reading for how much it resembles past failures, raises an alert when the score passes a cut-off, and shows which readings moved the score. Readings outside anything seen in training are marked for a person to inspect. You can score one reading or replay a CSV.

The cut-off comes from an alert budget: about 50 alerts per 1,000 readings.

The training data is synthetic, and one row is one moment. The score cannot say how many hours are left before a breakdown.

## Architecture

```mermaid
flowchart TD
    csv[("AI4I 2020 CSV")] --> sensors["sensors.py<br/>allowed columns, units,<br/>reject bad rows"]
    sensors --> features["features.py<br/>temperature gap, power,<br/>torque x wear"]
    features --> train["train.py<br/>logistic, forest and<br/>isolation forest"]
    train --> cut["alerts.py<br/>cut-off from the alert budget"]
    cut --> model[("artifacts/model.joblib")]
    train --> report[("reports/metrics.json")]
    model --> app["Streamlit app<br/>score, explain, flag"]
    model --> export["export.py<br/>forest as plain numbers"]
    export --> json[("docs/data.json")]
    json --> page["Web page<br/>scores in the browser"]
```

| File | What it does |
|---|---|
| `src/pm/sensors.py` | Lists the only columns the model may see, with units, and rejects impossible readings |
| `src/pm/features.py` | Adds temperature difference, mechanical power, and torque times wear |
| `src/pm/train.py` | Compares the models on two different splits, picks one on validation, reports it on test |
| `src/pm/alerts.py` | Sets the cut-off, scores readings, explains a score and flags unseen values |
| `src/pm/sample.py` | Invented readings for the tests and the demo |
| `src/pm/export.py` | Writes the forest's trees and the cut-off for the web page |
| `app/streamlit_app.py` | One-reading form and file replay |
| `docs/` | The web page: the same forest in JavaScript |

The row ID, product ID and the five failure-type columns never reach the model. A test flips every one of them and checks that scores stay the same.

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pm.train
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Tests run offline on invented examples and need no account.

## Web page

`docs/` is a static page. It runs the chosen forest in the browser, so the readings you enter never leave it.

```
python -m http.server -d docs
```

Then open http://localhost:8000. To refresh the page's data, run `python -m pm.export` with `PYTHONPATH=src` after the steps above. `tests/test_site.py` checks the page against the Python code and needs Node.

## Data

Download the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip) (UCI 601, CC BY 4.0) to `data/raw/ai4i.zip`. It is not committed here.

## Results

Test split: 1,500 rows with 51 failures (3.4%), seed 42.

| model | average precision | failures caught | alerts that were right | alerts per 1,000 |
|---|---|---|---|---|
| logistic, raw readings | 0.386 | 63% | 39% | 55 |
| logistic, with derived features | 0.443 | 63% | 38% | 57 |
| forest, raw readings | 0.664 | 80% | 44% | 62 |
| **forest, with derived features** | **0.905** | **88%** | **58%** | **52** |
| isolation forest (normal rows only) | 0.188 | 27% | 22% | 43 |

The derived features help the forest most. Every heat, power and overstrain failure in the test rows was caught, but only 2 of 8 tool-wear failures.

**Row order matters.** Training on the first 70% of rows and testing on the last 15% lowers the chosen model to 0.790 average precision and 76% of failures caught. The random split is the optimistic figure.

Full run record: `reports/metrics.json`.

## Limitations

The data is synthetic and its failures follow fairly simple rules, so real machines will be harder. Alerts are advisory and should not control equipment. The explanation shows what the score is sensitive to, not what caused a failure.
