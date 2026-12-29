# MediSlot — Hospital Appointment No-Show Prediction Research System

![Python](https://img.shields.io/badge/Python-3.12-blue) ![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black) ![REST API](https://img.shields.io/badge/REST%20API-JSON-blue) ![ML](https://img.shields.io/badge/ML-scikit--learn-orange) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

live website :- https://medislot-akshay.onrender.com/

**Developer:** Akshay Gupta · [GitHub](https://github.com/Akshay-M-Gupta)

##Dataset ##and ##Project ##Scope

MediSlot uses 1,200 synthetic appointment records generated with Python. No real patient or hospital data is used. Users can enter details such as appointment timing, previous missed appointments, and reminder status to receive a simulated no-show risk prediction. The project does not currently integrate with a real patient or hospital database and is intended as a machine learning research prototype. It has not been clinically validated and should not be used for real clinical or operational decisions.

## Aim

**Help learners explore how scheduling factors relate to missed visits in a fictional clinic.**

## What the project does
- Beginner-friendly Flask dashboard with a step-by-step explanation and a prediction form.
- Compares majority-class baseline, logistic regression and random forest.
- Uses 1,200 reproducible, explicitly synthetic training examples; reports validation and holdout metrics.
- Provides automated tests, a Windows executable build workflow and Render deployment configuration.

## Step-by-Step Walkthrough & Live Outputs

### Step 1 — Flask Scheduling Dashboard
Landing page introducing the appointment no-show simulation workflow, input form, and model safeguards.

![MediSlot Home Dashboard](docs/screenshots/01-home.png)

### Step 2 — Real-Time No-Show Risk Prediction
Submitting sample scheduling inputs (`lead_days: 45`, `prior_missed_demo: 4`, `reminder: No`, `Afternoon`, `Monday`) returns a `62%` higher synthetic no-show score from the selected Logistic regression model.

![MediSlot No-Show Prediction Output](docs/screenshots/02-prediction.png)

### Step 3 — REST API & Live JSON Exchange Inspector
Built-in API inspector showing the live `POST /api/v1/predict` JSON request payload and `HTTP 200` response returned by the Flask server.

![MediSlot REST API Inspector](docs/screenshots/03-api-inspector.png)

## Working flow
```mermaid
flowchart LR
    A[Demo inputs] --> B[Flask REST API validation]
    B --> C[Feature vector]
    C --> D[Selected model]
    D --> E[Educational output]
```

## Technology stack
Python 3.12, Flask, REST API (JSON), scikit-learn, HTML, CSS, JavaScript, Gunicorn, Waitress, GitHub Actions.

## Quick start
Install Python 3.12. Download the repository as a ZIP and extract it, or clone it using: 

```bash
git clone https://github.com/Akshay-M-Gupta/MediSlot-A-smart-appointment-scheduling-and-no-show-awareness..git
cd "MediSlot-A-smart-appointment-scheduling-and-no-show-awareness."
```

Open a terminal inside the project.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux.

```bash
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). No API key or database setup is needed.

## REST API documentation

| Method | Endpoint | Response |
| --- | --- | --- |
| GET | `/health/` | Service status |
| GET | `/api/v1/models` | Evaluation metrics and selected model |
| POST | `/api/v1/predict` | Simulated score, model name and educational warning |

Example JSON submitted to `POST /api/v1/predict` with header `Content-Type: application/json`:

```json
{"lead_days":14,"prior_missed_demo":0,"reminder":1,"morning":1,"weekday":0}
```

The API returns 200 for valid inputs, 400 for invalid or malformed JSON, 415 for unsupported content type and 413 for an oversized request. All fields are required; extra fields are rejected. The website calls this endpoint directly and includes a visible JSON request/response inspector.

## Windows standalone executable
After this project is on GitHub, run the **Windows standalone executable** workflow in Actions. Download and extract the workflow artifact, then double-click the EXE. The app launches a local browser on an automatically selected port; keep its console open and press Ctrl+C to exit. No separate Python install should be necessary for a successful Windows x64 build. The workflow uses a Windows runner and smoke-tests the actual compiled executable. Windows SmartScreen or antivirus may warn about an unsigned file; verify the source before running. Compatibility on every device is not guaranteed.

The source package itself does not contain a compiled Windows executable.

## Research methodology
- Fixed random seed; generated records and labels, not observations from real people or websites.
- Stratified 60/20/20 train/validation/test split.
- Select a model by validation F1; report each candidate's untouched test accuracy, precision, recall and F1. Refit the selected model on train plus validation for the demo.
- Scores are not calibrated real-world probabilities.
- See [evaluation results](docs/evaluation.json) and [synthetic sample CSV](data/synthetic_demo.csv). Reproduce with `python scripts/export_study.py`.

## Testing
```bash
python -m unittest discover -s tests
python launcher.py --smoke-test
```

## Deployment
The included `render.yaml` describes a free Render web service. Import the repository as a Blueprint, review the Free plan, and deploy. No paid database is required. Free hosting can sleep and has usage limits. A deployment URL is not available until hosting succeeds.

## Project structure
- `app.py`: Flask web application and versioned REST endpoints
- `analysisapp/`: deterministic dataset and ML training
- `tests/`: API and integration tests
- `templates/`, `static/`: interface
- `data/`, `docs/`, `scripts/`: research artifacts
- `.github/workflows/`: CI and Windows packaging
- `launcher.py`: local-only desktop launch entry point

## Limitations
Never use predictions for real patient scheduling, clinical triage or eligibility. Synthetic results are not evidence of real-world accuracy. Real data requires lawful access, careful independent validation and privacy safeguards.

## Contributions and security
See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). License choice is reserved for the owner.

## Suggested GitHub topics
python, flask, rest-api, healthcare-analytics, appointment-scheduling, no-show-prediction, machine-learning, scikit-learn, research-project
