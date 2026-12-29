# MediSlot — Smart Appointment Scheduling & Explainable No-Show Risk

**Live Application:** [https://medislot-akshay.onrender.com/](https://medislot-akshay.onrender.com/)  
**GitHub Repository:** [Akshay-M-Gupta/MediSlot](https://github.com/Akshay-M-Gupta/MediSlot-A-smart-appointment-scheduling-and-no-show-awareness.)  
**Development Level:** Research-Based Functional MVP *(not clinically validated)*  
**Developer:** Akshay Gupta

---

## Project Objectives
MediSlot transforms appointment scheduling research into a full-stack Flask + SQLite + scikit-learn web platform that:
1. Manages full appointment lifecycles across **Patient**, **Doctor**, and **Administrator** roles with database-enforced double-booking prevention.
2. Estimates appointment no-show risk using a model trained on **2,000 curated, patient-unique records** from the public Vitória Medical Appointment dataset—paired with Explainable AI factors and simulated reminder scheduling.
3. Provides an instant **Try Live Demo (No Registration)** mode with isolated per-visitor sessions, auto-expiry, and **Reset Demo**.

> **Clinical Disclaimer:** MediSlot is a research-based functional MVP and is **not clinically validated**. Risk scores are intended solely to prioritize reminders and scheduling support—never to deny, cancel, or deprioritize patient care.

---

## Working Features
- **No-Signup Try Live Demo:** One-click entry with role switching (`Demo Patient`, `Demo Doctor`, `Demo Admin`), isolated `demo_session_id` records, 2-hour inactivity expiry, and `Reset Demo`.
- **Patient Portal:** Registration/login, profile editor, department & doctor selection, live slot availability calendar, transactional booking, rescheduling, cancellation, waiting list auto-notification, simulated 24h/2h reminders, and downloadable **Confirmation PDF**.
- **Doctor Dashboard:** Availability & schedule management, upcoming/weekly visit KPIs, attendance tracking (`confirmed`, `completed`, `no_show`, `cancelled`), risk factors, and reminder queue trigger.
- **Administrator Dashboard:** Search, filter, and paginate appointments; manage departments and doctor availability; attendance & no-show analytics; downloadable **CSV** and **PDF** reports.
- **Dataset Explorer & Technical Docs:** Searchable/paginated real-world records (`/dataset`), architecture & model comparison (`/methodology`), and documented REST API (`/api/v1/predict`, `/api/v1/models`, `/api/v1/slots`, `/api/v1/dataset`, `/health/`).

---

## Technology Stack & Architecture
- **Backend:** Python 3.12, Flask 3.1, Gunicorn / Waitress, Werkzeug password hashing, CSRF token validation, rate limiting, CSP & security headers.
- **Database:** SQLite with foreign keys, `BEGIN IMMEDIATE` booking transactions, and partial unique index `uq_active_slot(doctor_id, appointment_date, slot_time)` preventing double booking.
- **Machine Learning & Reports:** scikit-learn 1.8, NumPy, ReportLab PDF generation.

```text
Browser UI (Patient / Doctor / Admin / Live Demo)
   │
   ▼
Flask App + CSRF + RBAC + Rate Limiter
   ├──► SQLite (Users, Departments, Doctors, Appointments, Waitlist, Reminders)
   └──► scikit-learn Pipeline (11 booking-time features -> Risk % + XAI Factors)
```

---

## Dataset Source, License & Preprocessing
- **Dataset:** Medical Appointment No Shows (Vitória, Brazil) — [Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments) / [OpenML ID 43439](https://www.openml.org/d/43439)
- **License:** `CC BY-NC-SA 4.0`
- **Record Counts:** `110,527` original → `2,000` cleaned, patient-unique records (`1,200` train / `400` validation / `400` test; `19.5%` no-show rate).
- **Leakage Prevention:** Restricted to 1 record per unique `PatientId`, ordered chronologically by `AppointmentDay`, using only features known at booking time (`lead_days`, `age`, `gender_f`, `scholarship`, `hypertension`, `diabetes`, `alcoholism`, `handicap`, `sms_received`, `appointment_weekday`, `scheduled_hour`).
- **Separate Demonstration Database:** Fictional clinic doctors, patients, `+91-0000-...` numbers, and `@example.com` emails are stored separately from the Vitória research dataset.

---

## Verified Model Evaluation (`docs/evaluation.json`)
| Model | Val ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority baseline | 0.500 | 0.500 | 0.845 | 0.000 | 0.000 | 0.000 | 0.1550 |
| Logistic regression (balanced) | 0.671 | 0.664 | 0.618 | 0.224 | 0.597 | 0.326 | 0.2438 |
| Logistic regression (calibrated) | 0.668 | 0.662 | 0.850 | 1.000 | 0.032 | 0.062 | 0.1284 |
| **Random forest (balanced)** *(Selected)* | **0.735** | **0.723** | **0.675** | **0.257** | **0.581** | **0.356** | **0.1835** |

*Test Confusion Matrix (Selected Model):* `TN=234, FP=104, FN=26, TP=36`.

---

## Local Setup, Training & Testing
```bash
pip install -r requirements.txt
python scripts/export_study.py
python -m compileall app.py analysisapp
python -m unittest discover -s tests -v
python launcher.py --smoke-test
```
**Environment Variables:** `FLASK_SECRET_KEY` (required in production), `MEDISLOT_DB_PATH` (optional SQLite path), `MEDISLOT_ADMIN_EMAIL` / `MEDISLOT_ADMIN_PASSWORD` (optional overrides).

---

## Live Screenshots
![MediSlot Overview](docs/screenshots/01-home.png)
![MediSlot Mobile View](docs/screenshots/02-mobile.png)

---

## Limitations
- Historical data comes from 2016 public clinics in Vitória, Brazil and lacks visit specialty, traffic, or weather context.
- Notifications are simulated in-app/DB logs unless connected to an external SMS/email gateway.
- Not clinically validated; intended for scheduling research and demonstration only.
