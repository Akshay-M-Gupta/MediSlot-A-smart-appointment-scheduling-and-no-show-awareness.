"""Real-world Medical Appointment No-Shows dataset loader and explorer."""
import csv
import json
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
DATA_PATH = ROOT / "data" / "noshow_real.csv"
META_PATH = ROOT / "data" / "dataset_meta.json"

FEATURE_NAMES = [
    "lead_days",
    "age",
    "gender_f",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "sms_received",
    "appointment_weekday",
    "scheduled_hour",
]

FEATURE_LABELS = {
    "lead_days": "Days between booking and visit",
    "age": "Patient age (years)",
    "gender_f": "Female patient indicator",
    "scholarship": "Social assistance enrollment",
    "hypertension": "Hypertension indicator",
    "diabetes": "Diabetes indicator",
    "alcoholism": "Alcoholism indicator",
    "handicap": "Disability indicator",
    "sms_received": "SMS reminder scheduled/sent",
    "appointment_weekday": "Appointment weekday (0=Mon..5=Sat)",
    "scheduled_hour": "Booking hour of day (UTC)",
}

COLUMN_DESCRIPTIONS = [
    ("appointment_id", "Unique anonymized appointment identifier from the Vitoria public clinic dataset."),
    ("patient_hash", "Sequential unique patient index (deduplicated to 1 record per patient to prevent leakage)."),
    ("gender", "Patient gender recorded at scheduling (F / M)."),
    ("age", "Patient age in years (validated 0 to 105)."),
    ("neighbourhood", "Clinic neighborhood in Vitoria, Brazil."),
    ("scheduled_day", "UTC timestamp when the appointment was booked."),
    ("appointment_day", "Scheduled appointment calendar date."),
    ("lead_days", "Calendar days between scheduled_day and appointment_day (>= 0)."),
    ("scheduled_hour", "Hour of day (0–23) when the booking was created."),
    ("appointment_weekday", "Day of week of appointment_day (0=Mon .. 5=Sat)."),
    ("scholarship", "1 if enrolled in Brasil Bolsa Familia social welfare program, else 0."),
    ("hypertension", "1 if hypertension recorded on patient file, else 0."),
    ("diabetes", "1 if diabetes recorded on patient file, else 0."),
    ("alcoholism", "1 if alcoholism recorded on patient file, else 0."),
    ("handicap", "1 if disability recorded (>0), else 0."),
    ("sms_received", "1 if an SMS reminder was sent before the visit, else 0."),
    ("no_show", "Target label: 1 = patient missed appointment (No-show), 0 = attended."),
]


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_records() -> tuple[dict, ...]:
    records = []
    with DATA_PATH.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            records.append(
                {
                    "appointment_id": int(row["appointment_id"]),
                    "patient_hash": int(row["patient_hash"]),
                    "gender": row["gender"],
                    "age": int(row["age"]),
                    "neighbourhood": row["neighbourhood"],
                    "scheduled_day": row["scheduled_day"],
                    "appointment_day": row["appointment_day"],
                    "lead_days": int(row["lead_days"]),
                    "scheduled_hour": int(row["scheduled_hour"]),
                    "appointment_weekday": int(row["appointment_weekday"]),
                    "scholarship": int(row["scholarship"]),
                    "hypertension": int(row["hypertension"]),
                    "diabetes": int(row["diabetes"]),
                    "alcoholism": int(row["alcoholism"]),
                    "handicap": int(row["handicap"]),
                    "sms_received": int(row["sms_received"]),
                    "no_show": int(row["no_show"]),
                }
            )
    return tuple(records)


def row_to_features(row: dict) -> list[int]:
    return [
        int(row["lead_days"]),
        int(row["age"]),
        1 if str(row.get("gender", "F")).upper() == "F" else int(row.get("gender_f", 0)),
        int(row["scholarship"]),
        int(row["hypertension"]),
        int(row["diabetes"]),
        int(row["alcoholism"]),
        int(row["handicap"]),
        int(row["sms_received"]),
        int(row["appointment_weekday"]),
        int(row["scheduled_hour"]),
    ]


def build_training_matrix() -> tuple[list[list[int]], list[int]]:
    records = load_records()
    rows = [row_to_features(r) for r in records]
    labels = [r["no_show"] for r in records]
    return rows, labels


def query_records(search: str = "", outcome: str = "all", page: int = 1, per_page: int = 20) -> dict:
    records = load_records()
    q = search.strip().lower()
    filtered = []
    for r in records:
        if outcome == "noshow" and r["no_show"] != 1:
            continue
        if outcome == "attended" and r["no_show"] != 0:
            continue
        if q:
            haystack = f"{r['appointment_id']} {r['neighbourhood']} {r['appointment_day']} {r['gender']} {r['age']}".lower()
            if q not in haystack:
                continue
        filtered.append(r)

    total = len(filtered)
    pages = max(1, (total + per_page - 1) // per_page)
    page = max(1, min(page, pages))
    start = (page - 1) * per_page
    return {
        "items": filtered[start : start + per_page],
        "total": total,
        "page": page,
        "per_page": per_page,
        "pages": pages,
    }
