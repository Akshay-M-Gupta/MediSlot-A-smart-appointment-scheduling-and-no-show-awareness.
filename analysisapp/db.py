"""Relational SQLite database, transactional booking, reminders, and isolated demo sessions."""
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
from werkzeug.security import check_password_hash, generate_password_hash
from .ml import predict as ml_predict

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
DEFAULT_DB_PATH = Path(os.getenv("MEDISLOT_DB_PATH", str(ROOT / "medislot.sqlite3")))

STANDARD_SLOTS = [
    "09:00", "09:30", "10:00", "10:30", "11:00", "11:30",
    "14:00", "14:30", "15:00", "15:30", "16:00", "16:30",
]

FICTIONAL_DEPARTMENTS = [
    ("Cardiology", "Preventive cardiac consultations and ECG follow-ups."),
    ("General Medicine", "Primary care consultations, chronic care reviews, and checkups."),
    ("Pediatrics", "Child wellness visits and developmental follow-ups."),
    ("Orthopedics", "Musculoskeletal consultations and physiotherapy planning."),
    ("Dermatology", "Skin health consultations and outpatient follow-ups."),
]

FICTIONAL_DOCTORS = [
    ("dr.aarav@example.com", "Dr. Aarav Mehta", "Cardiology", "MED-DEMO-101", "Mon-Fri", 9, 17, "Preventive cardiology & chronic hypertension care."),
    ("dr.priya@example.com", "Dr. Priya Nair", "General Medicine", "MED-DEMO-102", "Mon-Sat", 9, 17, "Primary care and diabetes management."),
    ("dr.kabir@example.com", "Dr. Kabir Sharma", "Pediatrics", "MED-DEMO-103", "Mon-Fri", 9, 16, "Pediatric outpatient care and immunizations."),
    ("dr.meera@example.com", "Dr. Meera Iyer", "Orthopedics", "MED-DEMO-104", "Tue-Sat", 10, 17, "Joint mobility and rehabilitation follow-ups."),
    ("dr.rohan@example.com", "Dr. Rohan Kulkarni", "Dermatology", "MED-DEMO-105", "Mon-Fri", 10, 17, "Outpatient dermatology consultations."),
]

DEMO_PATIENT_SPECS = [
    ("riya.verma@example.com", "Riya Verma", "+91-0000-100201", "14 Demo Residency Road, Example City", "PAT-DEMO-201", 29, "F", 0, 0, 0, 0, 0),
    ("arjun.patel@example.com", "Arjun Patel", "+91-0000-100202", "28 Sample Park Avenue, Example City", "PAT-DEMO-202", 54, "M", 0, 1, 1, 0, 0),
    ("neha.kapoor@example.com", "Neha Kapoor", "+91-0000-100203", "7 Placeholder Lane, Example City", "PAT-DEMO-203", 41, "F", 1, 1, 0, 0, 0),
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def get_db_path() -> Path:
    return Path(os.getenv("MEDISLOT_DB_PATH", str(DEFAULT_DB_PATH)))


@contextmanager
def get_conn(db_path: Path | None = None):
    path = db_path or get_db_path()
    conn = sqlite3.connect(str(path), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('patient', 'doctor', 'admin')),
                full_name TEXT NOT NULL,
                phone TEXT NOT NULL DEFAULT '',
                address TEXT NOT NULL DEFAULT '',
                medical_id TEXT NOT NULL DEFAULT '',
                age INTEGER NOT NULL DEFAULT 30 CHECK (age BETWEEN 0 AND 115),
                gender TEXT NOT NULL DEFAULT 'F' CHECK (gender IN ('F', 'M')),
                scholarship INTEGER NOT NULL DEFAULT 0 CHECK (scholarship IN (0, 1)),
                hypertension INTEGER NOT NULL DEFAULT 0 CHECK (hypertension IN (0, 1)),
                diabetes INTEGER NOT NULL DEFAULT 0 CHECK (diabetes IN (0, 1)),
                alcoholism INTEGER NOT NULL DEFAULT 0 CHECK (alcoholism IN (0, 1)),
                handicap INTEGER NOT NULL DEFAULT 0 CHECK (handicap IN (0, 1)),
                is_demo INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0, 1)),
                demo_session_id TEXT DEFAULT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS departments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
                department_id INTEGER NOT NULL REFERENCES departments(id) ON DELETE RESTRICT,
                full_name TEXT NOT NULL,
                specialization TEXT NOT NULL,
                license_code TEXT NOT NULL UNIQUE,
                work_days TEXT NOT NULL DEFAULT 'Mon-Fri',
                start_hour INTEGER NOT NULL DEFAULT 9,
                end_hour INTEGER NOT NULL DEFAULT 17,
                is_available INTEGER NOT NULL DEFAULT 1 CHECK (is_available IN (0, 1)),
                bio TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                confirmation_code TEXT NOT NULL UNIQUE,
                patient_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                doctor_id INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
                department_id INTEGER NOT NULL REFERENCES departments(id) ON DELETE RESTRICT,
                appointment_date TEXT NOT NULL,
                slot_time TEXT NOT NULL,
                booked_at TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('booked', 'confirmed', 'rescheduled', 'completed', 'cancelled', 'no_show')),
                reason TEXT NOT NULL DEFAULT 'General consultation',
                sms_opt_in INTEGER NOT NULL DEFAULT 1 CHECK (sms_opt_in IN (0, 1)),
                risk_score INTEGER NOT NULL DEFAULT 0,
                risk_level TEXT NOT NULL DEFAULT 'Low',
                risk_factors_json TEXT NOT NULL DEFAULT '[]',
                notes TEXT NOT NULL DEFAULT '',
                demo_session_id TEXT DEFAULT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS uq_active_slot
                ON appointments(doctor_id, appointment_date, slot_time)
                WHERE status IN ('booked', 'confirmed', 'rescheduled');

            CREATE INDEX IF NOT EXISTS idx_appt_patient ON appointments(patient_id, appointment_date);
            CREATE INDEX IF NOT EXISTS idx_appt_doctor ON appointments(doctor_id, appointment_date);
            CREATE INDEX IF NOT EXISTS idx_appt_demo ON appointments(demo_session_id);

            CREATE TABLE IF NOT EXISTS waitlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                doctor_id INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
                preferred_date TEXT NOT NULL,
                slot_time TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('waiting', 'notified', 'fulfilled', 'cancelled')),
                demo_session_id TEXT DEFAULT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                appointment_id INTEGER NOT NULL REFERENCES appointments(id) ON DELETE CASCADE,
                channel TEXT NOT NULL DEFAULT 'Simulated SMS & In-App',
                scheduled_for TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('scheduled', 'simulated_sent', 'cancelled')),
                message TEXT NOT NULL,
                sent_at TEXT DEFAULT NULL,
                demo_session_id TEXT DEFAULT NULL
            );

            CREATE TABLE IF NOT EXISTS demo_sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                last_active_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            """
        )

        # Seed reference departments, doctors, and default admin if missing
        now = _iso_now()
        for name, desc in FICTIONAL_DEPARTMENTS:
            conn.execute(
                "INSERT OR IGNORE INTO departments (name, description, created_at) VALUES (?, ?, ?)",
                (name, desc, now),
            )

        admin_email = os.getenv("MEDISLOT_ADMIN_EMAIL", "admin.demo@example.com")
        admin_pw = os.getenv("MEDISLOT_ADMIN_PASSWORD", "DemoAdmin#2026")
        if not conn.execute("SELECT 1 FROM users WHERE email = ?", (admin_email,)).fetchone():
            conn.execute(
                """
                INSERT INTO users (email, password_hash, role, full_name, phone, address, medical_id, age, gender, is_demo, created_at)
                VALUES (?, ?, 'admin', 'Clinic Operations Admin', '+91-0000-100001', 'Clinic Administration Desk, Example City', 'ADM-DEMO-001', 35, 'F', 1, ?)
                """,
                (admin_email, generate_password_hash(admin_pw), now),
            )

        doc_pw = os.getenv("MEDISLOT_DOCTOR_PASSWORD", "DemoDoctor#2026")
        for email, full_name, dept_name, lic, days, start_h, end_h, bio in FICTIONAL_DOCTORS:
            dept = conn.execute("SELECT id FROM departments WHERE name = ?", (dept_name,)).fetchone()
            if not dept:
                continue
            user = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if not user:
                cur = conn.execute(
                    """
                    INSERT INTO users (email, password_hash, role, full_name, phone, address, medical_id, age, gender, is_demo, created_at)
                    VALUES (?, ?, 'doctor', ?, '+91-0000-100100', 'Medical Wing, Example City', ?, 38, 'M', 1, ?)
                    """,
                    (email, generate_password_hash(doc_pw), full_name, lic, now),
                )
                uid = cur.lastrowid
            else:
                uid = user["id"]
            if not conn.execute("SELECT 1 FROM doctors WHERE user_id = ?", (uid,)).fetchone():
                conn.execute(
                    """
                    INSERT INTO doctors (user_id, department_id, full_name, specialization, license_code, work_days, start_hour, end_hour, is_available, bio)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (uid, dept["id"], full_name, dept_name, lic, days, start_h, end_h, bio),
                )


def cleanup_expired_demo_sessions(conn: sqlite3.Connection) -> int:
    now_iso = _iso_now()
    expired = [
        r["session_id"]
        for r in conn.execute("SELECT session_id FROM demo_sessions WHERE expires_at < ?", (now_iso,)).fetchall()
    ]
    if not expired:
        return 0
    placeholders = ",".join("?" for _ in expired)
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(f"DELETE FROM reminders WHERE demo_session_id IN ({placeholders})", expired)
        conn.execute(f"DELETE FROM waitlist WHERE demo_session_id IN ({placeholders})", expired)
        conn.execute(f"DELETE FROM appointments WHERE demo_session_id IN ({placeholders})", expired)
        conn.execute(f"DELETE FROM users WHERE demo_session_id IN ({placeholders})", expired)
        conn.execute(f"DELETE FROM demo_sessions WHERE session_id IN ({placeholders})", expired)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return len(expired)


def _compute_risk_for_booking(patient_row: sqlite3.Row, appt_date: str, slot_time: str, sms_opt_in: int) -> dict:
    target = date.fromisoformat(appt_date)
    today = date.today()
    lead_days = max(0, (target - today).days)
    hour = int(slot_time.split(":")[0])
    payload = {
        "lead_days": min(lead_days, 365),
        "age": int(patient_row["age"]),
        "gender": patient_row["gender"],
        "scholarship": int(patient_row["scholarship"]),
        "hypertension": int(patient_row["hypertension"]),
        "diabetes": int(patient_row["diabetes"]),
        "alcoholism": int(patient_row["alcoholism"]),
        "handicap": int(patient_row["handicap"]),
        "sms_received": int(sms_opt_in),
        "appointment_weekday": target.weekday(),
        "scheduled_hour": hour,
    }
    return ml_predict(payload)


def _schedule_reminders(conn: sqlite3.Connection, appointment_id: int, appt_date: str, slot_time: str, patient_name: str, doctor_name: str, sms_opt_in: int, demo_session_id: str | None) -> None:
    if not sms_opt_in:
        return
    appt_dt = datetime.fromisoformat(f"{appt_date}T{slot_time}:00+00:00")
    now = _utc_now()
    for hours_before, label in ((24, "24-hour"), (2, "2-hour")):
        sched_dt = appt_dt - timedelta(hours=hours_before)
        status = "simulated_sent" if sched_dt <= now else "scheduled"
        sent_at = _iso_now() if status == "simulated_sent" else None
        msg = f"[Simulated Reminder] Hi {patient_name}, {label} reminder for your visit with {doctor_name} on {appt_date} at {slot_time}."
        conn.execute(
            """
            INSERT INTO reminders (appointment_id, channel, scheduled_for, status, message, sent_at, demo_session_id)
            VALUES (?, 'Simulated SMS & In-App', ?, ?, ?, ?, ?)
            """,
            (appointment_id, sched_dt.strftime("%Y-%m-%dT%H:%M:%SZ"), status, msg, sent_at, demo_session_id),
        )


def book_appointment(
    *,
    patient_id: int,
    doctor_id: int,
    appointment_date: str,
    slot_time: str,
    reason: str = "Consultation",
    sms_opt_in: int = 1,
    demo_session_id: str | None = None,
    db_path: Path | None = None,
) -> dict:
    if slot_time not in STANDARD_SLOTS:
        raise ValueError("Selected time slot is outside clinic hours.")
    target_day = date.fromisoformat(appointment_date)
    if target_day < date.today() - timedelta(days=365):
        raise ValueError("Invalid appointment date.")

    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            patient = conn.execute("SELECT * FROM users WHERE id = ?", (patient_id,)).fetchone()
            doctor = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
            if not patient or not doctor:
                raise ValueError("Patient or doctor record not found.")
            if not doctor["is_available"]:
                raise ValueError(f"{doctor['full_name']} is currently marked unavailable.")

            existing = conn.execute(
                """
                SELECT id FROM appointments
                WHERE doctor_id = ? AND appointment_date = ? AND slot_time = ?
                  AND status IN ('booked', 'confirmed', 'rescheduled')
                """,
                (doctor_id, appointment_date, slot_time),
            ).fetchone()
            if existing:
                raise ValueError("That slot was just booked. Please select another slot or join the waiting list.")

            risk = _compute_risk_for_booking(patient, appointment_date, slot_time, sms_opt_in)
            code = f"MS-{secrets.token_hex(3).upper()}"
            now = _iso_now()
            cur = conn.execute(
                """
                INSERT INTO appointments (
                    confirmation_code, patient_id, doctor_id, department_id,
                    appointment_date, slot_time, booked_at, status, reason,
                    sms_opt_in, risk_score, risk_level, risk_factors_json,
                    demo_session_id, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    code,
                    patient_id,
                    doctor_id,
                    doctor["department_id"],
                    appointment_date,
                    slot_time,
                    now,
                    (reason or "General consultation").strip()[:160],
                    int(bool(sms_opt_in)),
                    risk["score"],
                    risk["risk_level"],
                    json.dumps(risk["top_factors"]),
                    demo_session_id,
                    now,
                ),
            )
            appt_id = cur.lastrowid
            _schedule_reminders(
                conn, appt_id, appointment_date, slot_time,
                patient["full_name"], doctor["full_name"], int(bool(sms_opt_in)), demo_session_id,
            )
            conn.execute("COMMIT")
            return {"id": appt_id, "confirmation_code": code, "risk": risk}
        except sqlite3.IntegrityError:
            conn.execute("ROLLBACK")
            raise ValueError("Slot already reserved (double-booking prevented by database constraint).") from None
        except Exception:
            conn.execute("ROLLBACK")
            raise


def reschedule_appointment(
    *,
    appointment_id: int,
    new_date: str,
    new_slot: str,
    actor_user_id: int,
    actor_role: str,
    demo_session_id: str | None = None,
    db_path: Path | None = None,
) -> dict:
    if new_slot not in STANDARD_SLOTS:
        raise ValueError("Invalid time slot.")
    date.fromisoformat(new_date)

    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            appt = conn.execute("SELECT * FROM appointments WHERE id = ?", (appointment_id,)).fetchone()
            if not appt:
                raise ValueError("Appointment not found.")
            if actor_role == "patient" and appt["patient_id"] != actor_user_id:
                raise PermissionError("Unauthorized access to appointment.")
            if appt["demo_session_id"] != demo_session_id and actor_role != "admin":
                raise PermissionError("Cross-session access denied.")
            if appt["status"] in ("cancelled", "completed"):
                raise ValueError("Completed or cancelled appointments cannot be rescheduled.")

            conflict = conn.execute(
                """
                SELECT id FROM appointments
                WHERE doctor_id = ? AND appointment_date = ? AND slot_time = ?
                  AND id != ? AND status IN ('booked', 'confirmed', 'rescheduled')
                """,
                (appt["doctor_id"], new_date, new_slot, appointment_id),
            ).fetchone()
            if conflict:
                raise ValueError("The requested new slot is already taken.")

            old_doc_id, old_date, old_slot = appt["doctor_id"], appt["appointment_date"], appt["slot_time"]
            patient = conn.execute("SELECT * FROM users WHERE id = ?", (appt["patient_id"],)).fetchone()
            doctor = conn.execute("SELECT * FROM doctors WHERE id = ?", (appt["doctor_id"],)).fetchone()
            risk = _compute_risk_for_booking(patient, new_date, new_slot, appt["sms_opt_in"])
            now = _iso_now()

            conn.execute(
                """
                UPDATE appointments
                SET appointment_date = ?, slot_time = ?, status = 'rescheduled',
                    risk_score = ?, risk_level = ?, risk_factors_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_date, new_slot, risk["score"], risk["risk_level"], json.dumps(risk["top_factors"]), now, appointment_id),
            )
            conn.execute(
                "UPDATE reminders SET status = 'cancelled' WHERE appointment_id = ? AND status = 'scheduled'",
                (appointment_id,),
            )
            _schedule_reminders(
                conn, appointment_id, new_date, new_slot,
                patient["full_name"], doctor["full_name"], appt["sms_opt_in"], appt["demo_session_id"],
            )
            # Notify first waiting-list patient for the freed slot
            conn.execute(
                """
                UPDATE waitlist SET status = 'notified'
                WHERE id = (
                    SELECT id FROM waitlist
                    WHERE doctor_id = ? AND preferred_date = ? AND slot_time = ? AND status = 'waiting'
                    ORDER BY created_at ASC LIMIT 1
                )
                """,
                (old_doc_id, old_date, old_slot),
            )
            conn.execute("COMMIT")
            return {"id": appointment_id, "risk": risk}
        except sqlite3.IntegrityError:
            conn.execute("ROLLBACK")
            raise ValueError("The requested new slot is already taken.") from None
        except Exception:
            conn.execute("ROLLBACK")
            raise


def cancel_appointment(
    *,
    appointment_id: int,
    actor_user_id: int,
    actor_role: str,
    demo_session_id: str | None = None,
    db_path: Path | None = None,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            appt = conn.execute("SELECT * FROM appointments WHERE id = ?", (appointment_id,)).fetchone()
            if not appt:
                raise ValueError("Appointment not found.")
            if actor_role == "patient" and appt["patient_id"] != actor_user_id:
                raise PermissionError("Unauthorized access to appointment.")
            if appt["demo_session_id"] != demo_session_id and actor_role != "admin":
                raise PermissionError("Cross-session access denied.")
            if appt["status"] == "cancelled":
                conn.execute("COMMIT")
                return

            now = _iso_now()
            conn.execute("UPDATE appointments SET status = 'cancelled', updated_at = ? WHERE id = ?", (now, appointment_id))
            conn.execute("UPDATE reminders SET status = 'cancelled' WHERE appointment_id = ? AND status = 'scheduled'", (appointment_id,))
            conn.execute(
                """
                UPDATE waitlist SET status = 'notified'
                WHERE id = (
                    SELECT id FROM waitlist
                    WHERE doctor_id = ? AND preferred_date = ? AND slot_time = ? AND status = 'waiting'
                    ORDER BY created_at ASC LIMIT 1
                )
                """,
                (appt["doctor_id"], appt["appointment_date"], appt["slot_time"]),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise


def ensure_demo_session(session_id: str | None = None, reset: bool = False, db_path: Path | None = None) -> tuple[str, int]:
    """Create, refresh, or reset an isolated visitor demonstration session."""
    sid = session_id or f"demo-{secrets.token_hex(8)}"
    now = _utc_now()
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    exp_iso = (now + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    with get_conn(db_path) as conn:
        cleanup_expired_demo_sessions(conn)
        existing = conn.execute("SELECT session_id FROM demo_sessions WHERE session_id = ?", (sid,)).fetchone()
        if existing and not reset:
            conn.execute("UPDATE demo_sessions SET last_active_at = ?, expires_at = ? WHERE session_id = ?", (now_iso, exp_iso, sid))
            primary = conn.execute(
                "SELECT id FROM users WHERE demo_session_id = ? AND role = 'patient' ORDER BY id ASC LIMIT 1",
                (sid,),
            ).fetchone()
            if primary:
                return sid, primary["id"]

        # Delete old data for this demo session only if resetting
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM reminders WHERE demo_session_id = ?", (sid,))
            conn.execute("DELETE FROM waitlist WHERE demo_session_id = ?", (sid,))
            conn.execute("DELETE FROM appointments WHERE demo_session_id = ?", (sid,))
            conn.execute("DELETE FROM users WHERE demo_session_id = ?", (sid,))
            conn.execute(
                """
                INSERT INTO demo_sessions (session_id, created_at, last_active_at, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET last_active_at = excluded.last_active_at, expires_at = excluded.expires_at
                """,
                (sid, now_iso, now_iso, exp_iso),
            )
            patient_ids = []
            pw_hash = generate_password_hash("DemoPatient#2026")
            for idx, (base_email, name, phone, addr, med_id, age, gender, schol, hyp, diab, alc, hand) in enumerate(DEMO_PATIENT_SPECS):
                local, domain = base_email.split("@")
                scoped_email = f"{local}+{sid[-6:]}@{domain}"
                cur = conn.execute(
                    """
                    INSERT INTO users (
                        email, password_hash, role, full_name, phone, address, medical_id,
                        age, gender, scholarship, hypertension, diabetes, alcoholism, handicap,
                        is_demo, demo_session_id, created_at
                    )
                    VALUES (?, ?, 'patient', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (scoped_email, pw_hash, name, phone, addr, f"{med_id}-{sid[-4:].upper()}", age, gender, schol, hyp, diab, alc, hand, sid, now_iso),
                )
                patient_ids.append(cur.lastrowid)

            doctors = conn.execute("SELECT id, full_name, department_id FROM doctors ORDER BY id ASC").fetchall()
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        # Seed isolated demo appointments spanning past & upcoming dates
        today = date.today()
        seeds = [
            (patient_ids[0], doctors[0]["id"], (today + timedelta(days=3)).isoformat(), "10:00", "Follow-up cardiac consultation", 1, "confirmed"),
            (patient_ids[0], doctors[1]["id"], (today + timedelta(days=15)).isoformat(), "14:30", "Routine annual checkup", 0, "booked"),
            (patient_ids[0], doctors[2]["id"], (today - timedelta(days=5)).isoformat(), "09:30", "General wellness review", 1, "completed"),
            (patient_ids[1], doctors[0]["id"], (today + timedelta(days=1)).isoformat(), "11:00", "Blood pressure review", 1, "confirmed"),
            (patient_ids[2], doctors[3 % len(doctors)]["id"], (today - timedelta(days=2)).isoformat(), "15:00", "Orthopedic consultation", 0, "no_show"),
        ]
        for pid, did, d_str, s_str, reason, sms_opt, final_status in seeds:
            try:
                created = book_appointment(
                    patient_id=pid, doctor_id=did, appointment_date=d_str, slot_time=s_str,
                    reason=reason, sms_opt_in=sms_opt, demo_session_id=sid, db_path=db_path,
                )
                if final_status != "confirmed":
                    with get_conn(db_path) as c2:
                        c2.execute("UPDATE appointments SET status = ? WHERE id = ?", (final_status, created["id"]))
            except ValueError:
                pass

        # Seed one waiting list item for Demo Patient 1
        with get_conn(db_path) as c3:
            c3.execute(
                """
                INSERT INTO waitlist (patient_id, doctor_id, preferred_date, slot_time, status, demo_session_id, created_at)
                VALUES (?, ?, ?, '11:00', 'waiting', ?, ?)
                """,
                (patient_ids[0], doctors[0]["id"], (today + timedelta(days=1)).isoformat(), sid, now_iso),
            )

        return sid, patient_ids[0]


def get_available_slots(doctor_id: int, appt_date: str, db_path: Path | None = None) -> list[dict]:
    with get_conn(db_path) as conn:
        taken = {
            r["slot_time"]
            for r in conn.execute(
                """
                SELECT slot_time FROM appointments
                WHERE doctor_id = ? AND appointment_date = ?
                  AND status IN ('booked', 'confirmed', 'rescheduled')
                """,
                (doctor_id, appt_date),
            ).fetchall()
        }
    return [{"slot": s, "available": s not in taken} for s in STANDARD_SLOTS]
