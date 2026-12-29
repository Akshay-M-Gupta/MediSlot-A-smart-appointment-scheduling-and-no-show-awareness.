"""MediSlot — Smart Appointment Scheduling & No-Show Risk (Research-Based Functional MVP)."""
from datetime import date, datetime, timedelta, timezone
from functools import wraps
import json
import os
from pathlib import Path
import secrets
import sys
import time
from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from analysisapp.dataset import (
    COLUMN_DESCRIPTIONS,
    FEATURE_NAMES,
    load_metadata,
    query_records,
)
from analysisapp.db import (
    STANDARD_SLOTS,
    book_appointment,
    cancel_appointment,
    cleanup_expired_demo_sessions,
    ensure_demo_session,
    get_available_slots,
    get_conn,
    init_db,
    reschedule_appointment,
)
from analysisapp.ml import predict, study
from analysisapp.reports import build_admin_csv, build_admin_pdf, build_confirmation_pdf

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
app.config.update(
    MAX_CONTENT_LENGTH=65536,
    DEBUG=False,
    SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_urlsafe(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

WARNING = (
    "Research-Based Functional MVP — Not Clinically Validated. "
    "Use no-show estimates strictly to plan reminders and support patients, never to deny care."
)
LEGACY_FIELDS = {"lead_days": (0, 365), "prior_missed_demo": (0, 10), "reminder": (0, 1), "morning": (0, 1), "weekday": (0, 6)}

_RATE_BUCKETS: dict[str, list[float]] = {}


def _rate_limited(bucket_key: str, limit: int = 45, window_sec: int = 60) -> bool:
    now = time.monotonic()
    hits = [t for t in _RATE_BUCKETS.get(bucket_key, []) if now - t < window_sec]
    if len(hits) >= limit:
        _RATE_BUCKETS[bucket_key] = hits
        return True
    hits.append(now)
    _RATE_BUCKETS[bucket_key] = hits
    return False


init_db()


def _csrf_token() -> str:
    tok = session.get("_csrf_token")
    if not tok:
        tok = secrets.token_urlsafe(24)
        session["_csrf_token"] = tok
    return tok


def _verify_csrf() -> None:
    expected = session.get("_csrf_token")
    sent = request.form.get("_csrf_token", "")
    if not expected or not secrets.compare_digest(expected, sent):
        abort(403, description="Invalid or missing CSRF token.")


@app.context_processor
def inject_globals():
    return {
        "csrf_token": _csrf_token,
        "current_user": getattr(g, "user", None),
        "is_demo": bool(session.get("demo_session_id")),
        "demo_role": session.get("demo_role"),
        "warning_banner": WARNING,
        "today_iso": date.today().isoformat(),
    }


@app.before_request
def load_session_user():
    g.user = None
    uid = session.get("user_id")
    if uid:
        with get_conn() as conn:
            g.user = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
            if not g.user:
                session.clear()


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    )
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def role_required(*roles):
    def decorator(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not g.user:
                flash("Sign in or click Try Live Demo to access this portal.", "info")
                return redirect(url_for("login"))
            if g.user["role"] not in roles:
                abort(403, description="You do not have permission for this portal.")
            return fn(*args, **kwargs)
        return wrapped
    return decorator


# ----------------------------
# Public Landing & Health / API
# ----------------------------

@app.get("/")
def index():
    _, winner, scores, counts, _ = study()
    meta = load_metadata()
    with get_conn() as conn:
        doctors = conn.execute(
            """
            SELECT d.*, dep.name AS department_name
            FROM doctors d JOIN departments dep ON d.department_id = dep.id
            ORDER BY d.id ASC
            """
        ).fetchall()
    return render_template(
        "index.html",
        winner=winner,
        scores=scores,
        counts=counts,
        meta=meta,
        doctors=doctors,
        warning=WARNING,
    )


@app.get("/health/")
def health():
    return jsonify(status="ok", app="MediSlot", version="2.0.0")


@app.get("/api/v1/models")
def api_models():
    _, winner, scores, counts, _ = study()
    meta = load_metadata()
    return jsonify(
        dataset="noshow_real",
        dataset_source=meta["source_url"],
        license=meta["license"],
        selected_model=winner,
        metrics=scores,
        split=counts,
        features=FEATURE_NAMES,
        warning=WARNING,
    )


@app.post("/api/v1/predict")
def api_predict():
    if _rate_limited(f"predict:{request.remote_addr}", limit=60, window_sec=60):
        return jsonify(error="Rate limit exceeded. Try again shortly."), 429
    if not request.is_json:
        return jsonify(error="Content-Type must be application/json"), 415
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Expected a JSON object"), 400

    # Support legacy 5-field payload AND full 11-feature payload
    if set(payload) == set(LEGACY_FIELDS):
        for key, (lo, hi) in LEGACY_FIELDS.items():
            value = payload[key]
            if type(value) is not int or not lo <= value <= hi:
                return jsonify(error=f"{key} must be an integer from {lo} to {hi}"), 400
        mapped = {
            "lead_days": payload["lead_days"],
            "age": int(payload.get("age", 37)),
            "gender_f": 1,
            "scholarship": 0,
            "hypertension": 0,
            "diabetes": 0,
            "alcoholism": 0,
            "handicap": 0,
            "sms_received": payload["reminder"],
            "appointment_weekday": payload["weekday"],
            "scheduled_hour": 9 if payload["morning"] else 14,
        }
        result = predict(mapped)
    elif set(payload).issubset(set(FEATURE_NAMES) | {"gender"}) and "lead_days" in payload:
        try:
            mapped = {
                "lead_days": int(payload["lead_days"]),
                "age": int(payload.get("age", 35)),
                "gender": str(payload.get("gender", "F")),
                "gender_f": int(payload.get("gender_f", 1 if str(payload.get("gender", "F")).upper() == "F" else 0)),
                "scholarship": int(payload.get("scholarship", 0)),
                "hypertension": int(payload.get("hypertension", 0)),
                "diabetes": int(payload.get("diabetes", 0)),
                "alcoholism": int(payload.get("alcoholism", 0)),
                "handicap": int(payload.get("handicap", 0)),
                "sms_received": int(payload.get("sms_received", 1)),
                "appointment_weekday": int(payload.get("appointment_weekday", 1)),
                "scheduled_hour": int(payload.get("scheduled_hour", 10)),
            }
            if not (0 <= mapped["lead_days"] <= 365 and 0 <= mapped["age"] <= 115):
                raise ValueError("Out of range")
        except (TypeError, ValueError):
            return jsonify(error="Invalid numeric feature bounds."), 400
        result = predict(mapped)
    else:
        return jsonify(error="Provide valid prediction fields (lead_days, etc.)."), 400

    return jsonify(
        **result,
        dataset="noshow_real",
        warning=WARNING,
        interpretation=f"{result['risk_level']} no-show risk ({result['score']}%)",
    )


@app.get("/api/v1/slots")
def api_slots():
    doctor_id = request.args.get("doctor_id", type=int)
    appt_date = request.args.get("date", default=date.today().isoformat())
    if not doctor_id:
        return jsonify(error="doctor_id is required"), 400
    try:
        date.fromisoformat(appt_date)
    except ValueError:
        return jsonify(error="Invalid ISO date"), 400
    return jsonify(doctor_id=doctor_id, date=appt_date, slots=get_available_slots(doctor_id, appt_date))


@app.get("/api/v1/dataset")
def api_dataset():
    q = request.args.get("q", "")
    outcome = request.args.get("outcome", "all")
    page = request.args.get("page", 1, type=int)
    return jsonify(**query_records(search=q, outcome=outcome, page=page, per_page=15))


# ----------------------------
# Isolated Try Live Demo (No Registration)
# ----------------------------

@app.post("/demo/start")
def demo_start():
    _verify_csrf()
    if _rate_limited(f"demo:{request.remote_addr}", limit=30, window_sec=60):
        flash("Too many demo requests; please wait a moment.", "error")
        return redirect(url_for("index"))
    role = request.form.get("role", "patient")
    if role not in ("patient", "doctor", "admin"):
        role = "patient"
    sid, patient_id = ensure_demo_session(session.get("demo_session_id"))
    session["demo_session_id"] = sid
    session["demo_role"] = role
    _assign_demo_user(role, patient_id)
    flash(f"Isolated demo session active as {role.title()} (expires automatically after 2h of inactivity).", "success")
    return redirect(url_for(f"{role}_dashboard"))


@app.post("/demo/switch")
def demo_switch():
    _verify_csrf()
    role = request.form.get("role", "patient")
    if role not in ("patient", "doctor", "admin"):
        role = "patient"
    sid, patient_id = ensure_demo_session(session.get("demo_session_id"))
    session["demo_session_id"] = sid
    session["demo_role"] = role
    _assign_demo_user(role, patient_id)
    flash(f"Switched live demo view to {role.title()} portal.", "info")
    return redirect(url_for(f"{role}_dashboard"))


@app.post("/demo/reset")
def demo_reset():
    _verify_csrf()
    sid, patient_id = ensure_demo_session(session.get("demo_session_id"), reset=True)
    session["demo_session_id"] = sid
    role = session.get("demo_role", "patient")
    if role not in ("patient", "doctor", "admin"):
        role = "patient"
    _assign_demo_user(role, patient_id)
    flash("Your isolated demo session has been reset to clean fictional data.", "success")
    return redirect(url_for(f"{role}_dashboard"))


@app.post("/demo/exit")
def demo_exit():
    _verify_csrf()
    session.clear()
    flash("Exited demo session.", "info")
    return redirect(url_for("index"))


def _assign_demo_user(role: str, demo_patient_id: int) -> None:
    with get_conn() as conn:
        if role == "patient":
            session["user_id"] = demo_patient_id
        elif role == "doctor":
            doc = conn.execute("SELECT user_id FROM doctors ORDER BY id ASC LIMIT 1").fetchone()
            session["user_id"] = doc["user_id"]
        else:
            adm = conn.execute("SELECT id FROM users WHERE role = 'admin' ORDER BY id ASC LIMIT 1").fetchone()
            session["user_id"] = adm["id"]


# ----------------------------
# Authentication (Patient Registration & Role Login)
# ----------------------------

@app.route("/auth/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        _verify_csrf()
        if _rate_limited(f"reg:{request.remote_addr}", limit=15, window_sec=60):
            flash("Too many registration attempts.", "error")
            return redirect(url_for("register"))
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        phone = request.form.get("phone", "").strip()
        age = request.form.get("age", type=int) or 30
        gender = request.form.get("gender", "F").upper()
        if not full_name or "@" not in email or len(password) < 8:
            flash("Provide your name, a valid email, and a password of at least 8 characters.", "error")
            return render_template("auth.html", mode="register")
        if gender not in ("F", "M"):
            gender = "F"
        age = max(0, min(115, age))
        med_id = f"PAT-{secrets.token_hex(3).upper()}"
        with get_conn() as conn:
            if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
                flash("An account with that email already exists.", "error")
                return render_template("auth.html", mode="register")
            cur = conn.execute(
                """
                INSERT INTO users (email, password_hash, role, full_name, phone, medical_id, age, gender, is_demo, created_at)
                VALUES (?, ?, 'patient', ?, ?, ?, ?, ?, 0, ?)
                """,
                (email, generate_password_hash(password), full_name[:80], phone[:30], med_id, age, gender, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
            )
            session.clear()
            session["user_id"] = cur.lastrowid
        flash("Account created. Welcome to MediSlot!", "success")
        return redirect(url_for("patient_dashboard"))
    return render_template("auth.html", mode="register")


@app.route("/auth/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        _verify_csrf()
        if _rate_limited(f"login:{request.remote_addr}", limit=20, window_sec=60):
            flash("Too many login attempts.", "error")
            return redirect(url_for("login"))
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        with get_conn() as conn:
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "error")
            return render_template("auth.html", mode="login")
        session.clear()
        session["user_id"] = user["id"]
        flash(f"Signed in as {user['full_name']}.", "success")
        return redirect(url_for(f"{user['role']}_dashboard"))
    return render_template("auth.html", mode="login")


@app.post("/auth/logout")
def logout():
    _verify_csrf()
    session.clear()
    flash("Signed out successfully.", "info")
    return redirect(url_for("index"))


# ----------------------------
# Patient Portal
# ----------------------------

@app.get("/patient")
@role_required("patient")
def patient_dashboard():
    demo_sid = session.get("demo_session_id")
    selected_doctor_id = request.args.get("doctor_id", type=int)
    selected_date = request.args.get("date") or (date.today() + timedelta(days=2)).isoformat()
    try:
        date.fromisoformat(selected_date)
    except ValueError:
        selected_date = (date.today() + timedelta(days=2)).isoformat()

    with get_conn() as conn:
        departments = conn.execute("SELECT * FROM departments ORDER BY name ASC").fetchall()
        doctors = conn.execute(
            """
            SELECT d.*, dep.name AS department_name
            FROM doctors d JOIN departments dep ON d.department_id = dep.id
            ORDER BY dep.name ASC, d.full_name ASC
            """
        ).fetchall()
        if not selected_doctor_id and doctors:
            selected_doctor_id = doctors[0]["id"]
        slots = get_available_slots(selected_doctor_id, selected_date) if selected_doctor_id else []

        appointments = conn.execute(
            """
            SELECT a.*, d.full_name AS doctor_name, dep.name AS department_name
            FROM appointments a
            JOIN doctors d ON a.doctor_id = d.id
            JOIN departments dep ON a.department_id = dep.id
            WHERE a.patient_id = ?
            ORDER BY a.appointment_date DESC, a.slot_time DESC
            """,
            (g.user["id"],),
        ).fetchall()

        waitlist_items = conn.execute(
            """
            SELECT w.*, d.full_name AS doctor_name
            FROM waitlist w JOIN doctors d ON w.doctor_id = d.id
            WHERE w.patient_id = ?
            ORDER BY w.created_at DESC
            """,
            (g.user["id"],),
        ).fetchall()

        reminders = conn.execute(
            """
            SELECT r.*, a.confirmation_code, a.appointment_date, a.slot_time
            FROM reminders r JOIN appointments a ON r.appointment_id = a.id
            WHERE a.patient_id = ?
            ORDER BY r.scheduled_for DESC LIMIT 12
            """,
            (g.user["id"],),
        ).fetchall()

    parsed_appts = []
    for a in appointments:
        d = dict(a)
        d["risk_factors"] = json.loads(d["risk_factors_json"] or "[]")
        parsed_appts.append(d)

    return render_template(
        "patient.html",
        departments=departments,
        doctors=doctors,
        selected_doctor_id=selected_doctor_id,
        selected_date=selected_date,
        slots=slots,
        appointments=parsed_appts,
        waitlist_items=waitlist_items,
        reminders=reminders,
        demo_sid=demo_sid,
    )


@app.post("/patient/profile")
@role_required("patient")
def patient_profile_update():
    _verify_csrf()
    full_name = request.form.get("full_name", "").strip()
    phone = request.form.get("phone", "").strip()
    address = request.form.get("address", "").strip()
    age = max(0, min(115, request.form.get("age", type=int) or g.user["age"]))
    gender = request.form.get("gender", g.user["gender"]).upper()
    if gender not in ("F", "M"):
        gender = "F"
    hypertension = 1 if request.form.get("hypertension") else 0
    diabetes = 1 if request.form.get("diabetes") else 0
    scholarship = 1 if request.form.get("scholarship") else 0
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE users
            SET full_name = ?, phone = ?, address = ?, age = ?, gender = ?,
                hypertension = ?, diabetes = ?, scholarship = ?
            WHERE id = ?
            """,
            (full_name or g.user["full_name"], phone[:30], address[:160], age, gender, hypertension, diabetes, scholarship, g.user["id"]),
        )
    flash("Patient profile updated.", "success")
    return redirect(url_for("patient_dashboard"))


@app.post("/patient/book")
@role_required("patient")
def patient_book():
    _verify_csrf()
    doctor_id = request.form.get("doctor_id", type=int)
    appt_date = request.form.get("appointment_date", "")
    slot_time = request.form.get("slot_time", "")
    reason = request.form.get("reason", "Consultation")
    sms_opt_in = 1 if request.form.get("sms_opt_in") else 0
    demo_sid = session.get("demo_session_id")
    try:
        res = book_appointment(
            patient_id=g.user["id"],
            doctor_id=doctor_id,
            appointment_date=appt_date,
            slot_time=slot_time,
            reason=reason,
            sms_opt_in=sms_opt_in,
            demo_session_id=demo_sid,
        )
        flash(
            f"Appointment {res['confirmation_code']} confirmed for {appt_date} at {slot_time}. "
            f"Estimated no-show risk: {res['risk']['score']}% ({res['risk']['risk_level']}).",
            "success",
        )
    except ValueError as exc:
        flash(str(exc), "error")
    return redirect(url_for("patient_dashboard", doctor_id=doctor_id, date=appt_date))


@app.post("/patient/reschedule/<int:appt_id>")
@role_required("patient")
def patient_reschedule(appt_id: int):
    _verify_csrf()
    new_date = request.form.get("new_date", "")
    new_slot = request.form.get("new_slot", "")
    try:
        res = reschedule_appointment(
            appointment_id=appt_id,
            new_date=new_date,
            new_slot=new_slot,
            actor_user_id=g.user["id"],
            actor_role="patient",
            demo_session_id=session.get("demo_session_id"),
        )
        flash(f"Rescheduled to {new_date} at {new_slot}. Updated risk: {res['risk']['score']}%.", "success")
    except (ValueError, PermissionError) as exc:
        flash(str(exc), "error")
    return redirect(url_for("patient_dashboard"))


@app.post("/patient/cancel/<int:appt_id>")
@role_required("patient")
def patient_cancel(appt_id: int):
    _verify_csrf()
    try:
        cancel_appointment(
            appointment_id=appt_id,
            actor_user_id=g.user["id"],
            actor_role="patient",
            demo_session_id=session.get("demo_session_id"),
        )
        flash("Appointment cancelled and slot reopened for waitlisted patients.", "info")
    except (ValueError, PermissionError) as exc:
        flash(str(exc), "error")
    return redirect(url_for("patient_dashboard"))


@app.post("/patient/waitlist")
@role_required("patient")
def patient_waitlist():
    _verify_csrf()
    doctor_id = request.form.get("doctor_id", type=int)
    preferred_date = request.form.get("preferred_date", "")
    slot_time = request.form.get("slot_time", "")
    if slot_time not in STANDARD_SLOTS:
        flash("Select a valid slot time to join the waiting list.", "error")
        return redirect(url_for("patient_dashboard"))
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO waitlist (patient_id, doctor_id, preferred_date, slot_time, status, demo_session_id, created_at)
            VALUES (?, ?, ?, ?, 'waiting', ?, ?)
            """,
            (g.user["id"], doctor_id, preferred_date, slot_time, session.get("demo_session_id"), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
        )
    flash(f"Added to waiting list for {preferred_date} at {slot_time}.", "success")
    return redirect(url_for("patient_dashboard"))


@app.get("/appointments/<int:appt_id>/confirmation.pdf")
@role_required("patient", "doctor", "admin")
def appointment_pdf(appt_id: int):
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT a.*, u.full_name AS patient_name, u.medical_id, d.full_name AS doctor_name, dep.name AS department_name
            FROM appointments a
            JOIN users u ON a.patient_id = u.id
            JOIN doctors d ON a.doctor_id = d.id
            JOIN departments dep ON a.department_id = dep.id
            WHERE a.id = ?
            """,
            (appt_id,),
        ).fetchone()
    if not row:
        abort(404)
    if g.user["role"] == "patient" and row["patient_id"] != g.user["id"]:
        abort(403)
    if g.user["role"] == "patient" and row["demo_session_id"] != session.get("demo_session_id"):
        abort(403)
    pdf_bytes = build_confirmation_pdf(dict(row))
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={row['confirmation_code']}.pdf"},
    )


# ----------------------------
# Doctor Portal
# ----------------------------

@app.get("/doctor")
@role_required("doctor")
def doctor_dashboard():
    demo_sid = session.get("demo_session_id")
    with get_conn() as conn:
        doctor = conn.execute(
            """
            SELECT d.*, dep.name AS department_name
            FROM doctors d JOIN departments dep ON d.department_id = dep.id
            WHERE d.user_id = ?
            """,
            (g.user["id"],),
        ).fetchone()
        if not doctor:
            abort(404)
        # In demo mode show appointments across all fictional doctors for this demo_sid OR this doctor's non-demo appointments
        if demo_sid:
            appts = conn.execute(
                """
                SELECT a.*, u.full_name AS patient_name, u.medical_id, u.age, u.gender, u.phone,
                       d.full_name AS doctor_name, dep.name AS department_name
                FROM appointments a
                JOIN users u ON a.patient_id = u.id
                JOIN doctors d ON a.doctor_id = d.id
                JOIN departments dep ON a.department_id = dep.id
                WHERE a.demo_session_id = ?
                ORDER BY a.appointment_date ASC, a.slot_time ASC
                """,
                (demo_sid,),
            ).fetchall()
        else:
            appts = conn.execute(
                """
                SELECT a.*, u.full_name AS patient_name, u.medical_id, u.age, u.gender, u.phone,
                       d.full_name AS doctor_name, dep.name AS department_name
                FROM appointments a
                JOIN users u ON a.patient_id = u.id
                JOIN doctors d ON a.doctor_id = d.id
                JOIN departments dep ON a.department_id = dep.id
                WHERE a.doctor_id = ? AND a.demo_session_id IS NULL
                ORDER BY a.appointment_date ASC, a.slot_time ASC
                """,
                (doctor["id"],),
            ).fetchall()

    today_str = date.today().isoformat()
    week_end = (date.today() + timedelta(days=7)).isoformat()
    parsed = []
    today_count = 0
    week_count = 0
    elevated_count = 0
    for a in appts:
        item = dict(a)
        item["risk_factors"] = json.loads(item["risk_factors_json"] or "[]")
        parsed.append(item)
        if item["appointment_date"] == today_str and item["status"] in ("booked", "confirmed", "rescheduled"):
            today_count += 1
        if today_str <= item["appointment_date"] <= week_end and item["status"] in ("booked", "confirmed", "rescheduled"):
            week_count += 1
        if item["risk_level"] == "Elevated" and item["status"] in ("booked", "confirmed", "rescheduled"):
            elevated_count += 1

    return render_template(
        "doctor.html",
        doctor=doctor,
        appointments=parsed,
        summary={"today": today_count, "week": week_count, "elevated": elevated_count, "total": len(parsed)},
    )


@app.post("/doctor/profile")
@role_required("doctor")
def doctor_profile_update():
    _verify_csrf()
    specialization = request.form.get("specialization", "").strip()
    work_days = request.form.get("work_days", "Mon-Fri").strip()
    is_available = 1 if request.form.get("is_available") else 0
    bio = request.form.get("bio", "").strip()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE doctors SET specialization = ?, work_days = ?, is_available = ?, bio = ?
            WHERE user_id = ?
            """,
            (specialization or "General Medicine", work_days[:40], is_available, bio[:240], g.user["id"]),
        )
    flash("Doctor profile & availability updated.", "success")
    return redirect(url_for("doctor_dashboard"))


@app.post("/doctor/appointment/<int:appt_id>/status")
@role_required("doctor", "admin")
def doctor_update_status(appt_id: int):
    _verify_csrf()
    new_status = request.form.get("status", "")
    notes = request.form.get("notes", "").strip()[:240]
    if new_status not in ("confirmed", "completed", "no_show", "cancelled"):
        flash("Invalid status value.", "error")
        return redirect(url_for("doctor_dashboard"))
    demo_sid = session.get("demo_session_id")
    with get_conn() as conn:
        appt = conn.execute("SELECT * FROM appointments WHERE id = ?", (appt_id,)).fetchone()
        if not appt:
            abort(404)
        if demo_sid and appt["demo_session_id"] != demo_sid:
            abort(403)
        conn.execute(
            "UPDATE appointments SET status = ?, notes = ?, updated_at = ? WHERE id = ?",
            (new_status, notes, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), appt_id),
        )
        if new_status == "cancelled":
            conn.execute(
                "UPDATE waitlist SET status = 'notified' WHERE doctor_id = ? AND preferred_date = ? AND slot_time = ? AND status = 'waiting'",
                (appt["doctor_id"], appt["appointment_date"], appt["slot_time"]),
            )
    flash(f"Appointment {appt['confirmation_code']} marked as {new_status.replace('_', ' ')}.", "success")
    return redirect(url_for("doctor_dashboard"))


@app.post("/doctor/reminders/dispatch")
@role_required("doctor", "admin")
def dispatch_due_reminders():
    _verify_csrf()
    demo_sid = session.get("demo_session_id")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with get_conn() as conn:
        if demo_sid:
            cur = conn.execute(
                "UPDATE reminders SET status = 'simulated_sent', sent_at = ? WHERE status = 'scheduled' AND demo_session_id = ?",
                (now_iso, demo_sid),
            )
        else:
            cur = conn.execute(
                "UPDATE reminders SET status = 'simulated_sent', sent_at = ? WHERE status = 'scheduled' AND demo_session_id IS NULL",
                (now_iso,),
            )
    flash(f"Dispatched {cur.rowcount} simulated appointment reminder(s) (in-app/log only).", "success")
    return redirect(url_for("doctor_dashboard" if g.user["role"] == "doctor" else "admin_dashboard"))


# ----------------------------
# Admin Portal
# ----------------------------

def _query_admin_data(demo_sid: str | None, search: str, status_filter: str, page: int, per_page: int = 12):
    with get_conn() as conn:
        where = ["1=1"]
        params = []
        if demo_sid:
            where.append("a.demo_session_id = ?")
            params.append(demo_sid)
        if status_filter and status_filter != "all":
            where.append("a.status = ?")
            params.append(status_filter)
        if search:
            where.append("(a.confirmation_code LIKE ? OR u.full_name LIKE ? OR d.full_name LIKE ? OR dep.name LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like, like])

        where_sql = " AND ".join(where)
        all_rows = conn.execute(
            f"""
            SELECT a.*, u.full_name AS patient_name, u.medical_id, d.full_name AS doctor_name, dep.name AS department_name
            FROM appointments a
            JOIN users u ON a.patient_id = u.id
            JOIN doctors d ON a.doctor_id = d.id
            JOIN departments dep ON a.department_id = dep.id
            WHERE {where_sql}
            ORDER BY a.appointment_date DESC, a.slot_time DESC
            """,
            params,
        ).fetchall()

        doctors = conn.execute(
            "SELECT d.*, dep.name AS department_name FROM doctors d JOIN departments dep ON d.department_id = dep.id ORDER BY d.id ASC"
        ).fetchall()
        departments = conn.execute("SELECT * FROM departments ORDER BY name ASC").fetchall()
        if demo_sid:
            patients = conn.execute("SELECT * FROM users WHERE role = 'patient' AND demo_session_id = ? ORDER BY id ASC", (demo_sid,)).fetchall()
        else:
            patients = conn.execute("SELECT * FROM users WHERE role = 'patient' ORDER BY id DESC LIMIT 50").fetchall()

    items = [dict(r) for r in all_rows]
    total = len(items)
    completed = sum(1 for r in items if r["status"] == "completed")
    no_show = sum(1 for r in items if r["status"] == "no_show")
    cancelled = sum(1 for r in items if r["status"] == "cancelled")
    active = sum(1 for r in items if r["status"] in ("booked", "confirmed", "rescheduled"))
    denom = completed + no_show
    summary = {
        "total": total,
        "active": active,
        "completed": completed,
        "no_show": no_show,
        "cancelled": cancelled,
        "no_show_rate": round(100.0 * no_show / denom, 1) if denom else 0.0,
        "avg_risk": round(sum(r["risk_score"] for r in items) / total, 1) if total else 0.0,
    }
    pages = max(1, (total + per_page - 1) // per_page)
    page = max(1, min(page, pages))
    paged = items[(page - 1) * per_page : page * per_page]
    return paged, items, summary, doctors, departments, patients, page, pages


@app.get("/admin")
@role_required("admin")
def admin_dashboard():
    demo_sid = session.get("demo_session_id")
    q = request.args.get("q", "").strip()
    status_filter = request.args.get("status", "all")
    page = request.args.get("page", 1, type=int)
    paged, _, summary, doctors, departments, patients, page, pages = _query_admin_data(demo_sid, q, status_filter, page)
    return render_template(
        "admin.html",
        appointments=paged,
        summary=summary,
        doctors=doctors,
        departments=departments,
        patients=patients,
        q=q,
        status_filter=status_filter,
        page=page,
        pages=pages,
    )


@app.post("/admin/departments")
@role_required("admin")
def admin_add_department():
    _verify_csrf()
    name = request.form.get("name", "").strip()
    desc = request.form.get("description", "").strip()
    if name:
        with get_conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO departments (name, description, created_at) VALUES (?, ?, ?)",
                (name[:60], desc[:180], datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
            )
        flash(f"Department '{name}' saved.", "success")
    return redirect(url_for("admin_dashboard"))


@app.post("/admin/doctors/<int:doctor_id>/toggle")
@role_required("admin")
def admin_toggle_doctor(doctor_id: int):
    _verify_csrf()
    with get_conn() as conn:
        conn.execute("UPDATE doctors SET is_available = 1 - is_available WHERE id = ?", (doctor_id,))
    flash("Doctor availability updated.", "success")
    return redirect(url_for("admin_dashboard"))


@app.get("/admin/export.csv")
@role_required("admin")
def admin_export_csv():
    _, items, *_ = _query_admin_data(session.get("demo_session_id"), "", "all", 1)
    return Response(
        build_admin_csv(items),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=medislot_appointments.csv"},
    )


@app.get("/admin/report.pdf")
@role_required("admin")
def admin_export_pdf():
    _, items, summary, *_ = _query_admin_data(session.get("demo_session_id"), "", "all", 1)
    return Response(
        build_admin_pdf(summary, items),
        mimetype="application/pdf",
        headers={"Content-Disposition": "attachment; filename=medislot_analytics_report.pdf"},
    )


# ----------------------------
# Dataset Explorer & Technical / Methodology / API Docs
# ----------------------------

@app.get("/dataset")
def dataset_explorer():
    meta = load_metadata()
    q = request.args.get("q", "").strip()
    outcome = request.args.get("outcome", "all")
    page = request.args.get("page", 1, type=int)
    result = query_records(search=q, outcome=outcome, page=page, per_page=20)
    return render_template(
        "dataset.html",
        meta=meta,
        columns=COLUMN_DESCRIPTIONS,
        result=result,
        q=q,
        outcome=outcome,
    )


@app.get("/methodology")
def methodology():
    _, winner, scores, counts, _ = study()
    meta = load_metadata()
    return render_template("methodology.html", winner=winner, scores=scores, counts=counts, meta=meta)


@app.errorhandler(403)
def forbidden(err):
    return render_template("error.html", code=403, title="Access Denied", message=str(err.description)), 403


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Request exceeds size limit"), 413


if __name__ == "__main__":
    from waitress import serve
    serve(app, host="127.0.0.1", port=8000, threads=2)
