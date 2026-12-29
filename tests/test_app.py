from datetime import date, timedelta
import os
import re
import tempfile
import unittest

# Isolate test database in a temporary file before importing app
_TMP_DB = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
_TMP_DB.close()
os.environ["MEDISLOT_DB_PATH"] = _TMP_DB.name

from app import app  # noqa: E402
from analysisapp.dataset import load_metadata, load_records, query_records  # noqa: E402
from analysisapp.db import book_appointment, cancel_appointment, get_conn, init_db, reschedule_appointment  # noqa: E402
from analysisapp.ml import predict, study  # noqa: E402


def _extract_csrf(html_bytes: bytes) -> str:
    match = re.search(rb'name="_csrf_token"\s+value="([^"]+)"', html_bytes)
    assert match, "CSRF token not found in HTML response"
    return match.group(1).decode("utf-8")


class MediSlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        self.client = app.test_client()
        self.legacy_payload = dict(lead_days=14, prior_missed_demo=0, reminder=1, morning=1, weekday=0)

    def test_public_pages_and_headers(self):
        for path in ["/", "/dataset", "/methodology", "/auth/login", "/auth/register"]:
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            self.assertEqual(r.headers["X-Frame-Options"], "DENY")
            self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/static/app.css").status_code, 200)
        self.assertEqual(self.client.get("/health/").json["status"], "ok")

    def test_real_dataset_and_ml_evaluation(self):
        records = load_records()
        meta = load_metadata()
        self.assertEqual(len(records), 2000)
        self.assertEqual(meta["selected_records"], 2000)
        self.assertEqual(len({r["appointment_id"] for r in records}), 2000)
        _, winner, scores, counts, _ = study()
        self.assertEqual(counts["total"], 2000)
        self.assertEqual(len(scores), 4)
        for s in scores:
            self.assertIn("roc_auc", s)
            self.assertIn("confusion", s)
        ex = query_records(search="", outcome="noshow", page=1, per_page=10)
        self.assertTrue(all(r["no_show"] == 1 for r in ex["items"]))

    def test_predict_api_legacy_and_full_and_validation(self):
        r = self.client.post("/api/v1/predict", json=self.legacy_payload)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["dataset"], "noshow_real")
        self.assertTrue(0 <= r.json["score"] <= 100)
        self.assertTrue(len(r.json["top_factors"]) > 0)

        r2 = self.client.post(
            "/api/v1/predict",
            json={"lead_days": 30, "age": 24, "gender": "M", "sms_received": 0, "appointment_weekday": 2},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertIn(r2.json["risk_level"], ("Low", "Moderate", "Elevated"))

        for bad in [{}, dict(self.legacy_payload, lead_days=-1), dict(self.legacy_payload, reminder=True)]:
            self.assertEqual(self.client.post("/api/v1/predict", json=bad).status_code, 400)
        self.assertEqual(self.client.post("/api/v1/predict", data="x").status_code, 415)

    def test_demo_isolation_booking_reschedule_cancel_and_reports(self):
        home = self.client.get("/")
        csrf = _extract_csrf(home.data)
        # CSRF enforcement
        self.assertEqual(self.client.post("/demo/start", data={"role": "patient"}).status_code, 403)

        # Start isolated demo as patient
        r = self.client.post("/demo/start", data={"_csrf_token": csrf, "role": "patient"}, follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Patient Appointment Portal", r.data)
        csrf2 = _extract_csrf(r.data)

        # Book an appointment on a clean future date
        future_date = (date.today() + timedelta(days=10)).isoformat()
        with get_conn() as conn:
            doc = conn.execute("SELECT id FROM doctors ORDER BY id ASC LIMIT 1").fetchone()
            pat = conn.execute("SELECT id FROM users WHERE role = 'patient' ORDER BY id DESC LIMIT 1").fetchone()

        b = self.client.post(
            "/patient/book",
            data={
                "_csrf_token": csrf2,
                "doctor_id": doc["id"],
                "appointment_date": future_date,
                "slot_time": "10:30",
                "reason": "Annual cardiac check",
                "sms_opt_in": "1",
            },
            follow_redirects=True,
        )
        self.assertEqual(b.status_code, 200)
        self.assertIn(b"confirmed for", b.data)

        # Double booking same slot must fail
        with self.assertRaises(ValueError):
            book_appointment(patient_id=pat["id"], doctor_id=doc["id"], appointment_date=future_date, slot_time="10:30")

        # Patient cannot open Admin portal
        self.assertEqual(self.client.get("/admin").status_code, 403)

        # Switch to Doctor & Admin demo portals
        r_doc = self.client.post("/demo/switch", data={"_csrf_token": csrf2, "role": "doctor"}, follow_redirects=True)
        self.assertEqual(r_doc.status_code, 200)
        self.assertIn(b"Doctor Schedule", r_doc.data)

        r_adm = self.client.post("/demo/switch", data={"_csrf_token": csrf2, "role": "admin"}, follow_redirects=True)
        self.assertEqual(r_adm.status_code, 200)
        self.assertIn(b"Administrator Operations", r_adm.data)

        # Export CSV and PDF reports
        csv_resp = self.client.get("/admin/export.csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn(b"Confirmation Code", csv_resp.data)

        pdf_resp = self.client.get("/admin/report.pdf")
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertTrue(pdf_resp.data.startswith(b"%PDF-"))

        # Another visitor client has completely separate demo session
        other = app.test_client()
        other_csrf = _extract_csrf(other.get("/").data)
        other_r = other.post("/demo/start", data={"_csrf_token": other_csrf, "role": "patient"}, follow_redirects=True)
        self.assertNotIn(b"Annual cardiac check", other_r.data)

        # Reset demo works cleanly
        rst = self.client.post("/demo/reset", data={"_csrf_token": csrf2}, follow_redirects=True)
        self.assertEqual(rst.status_code, 200)
        self.assertIn(b"reset to clean fictional data", rst.data)

    def test_reschedule_and_cancel_frees_slot(self):
        with get_conn() as conn:
            doc = conn.execute("SELECT id FROM doctors ORDER BY id ASC LIMIT 1").fetchone()
            pat = conn.execute("SELECT id FROM users WHERE role = 'patient' ORDER BY id ASC LIMIT 1").fetchone()
        if not pat:
            other = app.test_client()
            c = _extract_csrf(other.get("/").data)
            other.post("/demo/start", data={"_csrf_token": c, "role": "patient"})
            with get_conn() as conn:
                pat = conn.execute("SELECT id FROM users WHERE role = 'patient' ORDER BY id ASC LIMIT 1").fetchone()
        d1 = (date.today() + timedelta(days=20)).isoformat()
        d2 = (date.today() + timedelta(days=21)).isoformat()
        created = book_appointment(patient_id=pat["id"], doctor_id=doc["id"], appointment_date=d1, slot_time="16:00")
        reschedule_appointment(appointment_id=created["id"], new_date=d2, new_slot="16:30", actor_user_id=pat["id"], actor_role="patient")
        # Old slot is now free
        rebooked = book_appointment(patient_id=pat["id"], doctor_id=doc["id"], appointment_date=d1, slot_time="16:00")
        cancel_appointment(appointment_id=rebooked["id"], actor_user_id=pat["id"], actor_role="patient")
        cancel_appointment(appointment_id=created["id"], actor_user_id=pat["id"], actor_role="patient")
