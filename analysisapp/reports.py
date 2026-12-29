"""PDF and CSV report generation matching database records."""
import csv
import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_confirmation_pdf(appointment: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title=f"MediSlot Confirmation {appointment['confirmation_code']}")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("MediSlot — Appointment Confirmation", styles["Title"]),
        Spacer(1, 8),
        Paragraph(
            "Research-Based Functional MVP · Not Clinically Validated. "
            "No-show estimates support scheduling and reminders only and never restrict care.",
            styles["BodyText"],
        ),
        Spacer(1, 14),
    ]
    rows = [
        ["Confirmation Code", appointment["confirmation_code"]],
        ["Status", appointment["status"].upper()],
        ["Patient", f"{appointment['patient_name']} ({appointment['medical_id']})"],
        ["Department", appointment["department_name"]],
        ["Doctor", appointment["doctor_name"]],
        ["Date & Time", f"{appointment['appointment_date']} at {appointment['slot_time']}"],
        ["Reason", appointment["reason"]],
        ["Estimated No-Show Risk", f"{appointment['risk_score']}% ({appointment['risk_level']})"],
    ]
    table = Table(rows, colWidths=[170, 320])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(table)
    doc.build(story)
    return buf.getvalue()


def build_admin_csv(appointments: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Confirmation Code", "Date", "Slot", "Status", "Patient", "Medical ID",
            "Department", "Doctor", "Risk Score (%)", "Risk Level", "SMS Opt-In",
        ]
    )
    for a in appointments:
        writer.writerow(
            [
                a["confirmation_code"], a["appointment_date"], a["slot_time"], a["status"],
                a["patient_name"], a["medical_id"], a["department_name"], a["doctor_name"],
                a["risk_score"], a["risk_level"], "Yes" if a["sms_opt_in"] else "No",
            ]
        )
    return buf.getvalue().encode("utf-8")


def build_admin_pdf(summary: dict, appointments: list[dict]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title="MediSlot Attendance & No-Show Report")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("MediSlot — Attendance & No-Show Analytics Report", styles["Title"]),
        Spacer(1, 6),
        Paragraph(
            "Research-Based Functional MVP (Developer: Akshay Gupta). "
            "Data shown reflects active non-clinical demonstration/clinic records.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]
    kpi_rows = [
        ["Metric", "Value"],
        ["Total Appointments", str(summary["total"])],
        ["Confirmed / Booked / Rescheduled", str(summary["active"])],
        ["Completed", str(summary["completed"])],
        ["No-Shows", str(summary["no_show"])],
        ["Cancelled", str(summary["cancelled"])],
        ["Recorded No-Show Rate", f"{summary['no_show_rate']}%"],
        ["Average Predicted Risk", f"{summary['avg_risk']}%"],
    ]
    t1 = Table(kpi_rows, colWidths=[240, 220])
    t1.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([t1, Spacer(1, 16), Paragraph("Recent Appointments", styles["Heading2"]), Spacer(1, 6)])

    table_rows = [["Code", "Date", "Patient", "Doctor", "Status", "Risk"]]
    for a in appointments[:25]:
        table_rows.append(
            [
                a["confirmation_code"],
                f"{a['appointment_date']} {a['slot_time']}",
                a["patient_name"],
                a["doctor_name"],
                a["status"],
                f"{a['risk_score']}%",
            ]
        )
    t2 = Table(table_rows, colWidths=[70, 95, 100, 110, 75, 45])
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t2)
    doc.build(story)
    return buf.getvalue()
