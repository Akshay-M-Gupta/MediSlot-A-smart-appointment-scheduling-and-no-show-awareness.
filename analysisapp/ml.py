"""No-show ML training, evaluation, calibration, and explainability pipeline."""
from functools import lru_cache
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .dataset import FEATURE_LABELS, FEATURE_NAMES, build_training_matrix, row_to_features


def _build_candidates() -> dict:
    base_lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    calibrated_lr = CalibratedClassifierCV(
        make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        ),
        method="sigmoid",
        cv=5,
    )
    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression (balanced)": base_lr,
        "Logistic regression (calibrated)": calibrated_lr,
        "Random forest (balanced)": rf,
    }


def _evaluate_split(model, X, y_true) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pos_idx = classes.index(1) if 1 in classes else 0
    y_prob = proba[:, pos_idx] if 1 in classes else np.zeros(len(y_true))
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    roc_auc = round(float(roc_auc_score(y_true, y_prob)), 3) if len(set(y_true)) > 1 else 0.5
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 3),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        "roc_auc": roc_auc,
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


@lru_cache(maxsize=1)
def study():
    rows, labels = build_training_matrix()
    n = len(rows)
    # Chronological + patient-unique split (records are sorted by AppointmentDay and 1 row per PatientId)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    X_train, y_train = rows[:train_end], labels[:train_end]
    X_val, y_val = rows[train_end:val_end], labels[train_end:val_end]
    X_test, y_test = rows[val_end:], labels[val_end:]

    methods = _build_candidates()
    val_aucs = {}
    scores = []
    for name, model in methods.items():
        model.fit(X_train, y_train)
        val_metrics = _evaluate_split(model, X_val, y_val)
        test_metrics = _evaluate_split(model, X_test, y_test)
        val_aucs[name] = val_metrics["roc_auc"]
        scores.append(
            {
                "name": name,
                "validation_roc_auc": val_metrics["roc_auc"],
                "validation_f1": val_metrics["f1"],
                **test_metrics,
            }
        )

    # Select calibrated/discriminative winner using validation ROC-AUC (tie-break by validation F1)
    winner = max(
        scores,
        key=lambda s: (s["validation_roc_auc"], s["validation_f1"], -s["brier"]),
    )["name"]

    final_candidates = _build_candidates()
    final_model = final_candidates[winner].fit(X_train + X_val, y_train + y_val)

    # Fit an auxiliary interpretable LogisticRegression on train+val for transparent linear factor attribution
    explainer_lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    ).fit(X_train + X_val, y_train + y_val)

    counts = {
        "train": len(y_train),
        "validation": len(y_val),
        "test": len(y_test),
        "total": n,
        "positive_rate": round(sum(labels) / n, 4),
    }
    return final_model, winner, scores, counts, explainer_lr


def _risk_category(prob_pct: int) -> tuple[str, str]:
    if prob_pct >= 45:
        return "Elevated", "Schedule two reminders (24h and 2h prior) and offer easy rescheduling."
    if prob_pct >= 25:
        return "Moderate", "Send a standard 24-hour confirmation reminder."
    return "Low", "Standard automated appointment confirmation is sufficient."


def _human_reason(name: str, raw_val: int, direction: str) -> str:
    if name == "lead_days":
        if raw_val >= 14:
            return f"Long booking lead time ({raw_val} days) typically raises missed-visit likelihood."
        if raw_val <= 2:
            return f"Short booking lead time ({raw_val} days) strongly supports attendance."
        return f"Moderate booking lead time ({raw_val} days)."
    if name == "sms_received":
        return (
            "Reminder scheduled/sent helps reduce missed visits."
            if raw_val == 1
            else "No SMS reminder scheduled yet; enabling one is recommended."
        )
    if name == "age":
        return f"Patient age ({raw_val} yrs) contributed ({direction} risk)."
    if name == "scholarship":
        return "Social assistance enrollment indicator contributed to model estimate."
    if name == "appointment_weekday":
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_name = days[min(max(raw_val, 0), 6)]
        return f"Scheduled weekday ({day_name}) had a {direction} effect."
    return f"{FEATURE_LABELS.get(name, name)} ({raw_val}) had a {direction} effect."


def predict(features: list[int] | dict) -> dict:
    model, winner, _, _, explainer_lr = study()
    vec = row_to_features(features) if isinstance(features, dict) else [int(v) for v in features]
    classes = list(model.classes_)
    pos_idx = classes.index(1)
    prob = float(model.predict_proba([vec])[0][pos_idx])
    score = max(0, min(100, round(prob * 100)))
    label = 1 if prob >= 0.5 else 0
    risk_level, planning_tip = _risk_category(score)

    scaler = explainer_lr.named_steps["standardscaler"]
    lr = explainer_lr.named_steps["logisticregression"]
    z = scaler.transform([vec])[0]
    contribs = z * lr.coef_[0]

    factors = []
    for idx, fname in enumerate(FEATURE_NAMES):
        c = float(contribs[idx])
        direction = "increases" if c >= 0 else "reduces"
        factors.append(
            {
                "feature": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "value": vec[idx],
                "contribution": round(c, 3),
                "direction": direction,
                "explanation": _human_reason(fname, vec[idx], direction),
            }
        )
    factors.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    return {
        "score": score,
        "probability": round(prob, 4),
        "label": label,
        "risk_level": risk_level,
        "model": winner,
        "planning_recommendation": planning_tip,
        "top_factors": factors[:5],
    }
