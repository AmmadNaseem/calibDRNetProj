from __future__ import annotations


GRADE_NAMES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}


def clinical_recommendation(
    predicted_grade: int,
    confidence: float,
    reliable_threshold: float = 0.80,
    uncertain_threshold: float = 0.70,
) -> dict:
    if confidence < uncertain_threshold:
        return {
            "calibration_status": "UNCERTAIN",
            "recommendation": "Expert review needed before any clinical action.",
            "urgency": "review",
        }

    if predicted_grade >= 3:
        return {
            "calibration_status": "RELIABLE" if confidence >= reliable_threshold else "BORDERLINE",
            "recommendation": "Urgent specialist referral due to sight-threatening DR risk.",
            "urgency": "urgent",
        }

    if confidence < reliable_threshold:
        return {
            "calibration_status": "UNCERTAIN",
            "recommendation": "Manual ophthalmologist review recommended before clinical action.",
            "urgency": "review",
        }

    if predicted_grade <= 1:
        return {
            "calibration_status": "RELIABLE",
            "recommendation": "Routine screening follow-up.",
            "urgency": "routine",
        }
    return {
        "calibration_status": "RELIABLE",
        "recommendation": "Ophthalmologist review recommended; monitor progression risk.",
        "urgency": "follow-up",
    }

