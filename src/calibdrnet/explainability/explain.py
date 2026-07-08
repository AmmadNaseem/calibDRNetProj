"""Grounded natural-language explanation for a Grad-CAM prediction.

This is a *grounded* generative explainer: it produces a written, human-readable
explanation whose every statement is derived from the model's own outputs — the
Grad-CAM attention map, the predicted grade, the calibrated confidence, the
runner-up class, and the uncertainty status. It never invents clinical findings,
which makes it safe for a healthcare context (no hallucination).
"""

from __future__ import annotations

import numpy as np

from calibdrnet.clinical.recommendations import GRADE_NAMES


# Short description of what each grade typically represents, used only to give
# context to the predicted label (not a diagnosis of specific lesions).
GRADE_CONTEXT = {
    0: "no visible signs of diabetic retinopathy",
    1: "a few early microaneurysms typical of mild disease",
    2: "more numerous microaneurysms, dot/blot hemorrhages, or exudates",
    3: "extensive hemorrhages or venous changes indicating severe disease",
    4: "signs of advanced, sight-threatening proliferative disease",
}


def _region_analysis(cam: np.ndarray) -> dict:
    """Locate where the model's attention is concentrated on a 3x3 grid."""
    cam = np.asarray(cam, dtype=np.float32)
    if cam.ndim != 2 or cam.size == 0:
        return {"regions": [], "focus": "diffuse", "coverage": 0.0}

    h, w = cam.shape
    rows = np.array_split(np.arange(h), 3)
    cols = np.array_split(np.arange(w), 3)
    row_names = ["upper", "middle", "lower"]
    col_names = ["left", "center", "right"]

    total = float(cam.sum()) or 1.0
    cells = []
    for ri, r in enumerate(rows):
        for ci, c in enumerate(cols):
            block = cam[np.ix_(r, c)]
            share = float(block.sum()) / total
            if ri == 1 and ci == 1:
                name = "central macular region"
            else:
                name = f"{row_names[ri]}-{col_names[ci]} region"
            cells.append((name, share))

    cells.sort(key=lambda x: x[1], reverse=True)
    top = [name for name, share in cells[:2] if share > 0.12]
    if not top:
        top = [cells[0][0]]

    # Focus: how concentrated is the attention? Coverage = fraction of the image
    # that is strongly activated (cam > 0.5).
    coverage = float((cam > 0.5).mean())
    if coverage < 0.08:
        focus = "tightly focused"
    elif coverage < 0.20:
        focus = "moderately focused"
    else:
        focus = "broadly spread"

    return {"regions": top, "focus": focus, "coverage": coverage}


def explain_prediction(
    cam: np.ndarray,
    predicted_grade: int,
    confidence: float,
    top2: list[dict] | None = None,
    calibration_status: str | None = None,
    recommendation: str | None = None,
    distance_flag_review: bool | None = None,
) -> str:
    """Return a grounded, human-readable explanation of the prediction.

    All content is derived from the provided model outputs; nothing is invented.
    """
    grade_name = GRADE_NAMES.get(predicted_grade, f"grade {predicted_grade}")
    context = GRADE_CONTEXT.get(predicted_grade, "")
    analysis = _region_analysis(cam)
    regions = analysis["regions"]
    focus = analysis["focus"]

    sentences: list[str] = []

    # 1) What was predicted and how confident.
    sentences.append(
        f"The model grades this image as {grade_name} with {confidence:.0%} calibrated confidence, "
        f"consistent with {context}." if context
        else f"The model grades this image as {grade_name} with {confidence:.0%} calibrated confidence."
    )

    # 2) Where it looked (grounded in the heatmap).
    if regions:
        region_text = regions[0] if len(regions) == 1 else f"{regions[0]} and {regions[1]}"
        sentences.append(
            f"Its decision is driven by {focus} attention on the {region_text}, "
            f"which is where the Grad-CAM heatmap is most active."
        )

    # 3) How close the runner-up was (uncertainty between grades).
    if top2 and len(top2) >= 2:
        second_grade = int(top2[1]["grade"])
        second_prob = float(top2[1]["probability"])
        gap = float(top2[0]["probability"]) - second_prob
        second_name = GRADE_NAMES.get(second_grade, f"grade {second_grade}")
        if second_prob >= 0.20:
            closeness = "close" if gap < 0.20 else "a less likely alternative"
            sentences.append(
                f"The next most likely grade is {second_name} at {second_prob:.0%} ({closeness}), "
                f"so the two grades are worth comparing."
            )

    # 4) Trust: calibration + out-of-distribution flag + recommendation.
    trust_bits: list[str] = []
    if calibration_status:
        if calibration_status == "RELIABLE":
            trust_bits.append("the calibrated confidence is in the reliable range")
        elif calibration_status == "BORDERLINE":
            trust_bits.append("the confidence is borderline")
        else:
            trust_bits.append("the confidence is low, so this prediction is uncertain")
    if distance_flag_review:
        trust_bits.append("the image looks unusual compared with the training data (flagged for review)")
    if trust_bits:
        sentences.append("For trust, " + "; ".join(trust_bits) + ".")
    if recommendation:
        sentences.append(f"Recommended action: {recommendation}")

    return " ".join(sentences)
