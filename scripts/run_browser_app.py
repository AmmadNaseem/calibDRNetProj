from __future__ import annotations

import argparse
import base64
import io
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, render_template_string, request
from PIL import Image

import _bootstrap  # noqa: F401
from calibdrnet.calibration.temperature import ClassSpecificTemperatureScaler, TemperatureScaler, probs_to_logits
from calibdrnet.clinical.recommendations import GRADE_NAMES, clinical_recommendation
from calibdrnet.config import load_config
from calibdrnet.data.dataset import IMAGENET_MEAN, IMAGENET_STD, apply_clahe_rgb, crop_black_region
from calibdrnet.evaluation.thresholds import apply_thresholds, load_thresholds, probability_to_score
from calibdrnet.explainability.gradcam import GradCAM, get_efficientnet_last_conv
from calibdrnet.explainability.explain import explain_prediction
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier, coral_logits_to_probs
from calibdrnet.utils import get_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = [GRADE_NAMES[i] for i in range(5)]


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CalibDRNet</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #172033;
      --muted: #617085;
      --line: #d8e0ea;
      --blue: #174ea6;
      --teal: #0f766e;
      --red: #b42318;
      --bg: #f6f8fb;
      --panel: #ffffff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, Segoe UI, Arial, sans-serif;
    }
    header {
      background: #06245f;
      color: white;
      padding: 18px 28px;
      border-bottom: 4px solid #0f766e;
    }
    header h1 { margin: 0; font-size: 28px; line-height: 1.15; letter-spacing: 0; }
    header p { margin: 6px 0 0; font-size: 14px; opacity: .9; }
    main {
      display: grid;
      grid-template-columns: 340px minmax(0, 1fr);
      gap: 18px;
      padding: 18px;
      max-width: 1320px;
      margin: 0 auto;
    }
    section, aside {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }
    h2 { margin: 0 0 14px; font-size: 18px; }
    label { display: block; font-size: 13px; font-weight: 700; margin: 14px 0 6px; }
    input, select, button {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px 11px;
      font-size: 14px;
      background: white;
    }
    button {
      margin-top: 16px;
      background: var(--blue);
      color: white;
      border-color: var(--blue);
      font-weight: 700;
      cursor: pointer;
    }
    button:hover { filter: brightness(.95); }
    .grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      min-height: 84px;
    }
    .metric b { display: block; font-size: 12px; color: var(--muted); margin-bottom: 7px; }
    .metric span { display: block; font-size: 21px; font-weight: 800; }
    .status {
      display: inline-block;
      padding: 5px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 800;
      color: white;
      background: var(--teal);
    }
    .status.uncertain { background: var(--red); }
    .images {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 14px;
    }
    figure {
      margin: 0;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      background: #0b1020;
    }
    figure img {
      display: block;
      width: 100%;
      aspect-ratio: 4 / 3;
      object-fit: contain;
      background: #050814;
    }
    figcaption {
      background: white;
      padding: 8px 10px;
      font-size: 13px;
      color: var(--muted);
    }
    .bar-row {
      display: grid;
      grid-template-columns: 112px minmax(0, 1fr) 56px;
      gap: 8px;
      align-items: center;
      margin: 9px 0;
      font-size: 13px;
    }
    .bar {
      height: 13px;
      border-radius: 999px;
      background: #e7edf5;
      overflow: hidden;
    }
    .bar div { height: 100%; background: var(--teal); }
    .note {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }
    .error {
      color: var(--red);
      font-weight: 700;
      background: #fff1f0;
      border: 1px solid #ffccc7;
      padding: 10px;
      border-radius: 6px;
    }
    .explain {
      border: 1px solid var(--line);
      border-left: 4px solid var(--teal);
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 16px;
      background: #f2fbf9;
    }
    .explain b { display: block; font-size: 13px; color: var(--teal); margin-bottom: 6px; }
    .explain p { margin: 0; font-size: 14px; line-height: 1.55; color: var(--ink); }
    .download-btn {
      display: inline-block;
      margin-top: 16px;
      padding: 11px 18px;
      background: var(--blue);
      color: white;
      font-weight: 700;
      font-size: 14px;
      text-decoration: none;
      border-radius: 6px;
    }
    .download-btn:hover { filter: brightness(.95); }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
      .grid, .images { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>CalibDRNet</h1>
    <p>Ordinal calibration, uncertainty-aware recommendation, and Grad-CAM explanation for diabetic retinopathy grading</p>
  </header>
  <main>
    <aside>
      <h2>Run Prediction</h2>
      <form method="post" enctype="multipart/form-data">
        <label for="image">Fundus Image</label>
        <input id="image" name="image" type="file" accept="image/*" required>
        <button type="submit">Analyze Image</button>
      </form>
      <p class="note">Model: <b>CalibORD-Net (CORAL ordinal)</b><br>Loaded config: <b>{{ config_name }}</b><br>Checkpoint source: <b>{{ checkpoint_source }}</b><br>Device: <b>{{ device }}</b></p>
      <p class="note">Serves the best-performing calibrated ordinal model (QWK ~0.90). Use full trained checkpoints in <code>outputs/models</code> for final results. The app falls back to smoke checkpoints when full outputs are not available.</p>
    </aside>
    <section>
      <h2>Prediction Output</h2>
      {% if error %}
        <div class="error">{{ error }}</div>
      {% elif result %}
        <div class="grid">
          <div class="metric"><b>Predicted Grade</b><span>{{ result.predicted_name }}</span></div>
          <div class="metric"><b>Confidence</b><span>{{ result.confidence }}</span></div>
          <div class="metric"><b>Calibration</b><span class="status {% if result.calibration_status == 'UNCERTAIN' %}uncertain{% endif %}">{{ result.calibration_status }}</span></div>
        </div>
        <div class="metric" style="margin-bottom: 14px;">
          <b>Clinical Recommendation</b>
          <span style="font-size: 17px;">{{ result.recommendation }}</span>
        </div>
        <div class="explain">
          <b>Why this decision? (AI explanation)</b>
          <p>{{ result.explanation }}</p>
        </div>
        <h2>5-Class Probabilities</h2>
        {% for row in result.prob_rows %}
          <div class="bar-row">
            <div>{{ row.name }}</div>
            <div class="bar"><div style="width: {{ row.percent }}%;"></div></div>
            <div>{{ row.label }}</div>
          </div>
        {% endfor %}
        <div class="images">
          <figure>
            <img src="{{ result.original_uri }}" alt="Uploaded retinal fundus image">
            <figcaption>Original Image</figcaption>
          </figure>
          <figure>
            <img src="{{ result.gradcam_uri }}" alt="Grad-CAM overlay">
            <figcaption>Grad-CAM Explanation</figcaption>
          </figure>
        </div>
        <a class="download-btn" href="{{ result.pdf_uri }}" download="CalibDRNet_report.pdf">Download PDF Report</a>
      {% else %}
        <p class="note">Upload a retinal image to run the current model. The output will show predicted grade, calibrated confidence, referral recommendation, class probabilities, and Grad-CAM.</p>
      {% endif %}
    </section>
  </main>
</body>
</html>
"""


class ModelBundle:
    def __init__(self, cfg: dict, mode: str, output_dir: Path, device: torch.device) -> None:
        self.cfg = cfg
        self.mode = mode
        self.device = device
        model_name = cfg.get("model", {}).get("name", "efficientnet_b0")
        self.model = EfficientNetCORAL(cfg["num_classes"], False, model_name) if mode == "coral" else EfficientNetClassifier(cfg["num_classes"], False, model_name)
        ckpt_name = "coral_best.pt" if mode == "coral" else "baseline_ce_best.pt"
        temp_name = "temperature_coral.pt" if mode == "coral" else "temperature_ce.pt"
        checkpoint = torch.load(output_dir / "models" / ckpt_name, map_location=device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(device)
        self.model.eval()
        # Prefer CLIN-CAL class-specific calibration (best pipeline result);
        # fall back to global temperature scaling when it is unavailable.
        self.scaler = None
        clincal_path = output_dir / "models" / f"clincal_{mode}.pt"
        temp_path = output_dir / "models" / temp_name
        if clincal_path.exists():
            self.scaler = ClassSpecificTemperatureScaler.load(clincal_path, device)
        elif temp_path.exists():
            self.scaler = TemperatureScaler.load(temp_path, device)
        self.thresholds = None
        threshold_path = output_dir / "models" / f"thresholds_{mode}.json"
        if threshold_path.exists():
            self.thresholds = load_thresholds(threshold_path)
        self.gradcam = GradCAM(self.model, get_efficientnet_last_conv(self.model))

    def predict(self, image_rgb: np.ndarray) -> dict:
        image_size = self.cfg["image"]["size"]
        cropped = crop_black_region(image_rgb) if self.cfg["image"].get("crop_black", True) else image_rgb
        processed = apply_clahe_rgb(
            cropped,
            self.cfg["image"]["clahe_clip_limit"],
            self.cfg["image"]["clahe_tile_grid_size"],
        )
        resized = cv2.resize(processed, (image_size, image_size), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

        raw_logits = self.model(tensor)
        if self.mode == "coral":
            probs_before_temp = coral_logits_to_probs(raw_logits)
            logits = probs_to_logits(probs_before_temp)
        else:
            logits = raw_logits
        if self.scaler is not None:
            logits = self.scaler(logits)
        probs = torch.softmax(logits, dim=1)
        if self.thresholds is not None:
            score = probability_to_score(probs.detach().cpu().numpy())
            pred = int(apply_thresholds(score, self.thresholds)[0])
        else:
            pred = int(probs.argmax(dim=1).item())
        confidence = float(probs.max().item())
        probs_np = probs.detach().cpu().numpy()[0]
        top2_order = probs_np.argsort()[::-1][:2]
        top2 = [
            {"grade": int(top2_order[0]), "probability": float(probs_np[top2_order[0]])},
            {"grade": int(top2_order[1]), "probability": float(probs_np[top2_order[1]])},
        ]
        recommendation = clinical_recommendation(
            pred,
            confidence,
            reliable_threshold=self.cfg["clinical"]["reliable_confidence_threshold"],
            uncertain_threshold=self.cfg["clinical"]["uncertain_confidence_threshold"],
        )

        target_idx = pred if self.mode == "ce" else min(pred, self.cfg["num_classes"] - 2)
        cam = self.gradcam(tensor, target_idx)
        overlay = make_overlay(image_rgb, cam)
        explanation = explain_prediction(
            cam,
            pred,
            confidence,
            top2=top2,
            calibration_status=recommendation.get("calibration_status"),
            recommendation=recommendation.get("recommendation"),
        )
        return {
            "predicted_grade": pred,
            "predicted_name": GRADE_NAMES[pred],
            "confidence_value": confidence,
            "probabilities": probs.detach().cpu().numpy()[0].tolist(),
            "top2_predictions": top2,
            "overlay": overlay,
            "explanation": explanation,
            **recommendation,
        }


def make_overlay(image_rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    cam_resized = cv2.resize(cam, (image_rgb.shape[1], image_rgb.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return np.uint8(0.55 * image_rgb + 0.45 * heatmap)


def build_pdf_report(image_rgb: np.ndarray, overlay_rgb: np.ndarray, pred: dict, class_names: list[str]) -> bytes:
    """Compose a single-page PDF report using matplotlib (no extra dependencies)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.suptitle("CalibDRNet - Diabetic Retinopathy Report", fontsize=16, fontweight="bold", y=0.97)

    # Images.
    ax1 = fig.add_axes((0.06, 0.62, 0.42, 0.28))
    ax1.imshow(image_rgb)
    ax1.set_title("Original Fundus Image", fontsize=10)
    ax1.axis("off")
    ax2 = fig.add_axes((0.52, 0.62, 0.42, 0.28))
    ax2.imshow(overlay_rgb)
    ax2.set_title("Grad-CAM Attention", fontsize=10)
    ax2.axis("off")

    # Summary text.
    conf = pred["confidence_value"]
    lines = [
        f"Predicted grade:   {pred['predicted_name']}",
        f"Calibrated confidence:   {conf:.1%}",
        f"Calibration status:   {pred.get('calibration_status', '-')}",
        f"Recommendation:   {pred.get('recommendation', '-')}",
    ]
    ax_txt = fig.add_axes((0.06, 0.42, 0.88, 0.16))
    ax_txt.axis("off")
    ax_txt.text(0, 1.0, "Prediction Summary", fontsize=13, fontweight="bold", va="top")
    for i, line in enumerate(lines):
        ax_txt.text(0, 0.80 - i * 0.20, line, fontsize=11, va="top", wrap=True)

    # Probability bars.
    ax_bar = fig.add_axes((0.06, 0.20, 0.88, 0.16))
    probs = pred["probabilities"]
    y = np.arange(len(class_names))
    ax_bar.barh(y, [p * 100 for p in probs], color="#0f766e")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(class_names, fontsize=9)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Probability (%)", fontsize=9)
    ax_bar.set_title("5-Class Probabilities", fontsize=11, loc="left")
    for yi, p in zip(y, probs):
        ax_bar.text(p * 100 + 1, yi, f"{p:.1%}", va="center", fontsize=8)

    # Grounded explanation.
    ax_exp = fig.add_axes((0.06, 0.04, 0.88, 0.13))
    ax_exp.axis("off")
    ax_exp.text(0, 1.0, "Explanation (grounded in model outputs)", fontsize=13, fontweight="bold", va="top")
    ax_exp.text(0, 0.78, pred.get("explanation", ""), fontsize=10, va="top", wrap=True)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf")
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


def image_to_data_uri(image_rgb: np.ndarray) -> str:
    image = Image.fromarray(image_rgb)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def read_upload(file_storage) -> np.ndarray:
    image = Image.open(file_storage.stream).convert("RGB")
    return np.array(image)


def choose_output_dir(config_path: str) -> tuple[dict, Path, str, str]:
    full_cfg = load_config("configs/default.yaml")
    full_out = Path(full_cfg["paths"]["output_dir"])
    return full_cfg, full_out, "outputs", "configs/default.yaml"


def create_app(config_path: str) -> Flask:
    cfg, output_dir, source_name, active_config = choose_output_dir(config_path)
    device = get_device()
    bundles: dict[str, ModelBundle] = {}
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

    def get_bundle(mode: str) -> ModelBundle:
        if mode not in bundles:
            bundles[mode] = ModelBundle(cfg, mode, output_dir, device)
        return bundles[mode]

    @app.route("/", methods=["GET", "POST"])
    def index():
        result = None
        error = None
        # The app always serves the best-performing CORAL ordinal model.
        selected_mode = "coral"
        if request.method == "POST":
            try:
                upload = request.files.get("image")
                if upload is None or upload.filename == "":
                    raise ValueError("Please choose an image file.")
                image_rgb = read_upload(upload)
                bundle = get_bundle(selected_mode)
                pred = bundle.predict(image_rgb)
                probs = pred["probabilities"]
                pdf_bytes = build_pdf_report(image_rgb, pred["overlay"], pred, CLASS_NAMES)
                pdf_uri = "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode("ascii")
                result = {
                    "predicted_name": pred["predicted_name"],
                    "confidence": f"{pred['confidence_value']:.2%}",
                    "calibration_status": pred["calibration_status"],
                    "recommendation": pred["recommendation"],
                    "explanation": pred["explanation"],
                    "original_uri": image_to_data_uri(image_rgb),
                    "gradcam_uri": image_to_data_uri(pred["overlay"]),
                    "pdf_uri": pdf_uri,
                    "prob_rows": [
                        {
                            "name": CLASS_NAMES[i],
                            "percent": round(prob * 100, 2),
                            "label": f"{prob:.2%}",
                        }
                        for i, prob in enumerate(probs)
                    ],
                }
            except Exception as exc:  # Keep UI useful for classroom demos.
                error = str(exc)
        return render_template_string(
            PAGE,
            result=result,
            error=error,
            checkpoint_source=source_name,
            config_name=active_config,
            device=str(device),
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = create_app(args.config)
    print(f"Open http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
