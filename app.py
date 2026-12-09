
"""
SatelliteVision — Flask + TensorFlow image enhancement application.

Run:
    python app.py

Open:
    http://127.0.0.1:5000
"""

import base64
import io
import json
import time
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import tensorflow as tf

from flask import (
    Flask,
    jsonify,
    request,
    send_file,
    send_from_directory,
)

from PIL import Image, UnidentifiedImageError
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from werkzeug.utils import secure_filename


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
STATIC_DIR = ROOT / "static"

SCALE = 2
MAX_LR_SIDE = 256
MAX_UPLOAD_SIZE = 20 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "tif",
    "tiff",
}

app = Flask(
    __name__,
    static_folder=str(STATIC_DIR),
)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

DEVICE = (
    "GPU"
    if tf.config.list_physical_devices("GPU")
    else "CPU"
)

MODELS = {}
MODEL_ERRORS = {}
LAST_REPORT = None


# ============================================================
# MODEL LOADING
# ============================================================

def load_models():
    """
    Load available trained models independently.
    One model failing will not prevent the other from loading.
    """

    model_paths = {
        "srcnn": MODEL_DIR / "srcnn_best.keras",
        "esrgan": MODEL_DIR / "esrgan_generator_psnr_stage.keras",
    }

    for name, path in model_paths.items():

        try:
            if not path.exists():
                MODEL_ERRORS[name] = (
                    f"Model file not found: {path.name}"
                )
                print(f"[MODEL] {name.upper()} not found.")
                continue

            MODELS[name] = tf.keras.models.load_model(
                str(path),
                compile=False,
            )

            MODEL_ERRORS.pop(name, None)

            print(f"[MODEL] {name.upper()} loaded successfully.")

        except Exception as exc:
            MODEL_ERRORS[name] = str(exc)
            print(f"[MODEL ERROR] {name.upper()}: {exc}")


load_models()


# ============================================================
# JSON UTILITIES
# ============================================================

def read_json(path):
    """Read a JSON file safely."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# IMAGE UTILITIES
# ============================================================

def allowed_file(filename):
    if not filename or "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[-1].lower()

    return extension in ALLOWED_EXTENSIONS


def image_to_array(image):
    """Convert PIL image to normalized RGB NumPy array."""

    image = image.convert("RGB")

    array = np.asarray(
        image,
        dtype=np.float32,
    )

    return array / 255.0


def array_to_image(array):
    """Convert model output into a valid RGB PIL image."""

    if hasattr(array, "numpy"):
        array = array.numpy()

    array = np.asarray(array)

    if array.ndim == 4:
        array = array[0]

    if array.ndim == 2:
        array = np.stack(
            [array, array, array],
            axis=-1,
        )

    if array.ndim != 3:
        raise ValueError(
            f"Unexpected model output shape: {array.shape}"
        )

    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)

    elif array.shape[-1] > 3:
        array = array[..., :3]

    if not np.isfinite(array).all():
        raise ValueError(
            "Model generated invalid pixel values."
        )

    array = np.clip(array, 0.0, 1.0)

    array = (array * 255.0).round().astype(np.uint8)

    return Image.fromarray(array)


def resize_lr(image):
    """
    Resize an uploaded low-resolution image while preserving
    aspect ratio and keeping dimensions suitable for 2x scaling.
    """

    image = image.convert("RGB")

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions.")

    scale = min(
        1.0,
        MAX_LR_SIDE / max(width, height),
    )

    new_width = max(8, int(width * scale))
    new_height = max(8, int(height * scale))

    new_width -= new_width % 2
    new_height -= new_height % 2

    new_width = max(8, new_width)
    new_height = max(8, new_height)

    return image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )


def resize_hr(image):
    """Limit reference image size and make dimensions even."""

    image = image.convert("RGB")

    width, height = image.size

    max_side = MAX_LR_SIDE * SCALE

    scale = min(
        1.0,
        max_side / max(width, height),
    )

    new_width = max(16, int(width * scale))
    new_height = max(16, int(height * scale))

    new_width -= new_width % SCALE
    new_height -= new_height % SCALE

    new_width = max(16, new_width)
    new_height = max(16, new_height)

    return image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )


def encode_png(image):
    """Encode an image as a base64 PNG data URL."""

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


def bicubic_upscale(image):
    """Create a bicubic baseline at the configured scale."""

    width, height = image.size

    return image.resize(
        (width * SCALE, height * SCALE),
        Image.Resampling.BICUBIC,
    )


# ============================================================
# MODEL INFERENCE
# ============================================================

def infer(model_name, lr_image):
    """
    Run inference using SRCNN or ESRGAN.

    SRCNN receives a bicubic-upscaled image.
    ESRGAN receives the original low-resolution image.
    """

    if model_name not in MODELS:
        raise ValueError(
            f"{model_name.upper()} model is not loaded."
        )

    model = MODELS[model_name]

    if model_name == "srcnn":
        input_image = bicubic_upscale(lr_image)
    else:
        input_image = lr_image

    input_array = image_to_array(input_image)

    model_input = np.expand_dims(
        input_array,
        axis=0,
    )

    start_time = time.perf_counter()

    prediction = model(
        model_input,
        training=False,
    )

    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]

    elif isinstance(prediction, dict):
        prediction = next(iter(prediction.values()))

    if hasattr(prediction, "numpy"):
        prediction = prediction.numpy()

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000.0

    output_image = array_to_image(prediction)

    expected_size = (
        lr_image.width * SCALE,
        lr_image.height * SCALE,
    )

    if output_image.size != expected_size:
        output_image = output_image.resize(
            expected_size,
            Image.Resampling.LANCZOS,
        )

    return output_image, round(elapsed_ms, 2)


# ============================================================
# IMAGE METRICS
# ============================================================

def metrics_against_reference(reference, prediction):
    """
    Calculate PSNR, SSIM and MSE.

    Both images must have matching dimensions.
    """

    reference = reference.convert("RGB")
    prediction = prediction.convert("RGB")

    if reference.size != prediction.size:
        prediction = prediction.resize(
            reference.size,
            Image.Resampling.LANCZOS,
        )

    ref_array = np.asarray(
        reference,
        dtype=np.float32,
    )

    pred_array = np.asarray(
        prediction,
        dtype=np.float32,
    )

    mse = float(
        np.mean(
            (ref_array - pred_array) ** 2
        )
    )

    psnr = peak_signal_noise_ratio(
        ref_array,
        pred_array,
        data_range=255,
    )

    min_dimension = min(reference.size)

    if min_dimension < 7:
        ssim_value = None
    else:
        ssim_value = structural_similarity(
            ref_array,
            pred_array,
            channel_axis=-1,
            data_range=255,
        )

    return {
        "psnr": round(float(psnr), 3),
        "ssim": (
            round(float(ssim_value), 4)
            if ssim_value is not None
            else None
        ),
        "mse": round(mse, 3),
    }


# ============================================================
# HOME PAGE
# ============================================================

@app.get("/")
def home():
    return send_from_directory(
        STATIC_DIR,
        "index.html",
    )


# ============================================================
# API: STATUS
# ============================================================

@app.get("/api/status")
def api_status():

    return jsonify({
        "device": DEVICE,

        "models": {
            "srcnn": "srcnn" in MODELS,
            "esrgan": "esrgan" in MODELS,
        },

        "srcnn": "srcnn" in MODELS,
        "esrgan": "esrgan" in MODELS,

        "scale": SCALE,

        "errors": MODEL_ERRORS,
    })


# ============================================================
# API: TRAINING HISTORY
# ============================================================



@app.get("/api/training-history")
def get_training_history():
    history_dir = RESULT_DIR / "training_history"

    result = {
        "srcnn": None,
        "esrgan": None,
        "available": [],
        "errors": {},
        "paths": {},
    }

    files = {
        "srcnn": "srcnn_training_history.json",
        "esrgan": "esrgan_training_history.json",
    }

    for name, filename in files.items():
        path = history_dir / filename
        result["paths"][name] = str(path)

        if not path.is_file():
            result["errors"][name] = (
                f"Training history file not found: {path}"
            )
            continue

        try:
            with path.open("r", encoding="utf-8-sig") as f:
                history = json.load(f)

            if not isinstance(history, dict):
                raise ValueError(
                    "Training history must be a JSON object."
                )

            # Support wrapped Keras exports.
            if isinstance(history.get("history"), dict):
                history = history["history"]

            elif isinstance(history.get("metrics"), dict):
                history = history["metrics"]

            # Validate actual metric data.
            if name == "srcnn":
                required = [
                    "loss",
                    "psnr",
                    "val_loss",
                    "val_psnr",
                ]

                missing = [
                    key for key in required
                    if key not in history
                ]

                if missing:
                    raise ValueError(
                        "Missing SRCNN metrics: "
                        + ", ".join(missing)
                    )

            elif name == "esrgan":
                for stage in ("stage1", "stage2"):
                    if not isinstance(history.get(stage), dict):
                        raise ValueError(
                            f"Missing ESRGAN {stage} history."
                        )

            result[name] = history
            result["available"].append(name)

            print(
                f"[HISTORY] Loaded {name.upper()} history "
                f"from {path}"
            )

        except Exception as exc:
            result["errors"][name] = str(exc)

            app.logger.exception(
                "Could not load %s training history",
                name.upper()
            )

    return jsonify(result)

# ============================================================
# API: EVALUATION RESULTS
# ============================================================

@app.get("/api/results")
def get_results():

    srcnn_path = RESULT_DIR / "srcnn_evaluation.json"
    esrgan_path = RESULT_DIR / "esrgan_evaluation.json"

    response = {
        "srcnn": {},
        "esrgan": {},
        "srcnn_time": {},
        "esrgan_time": {},
        "srcnn_training": {},
        "esrgan_training": {},
        "data": {},
        "errors": {},
    }

    found_separate_results = False

    if srcnn_path.exists():
        try:
            srcnn_data = read_json(srcnn_path)

            response["srcnn"] = srcnn_data.get(
                "test_metrics_uint8_range_255",
                {},
            )

            response["srcnn_time"] = srcnn_data.get(
                "inference_time",
                {},
            )

            response["srcnn_training"] = srcnn_data.get(
                "training",
                {},
            )

            found_separate_results = True

        except Exception as exc:
            response["errors"]["srcnn"] = str(exc)

    if esrgan_path.exists():
        try:
            esrgan_data = read_json(esrgan_path)

            response["esrgan"] = esrgan_data.get(
                "test_metrics_uint8_range_255",
                {},
            )

            response["esrgan_time"] = esrgan_data.get(
                "inference_time",
                {},
            )

            response["esrgan_training"] = esrgan_data.get(
                "training",
                {},
            )

            response["data"] = esrgan_data.get(
                "data",
                {},
            )

            found_separate_results = True

        except Exception as exc:
            response["errors"]["esrgan"] = str(exc)

    if found_separate_results:
        return jsonify(response)

    fallback_path = RESULT_DIR / "evaluation_results.json"

    if fallback_path.exists():
        try:
            fallback_data = read_json(fallback_path)

            response.update({
                "metrics": fallback_data.get(
                    "metrics",
                    {},
                ),

                "inference_time": fallback_data.get(
                    "inference_time",
                    {},
                ),

                "data": fallback_data.get(
                    "data",
                    {},
                ),

                "training": fallback_data.get(
                    "training",
                    {},
                ),

                "settings": fallback_data.get(
                    "settings",
                    {},
                ),

                "quick_test_run": fallback_data.get(
                    "quick_test_run",
                    False,
                ),
            })

        except Exception as exc:
            response["errors"]["evaluation_results"] = str(exc)

    return jsonify(response)


# ============================================================
# API: IMAGE ENHANCEMENT
# ============================================================

@app.post("/api/enhance")
def enhance():

    global LAST_REPORT

    if "image" not in request.files:
        return jsonify({
            "error": "Please choose an image first."
        }), 400

    upload = request.files["image"]

    if not upload.filename:
        return jsonify({
            "error": "The selected file has no filename."
        }), 400

    if not allowed_file(upload.filename):
        return jsonify({
            "error": "Unsupported image format. Use PNG, JPG, JPEG, TIF or TIFF."
        }), 400

    selected_models = request.form.get(
        "models",
        "srcnn,esrgan",
    )

    selected_models = [
        model.strip().lower()
        for model in selected_models.split(",")
        if model.strip()
    ]

    selected_models = list(dict.fromkeys(selected_models))

    if not selected_models:
        return jsonify({
            "error": "Please select at least one model."
        }), 400

    invalid_models = [
        model
        for model in selected_models
        if model not in ("srcnn", "esrgan")
    ]

    if invalid_models:
        return jsonify({
            "error": (
                "Invalid model selection: "
                + ", ".join(invalid_models)
            )
        }), 400

    unavailable_models = [
        model
        for model in selected_models
        if model not in MODELS
    ]

    if unavailable_models:
        return jsonify({
            "error": "Some selected models are unavailable.",
            "unavailable": unavailable_models,
            "details": {
                model: MODEL_ERRORS.get(model, "Model not loaded.")
                for model in unavailable_models
            },
        }), 503

    try:

        original_filename = secure_filename(
            upload.filename
        )

        with Image.open(upload.stream) as opened_image:
            opened_image.load()
            original_image = opened_image.convert("RGB")

        mode = request.form.get(
            "mode",
            "lr",
        ).strip().lower()

        if mode not in ("lr", "hr"):
            return jsonify({
                "error": "Invalid image mode. Use 'lr' or 'hr'."
            }), 400

        has_reference = mode == "hr"

        # ----------------------------------------------------
        # HR REFERENCE MODE
        # ----------------------------------------------------

        if has_reference:

            hr_image = resize_hr(original_image)

            hr_width, hr_height = hr_image.size

            lr_image = hr_image.resize(
                (
                    hr_width // SCALE,
                    hr_height // SCALE,
                ),
                Image.Resampling.BICUBIC,
            )

        # ----------------------------------------------------
        # REAL LR IMAGE MODE
        # ----------------------------------------------------

        else:

            lr_image = resize_lr(original_image)
            hr_image = None

        bicubic_image = bicubic_upscale(lr_image)

        images = {
            "lr": encode_png(lr_image),
            "bicubic": encode_png(bicubic_image),
        }

        if has_reference:
            images["hr"] = encode_png(hr_image)

        metrics = {}

        if has_reference:

            metrics["bicubic"] = (
                metrics_against_reference(
                    hr_image,
                    bicubic_image,
                )
            )

        else:

            metrics["bicubic"] = None

        # ----------------------------------------------------
        # MODEL PREDICTIONS
        # ----------------------------------------------------

        for model_name in selected_models:

            prediction, inference_time = infer(
                model_name,
                lr_image,
            )

            images[model_name] = encode_png(
                prediction
            )

            if has_reference:

                metrics[model_name] = (
                    metrics_against_reference(
                        hr_image,
                        prediction,
                    )
                )

            else:

                metrics[model_name] = None

            metrics[f"{model_name}_time"] = inference_time

        # ----------------------------------------------------
        # RESPONSE NOTE
        # ----------------------------------------------------

        if has_reference:

            note = (
                "Controlled evaluation: the uploaded HR image "
                "was downscaled to create an LR input. "
                "PSNR, SSIM and MSE are calculated against "
                "the original HR reference."
            )

        else:

            note = (
                "Real LR enhancement: no original HR reference "
                "was provided. PSNR, SSIM and MSE cannot be "
                "calculated reliably for this image."
            )

        result = {
            "success": True,

            "images": images,

            "metrics": metrics,

            "has_truth": has_reference,

            "note": note,

            "filename": original_filename,

            "mode": mode,

            "scale": SCALE,

            "selected_models": selected_models,

            "created": datetime.now().isoformat(),
        }

        LAST_REPORT = result

        return jsonify(result)

    except UnidentifiedImageError:

        return jsonify({
            "error": "The uploaded file is not a valid image."
        }), 400

    except (
        OSError,
        ValueError,
        TypeError,
        tf.errors.OpError,
    ) as exc:

        return jsonify({
            "error": str(exc)
        }), 400

    except Exception as exc:

        app.logger.exception(
            "Unexpected enhancement error"
        )

        return jsonify({
            "error": f"Enhancement failed: {str(exc)}"
        }), 500


# ============================================================
# API: PDF REPORT
# ============================================================

@app.get("/api/report")
def generate_report():

    if LAST_REPORT is None:
        return jsonify({
            "error": "No enhancement report is available. Enhance an image first."
        }), 400

    try:

        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import (
            getSampleStyleSheet,
            ParagraphStyle,
        )
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle,
        )

        buffer = io.BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40,
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=22,
            spaceAfter=15,
        )

        subtitle_style = ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            alignment=TA_CENTER,
            fontSize=10,
            textColor=colors.grey,
            spaceAfter=20,
        )

        story = []

        story.append(
            Paragraph(
                "SatelliteVision",
                title_style,
            )
        )

        story.append(
            Paragraph(
                "Image Enhancement Report",
                subtitle_style,
            )
        )

        story.append(
            Paragraph(
                "<b>Generated:</b> "
                + escape(str(LAST_REPORT.get("created", "N/A"))),
                styles["Normal"],
            )
        )

        story.append(Spacer(1, 10))

        story.append(
            Paragraph(
                "<b>Input filename:</b> "
                + escape(str(LAST_REPORT.get("filename", "N/A"))),
                styles["Normal"],
            )
        )

        story.append(
            Paragraph(
                "<b>Input mode:</b> "
                + escape(str(LAST_REPORT.get("mode", "N/A")).upper()),
                styles["Normal"],
            )
        )

        story.append(
            Paragraph(
                "<b>Upscaling factor:</b> "
                + str(LAST_REPORT.get("scale", SCALE))
                + "x",
                styles["Normal"],
            )
        )

        story.append(Spacer(1, 15))

        story.append(
            Paragraph(
                "Enhancement Results",
                styles["Heading2"],
            )
        )

        metrics = LAST_REPORT.get("metrics", {})

        table_data = [
            [
                "Model",
                "PSNR (dB)",
                "SSIM",
                "MSE",
                "Time (ms)",
            ]
        ]

        model_names = [
            ("Bicubic", "bicubic"),
            ("SRCNN", "srcnn"),
            ("ESRGAN", "esrgan"),
        ]

        for display_name, key in model_names:

            model_metrics = metrics.get(key)

            if model_metrics is None:
                if key != "bicubic" and key not in LAST_REPORT.get(
                    "selected_models", []
                ):
                    continue

                model_metrics = {}

            psnr = model_metrics.get("psnr", "N/A")
            ssim_value = model_metrics.get("ssim", "N/A")
            mse = model_metrics.get("mse", "N/A")

            if key == "bicubic":
                inference_time = "N/A"
            else:
                inference_time = metrics.get(
                    f"{key}_time",
                    "N/A",
                )

            table_data.append([
                display_name,
                str(psnr),
                str(ssim_value),
                str(mse),
                str(inference_time),
            ])

        results_table = Table(
            table_data,
            colWidths=[
                1.15 * inch,
                1.05 * inch,
                0.85 * inch,
                0.85 * inch,
                1.0 * inch,
            ],
        )

        results_table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#26364A"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.lightgrey,
                ),
                (
                    "ALIGN",
                    (0, 0),
                    (-1, -1),
                    "CENTER",
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE",
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "BACKGROUND",
                    (0, 1),
                    (-1, -1),
                    colors.HexColor("#F3F6FA"),
                ),
            ])
        )

        story.append(results_table)

        story.append(Spacer(1, 20))

        story.append(
            Paragraph(
                "Evaluation Note",
                styles["Heading2"],
            )
        )

        story.append(
            Paragraph(
                escape(str(LAST_REPORT.get("note", ""))),
                styles["Normal"],
            )
        )

        story.append(Spacer(1, 15))

        story.append(
            Paragraph(
                "About the Metrics",
                styles["Heading2"],
            )
        )

        story.append(
            Paragraph(
                "<b>PSNR:</b> Measures pixel-level reconstruction "
                "quality. Higher values generally indicate better "
                "reconstruction.",
                styles["Normal"],
            )
        )

        story.append(Spacer(1, 6))

        story.append(
            Paragraph(
                "<b>SSIM:</b> Measures structural similarity "
                "between the reference and enhanced images.",
                styles["Normal"],
            )
        )

        story.append(Spacer(1, 6))

        story.append(
            Paragraph(
                "<b>MSE:</b> Measures the average squared "
                "difference between image pixels. Lower values "
                "generally indicate less pixel-level error.",
                styles["Normal"],
            )
        )

        document.build(story)

        buffer.seek(0)

        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="SatelliteVision_Enhancement_Report.pdf",
        )

    except Exception as exc:

        app.logger.exception(
            "PDF report generation failed"
        )

        return jsonify({
            "error": f"Could not generate PDF report: {str(exc)}"
        }), 500


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "File is too large. Maximum upload size is 20 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "error": "Requested resource was not found."
    }), 404


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("SatelliteVision")
    print("=" * 55)

    print(f"Device: {DEVICE}")
    print(f"SRCNN loaded: {'srcnn' in MODELS}")
    print(f"ESRGAN loaded: {'esrgan' in MODELS}")

    if MODEL_ERRORS:
        print("\nModel loading warnings:")

        for name, error in MODEL_ERRORS.items():
            print(f"  {name.upper()}: {error}")

    print("\nStarting Flask server...")
    print("Open http://127.0.0.1:5000")
    print("=" * 55)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
    )
