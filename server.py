
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"

# Load the trained model once when the server starts.
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)


def convert_label(prediction):
    """Convert supported dataset labels into readable results."""
    label = str(prediction).strip().upper()

    if label in {"CG", "FAKE", "FAKE REVIEW", "1"}:
        return "Fake"

    if label in {"OR", "GENUINE", "REAL", "GENUINE REVIEW", "0"}:
        return "Genuine"

    return str(prediction)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    review_text = str(data.get("review", "")).strip()

    if not review_text:
        return jsonify({"error": "Please enter a product review."}), 400

    try:
        # The saved model should be a pipeline that accepts raw review text.
        prediction = model.predict([review_text])[0]
        result = convert_label(prediction)

        return jsonify({
            "prediction": result,
            "message": (
                "The model classified this review as potentially fake."
                if result == "Fake"
                else "The model classified this review as genuine."
                if result == "Genuine"
                else "The model returned a label that needs checking."
            )
        })
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": (
                "Prediction failed. Check that best_model.joblib "
                "accepts raw review text and uses compatible preprocessing."
            )
        }), 500


@app.route("/api/metrics")
def metrics():
    if not COMPARISON_PATH.exists():
        return jsonify({
            "error": "model_comparison.csv is missing. Run train_model.py first."
        }), 404

    try:
        df = pd.read_csv(COMPARISON_PATH)
        # Convert NaN and NumPy values to JSON-compatible values.
        df = df.astype(object).where(pd.notna(df), None)
        return jsonify({"columns": list(df.columns), "rows": df.to_dict("records")})
    except Exception:
        app.logger.exception("Could not read comparison results")
        return jsonify({"error": "Could not read model_comparison.csv."}), 500


@app.route("/models/<path:filename>")
def model_image(filename):
    # Only serve files from the models directory.
    return send_from_directory(MODEL_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True)
