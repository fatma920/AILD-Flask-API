from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os  # ✅ for BASE_DIR and PORT from env

# ------------------------------
# 1. Create Flask app
# ------------------------------
app = Flask(__name__)
CORS(app)  # allow frontend (Vite) to call this API

# ------------------------------
# 2. Load model / scaler / encoder
# ------------------------------

# ✅ Make sure we load from the same folder as app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "svc_aild_model.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")
encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
label_encoder = joblib.load(encoder_path)

# ------------------------------
# 3. Helper: validate and parse input
# ------------------------------
REQUIRED_FIELDS = [
    "alt",
    "gender",
    "ama",
    "inr",
    "hepb",
    "igg",
    "meld_score",
    "bmi",
    "bp_diastolic",
    "alp",
    "ggt",
    "ast",
    "albumin",
    "hepa",
    "inflammation_grade",
    "bp_systolic",
    "bilirubin",
    "age",
    "iga",
    "weight",
]


def parse_float(value, name, errors):
    """Try to parse a float from the given value; record error if invalid."""
    try:
        f = float(value)
        return f
    except (TypeError, ValueError):
        errors.append(f"Field '{name}' must be a number.")
        return None


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}

    errors = []

    # 1) Check required fields
    for field in REQUIRED_FIELDS:
        if field not in data or str(data[field]).strip() == "":
            errors.append(f"Field '{field}' is required.")

    if errors:
        return jsonify({"success": False, "errors": errors}), 400

    # 2) Extract and validate fields
    gender = str(data["gender"]).strip().lower()
    if gender not in ["male", "female"]:
        errors.append("gender must be 'male' or 'female'.")

    ama = str(data["ama"]).strip().lower()
    if ama not in ["reactive", "nonreactive"]:
        errors.append("ama must be 'reactive' or 'nonreactive'.")

    hepb = str(data["hepb"]).strip().lower()
    if hepb not in ["reactive", "nonreactive"]:
        errors.append("hepb must be 'reactive' or 'nonreactive'.")

    hepa = str(data["hepa"]).strip().lower()
    # you can adapt allowed options if needed
    if hepa not in ["not done", "reactive", "nonreactive"]:
        errors.append("hepa must be 'not done', 'reactive', or 'nonreactive'.")

    # numeric fields
    alt = parse_float(data["alt"], "alt", errors)
    inr = parse_float(data["inr"], "inr", errors)
    igg = parse_float(data["igg"], "igg", errors)
    meld_score = parse_float(data["meld_score"], "meld_score", errors)
    bmi = parse_float(data["bmi"], "bmi", errors)
    bp_diastolic = parse_float(data["bp_diastolic"], "bp_diastolic", errors)
    alp = parse_float(data["alp"], "alp", errors)
    ggt = parse_float(data["ggt"], "ggt", errors)
    ast = parse_float(data["ast"], "ast", errors)
    albumin = parse_float(data["albumin"], "albumin", errors)
    inflammation_grade = parse_float(
        data["inflammation_grade"], "inflammation_grade", errors
    )
    bp_systolic = parse_float(data["bp_systolic"], "bp_systolic", errors)
    bilirubin = parse_float(data["bilirubin"], "bilirubin", errors)
    age = parse_float(data["age"], "age", errors)
    iga = parse_float(data["iga"], "iga", errors)
    weight = parse_float(data["weight"], "weight", errors)

    if errors:
        return jsonify({"success": False, "errors": errors}), 400

    # 3) Apply SAME encoding logic you used before
    Gender_enc = 1 if gender == "male" else 0
    AMA_enc = 1 if ama == "reactive" else 0
    HepB_enc = 1 if hepb == "nonreactive" else 0
    HepA_enc = 1 if hepa == "not done" else 0

    # 4) Build model_input dict with EXACT same feature names and order
    model_input = {
        "ALT": alt,
        "AMA_enc": AMA_enc,
        "Gender_enc": Gender_enc,
        "INR (Referance Ratio: .82 - 1.05)": inr,
        "HepB_enc": HepB_enc,
        "Immunoglobulin IgG": igg,
        "MELD Score": meld_score,
        "BMI(Kg/m2)": bmi,
        "BP_Diastolic": bp_diastolic,
        "ALP": alp,
        "GGT": ggt,
        "AST": ast,
        "Albumin": albumin,
        "HepA_enc": HepA_enc,
        "Inflammation Grade": inflammation_grade,
        "BP_Systolic": bp_systolic,
        "Bilirubin": bilirubin,
        "Age (yrs)": age,
        "Immunoglobulin IgA": iga,
        "Weight (Kg)": weight,
    }

    df = pd.DataFrame([model_input])

    # 5) Scale features, predict, decode label
    scaled = scaler.transform(df)
    raw_pred = model.predict(scaled)
    pred_class = label_encoder.inverse_transform(raw_pred)[0]

    return jsonify({"success": True, "predicted_class": str(pred_class)})


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "AILD API is running"})


# ------------------------------
# 4. Run app (local + Render)
# ------------------------------
if __name__ == "__main__":
    # 🔥 THIS is "port from env"
    # On Render: Render sets PORT env variable (e.g. 10000)
    # Locally: if PORT is not set, we default to 5000
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
