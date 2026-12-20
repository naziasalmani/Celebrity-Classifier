from flask import Flask, request, jsonify, render_template
import joblib
import json
import numpy as np
import cv2
import pywt
import base64
import os
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__, template_folder="../ui")

# ── Paths ────────────────────────────────────────────────────────────────────
# BASE_DIR = .../celebrity_classifier/server/
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

MODEL_PATH  = os.path.join(MODEL_DIR, "saved_model.pkl")
DICT_PATH   = os.path.join(MODEL_DIR, "class_dictionary.json")
FACE_XML    = os.path.join(MODEL_DIR, "haarcascade_frontalface_alt2.xml")
EYE_XML     = os.path.join(MODEL_DIR, "haarcascade_eye.xml")

# ── Load model & class map ────────────────────────────────────────────────────
model      = joblib.load(MODEL_PATH)
with open(DICT_PATH) as f:
    class_dict = json.load(f)                       # {"alia_bhat": 0, ...}
reverse_class_dict = {v: k for k, v in class_dict.items()}   # {0: "alia_bhat", ...}

# ── Cascade classifiers ───────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(FACE_XML)
eye_cascade  = cv2.CascadeClassifier(EYE_XML)

# ── Pretty display names ──────────────────────────────────────────────────────
DISPLAY_NAMES = {
    "alia_bhat":   "Alia Bhatt",
    "cha_eun_woo": "Cha Eun-woo",
    "iu":          "IU",
    "ronaldo":     "Cristiano Ronaldo",
    "salman_khan": "Salman Khan",
    "sania_mirza": "Sania Mirza",
    "virat_kohli": "Virat Kohli",
}

# ── Image helpers ─────────────────────────────────────────────────────────────
def w2d(img, mode="haar", level=1):
    """Wavelet transform used during training."""
    imArray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    imArray = np.float32(imArray) / 255.0
    coeffs = pywt.wavedec2(imArray, mode, level=level)
    coeffs_H = list(coeffs)
    coeffs_H[0] *= 0
    imArray_H = pywt.waverec2(coeffs_H, mode)
    imArray_H *= 255
    return np.uint8(imArray_H)


def get_cropped_image(img_bgr):
    """Return cropped face ROI (colour) only if ≥2 eyes are detected."""
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2)
    for (x, y, w, h) in faces:
        roi_gray  = gray[y:y+h, x:x+w]
        roi_color = img_bgr[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        if len(eyes) >= 2:
            return roi_color
    return None


def prepare_feature_vector(roi_color):
    """Replicate the exact feature engineering from training."""
    scaled_raw = cv2.resize(roi_color, (32, 32))
    img_har    = w2d(roi_color, "db1", 5)
    scaled_har = cv2.resize(img_har, (32, 32))
    combined   = np.concatenate(
        (scaled_raw.reshape(32 * 32 * 3), scaled_har.reshape(32 * 32))
    )
    return combined.reshape(1, -1)


def classify_image(img_bgr):
    """
    Returns a dict with prediction results, or an error string.
    """
    roi = get_cropped_image(img_bgr)
    if roi is None:
        return None, "No face with 2 eyes detected. Please upload a clear frontal face photo."

    fv          = prepare_feature_vector(roi)
    pred_index  = model.predict(fv)[0]

    # Get probabilities if available (SVC was trained with probability=True in grid search)
    if hasattr(model, "predict_proba"):
        probs  = model.predict_proba(fv)[0]
        classes = model.classes_
        prob_map = {
            DISPLAY_NAMES.get(c, c): round(float(p) * 100, 1)
            for c, p in zip(classes, probs)
        }
    else:
        prob_map = {}

    key          = pred_index if isinstance(pred_index, str) else reverse_class_dict.get(int(pred_index), pred_index)
    display_name = DISPLAY_NAMES.get(str(key), str(key))

    return {
        "prediction": display_name,
        "probabilities": prob_map,
    }, None


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classify", methods=["POST"])
def classify():
    if "image" not in request.files and "image_b64" not in request.json if request.is_json else True:
        # handle both file upload and base64
        pass

    img_bgr = None

    # Case 1: multipart file upload
    if "image" in request.files:
        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Case 2: base64 JSON (from drag-and-drop preview)
    elif request.is_json and "image_b64" in request.json:
        b64_data = request.json["image_b64"]
        if "," in b64_data:          # strip data:image/...;base64, prefix
            b64_data = b64_data.split(",")[1]
        img_bytes = base64.b64decode(b64_data)
        file_bytes = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    else:
        return jsonify({"error": "No image provided"}), 400

    if img_bgr is None:
        return jsonify({"error": "Could not decode image. Please try a JPG or PNG file."}), 400

    result, err = classify_image(img_bgr)
    if err:
        return jsonify({"error": err}), 422

    return jsonify(result)


if __name__ == "__main__":
    print("🚀  Celebrity Classifier running → http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
