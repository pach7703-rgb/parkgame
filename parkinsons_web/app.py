"""Parkinson's screening game - web server (serves the game + prediction API)."""
import base64, io, os
import numpy as np, joblib
from PIL import Image
from skimage.feature import hog
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

CONFIDENCE_MIN = 0.60   # below this the model is basically guessing -> report "inconclusive"

MODELS = {t: joblib.load(os.path.join(BASE, "models", f"{t}_random_forest.joblib"))["model"]
          for t in ("spiral", "wave", "square", "triangle")}


def features(img):  # identical to training / the original pygame get_features()
    img = img.convert("L").resize((200, 200), Image.Resampling.LANCZOS)
    px = np.asarray(img, dtype=np.float32) / 255.0
    return hog(px, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys", transform_sqrt=True, feature_vector=True).reshape(1, -1)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/health")
def health():
    return "ok"


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    test = data.get("test_type")
    if test not in MODELS or "image" not in data:
        return jsonify(error="bad request"), 400
    try:
        img = Image.open(io.BytesIO(base64.b64decode(data["image"].split(",")[-1]))).convert("RGBA")
    except Exception:
        return jsonify(error="invalid image"), 400
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    x = features(img)
    m = MODELS[test]
    conf = float(m.predict_proba(x)[0].max())
    return jsonify(prediction=str(m.predict(x)[0]), confidence=conf, conclusive=conf >= CONFIDENCE_MIN)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
