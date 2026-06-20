import os
import pickle
import numpy as np

from flask import Flask, request, jsonify

# ==============================
# BASE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================
# LOAD MODELS
# ==============================
model1 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE_", "nb_tfidf.pkl"), "rb"))
model2 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE_", "nb_count.pkl"), "rb"))
model3 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE_", "passive_aggressive.pkl"), "rb"))
model4 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE_", "best_passive_aggressive.pkl"), "rb"))
# model5 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE", "nb_tfidf.pkl"), "rb"))
# model6 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE", "nb_count.pkl"), "rb"))
model7 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE", "passive_aggressive.pkl"), "rb"))
model8 = pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE", "best_passive_aggressive.pkl"), "rb"))

print("✅ All NAIVE models loaded")

# ==============================
# FLASK APP
# ==============================
app = Flask(__name__)

# ==============================
# SAFE PREDICT FUNCTION
# ==============================
def predict_model(model, text):
    try:
        probs = model.predict_proba([text])[0]
        pred = np.argmax(probs)
        confidence = probs[pred]
    except:
        decision = model.decision_function([text])[0]
        pred = 1 if decision > 0 else 0
        confidence = 1 / (1 + np.exp(-abs(decision)))  # sigmoid

    label = "Fake News" if pred == 0 else "Real News"
    return label, float(confidence)

# ==============================
# ENSEMBLE
# ==============================
def ensemble_predict(text):
    results = {}
    pairs = []

    models = [model1, model2, model3, model4, model7, model8]

    for i, model in enumerate(models):
        label, conf = predict_model(model, text)

        results[f"model{i+1}"] = {
            "prediction": label,
            "confidence": round(conf, 4)
        }

        pairs.append((label, conf))

    # ==========================
    # CONFIDENCE WEIGHTED VOTING
    # ==========================
    fake_score = sum(c for l, c in pairs if "Fake" in l)
    real_score = sum(c for l, c in pairs if "Real" in l)

    final_label = "Fake News" if fake_score > real_score else "Real News"

    total_conf = fake_score + real_score
    final_conf = max(fake_score, real_score) / total_conf if total_conf > 0 else 0.5

    return results, final_label, round(final_conf, 4)

# ==============================
# ROUTE
# ==============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "text" not in data:
            return jsonify({"error": "Provide 'text'"}), 400

        title = data.get("title", "")
        text = data["text"]

        full_text = title + " " + text

        results, final_label, final_conf = ensemble_predict(full_text)

        return jsonify({
            "confidence": final_conf,
            "models": results,
            "prediction": final_label,
            "title": title
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    app.run(debug=False, port=5004)