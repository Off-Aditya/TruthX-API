import os
import pickle
import numpy as np
import torch
import torch.nn as nn

from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BertTokenizerFast,
)

# ==============================
# FORCE CPU (avoid CUDA issue)
# ==============================
device = torch.device("cpu")

# ==============================
# BASE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================================================
# ================== HYBRID MODELS ========================
# =========================================================
HYBRID_PATHS = [
    os.path.join(BASE_DIR, "model", "HYBRID", "hybrid_model.h5"),
    os.path.join(BASE_DIR, "model", "HYBRID_", "hybrid_model.h5"),
]

TOKENIZER_PATH = os.path.join(BASE_DIR, "model", "HYBRID_", "tokenizer.pkl")

with open(TOKENIZER_PATH, "rb") as f:
    hybrid_tokenizer = pickle.load(f)

hybrid_models = []
for path in HYBRID_PATHS:
    if os.path.exists(path):
        hybrid_models.append(load_model(path))

MAX_LEN = 200


def predict_hybrid(text):
    results = []
    for model in hybrid_models:
        seq = hybrid_tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=MAX_LEN)

        prob = float(model.predict(padded, verbose=0)[0][0])
        label = "Real News" if prob > 0.5 else "Fake News"

        results.append((label, prob))

    return results


# =========================================================
# ================== NAIVE MODELS =========================
# =========================================================
naive_models = [
    pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE_", "nb_tfidf.pkl"), "rb")),
    pickle.load(open(os.path.join(BASE_DIR, "model", "NAIVE_", "nb_count.pkl"), "rb")),
    pickle.load(
        open(os.path.join(BASE_DIR, "model", "NAIVE_", "passive_aggressive.pkl"), "rb")
    ),
    pickle.load(
        open(
            os.path.join(BASE_DIR, "model", "NAIVE_", "best_passive_aggressive.pkl"),
            "rb",
        )
    ),
]


def predict_naive(text):
    results = []

    for model in naive_models:
        try:
            probs = model.predict_proba([text])[0]
            pred = np.argmax(probs)
            conf = probs[pred]
        except:
            decision = model.decision_function([text])[0]
            pred = 1 if decision > 0 else 0
            conf = 1 / (1 + np.exp(-abs(decision)))

        label = "Fake News" if pred == 0 else "Real News"
        results.append((label, float(conf)))

    return results


# =========================================================
# ================== BERT MODELS ==========================
# =========================================================
bert_tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
bert_base = AutoModel.from_pretrained("bert-base-uncased").to(device)


class BERT_Arch(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 2)

    def forward(self, sent_id, mask):
        x = self.bert(sent_id, attention_mask=mask)["pooler_output"]
        x = self.fc1(x)
        x = self.fc2(x)
        return x


def load_bert(path):
    model = BERT_Arch(bert_base)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model


bert_models = [
    load_bert(os.path.join(BASE_DIR, "model", "BERT", "bert_model.pt")),
    load_bert(os.path.join(BASE_DIR, "model", "BERT", "best_model.pt")),
    load_bert(os.path.join(BASE_DIR, "model", "BERT", "c2_new_model_weights.pt")),
]


def predict_bert(text):
    results = []

    tokens = bert_tokenizer(
        [text],
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    tokens = {k: v.to(device) for k, v in tokens.items()}

    for model in bert_models:
        with torch.no_grad():
            outputs = model(tokens["input_ids"], tokens["attention_mask"])

        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        conf = probs.max().item()

        label = "Fake News" if pred == 1 else "Real News"
        results.append((label, float(conf)))

    return results


# =========================================================
# ================== ROBERTA ==============================
# =========================================================
roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
roberta_model = AutoModel.from_pretrained("roberta-base").to(device)
roberta_model.eval()


def predict_roberta(text):
    tokens = roberta_tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=256
    )

    tokens = {k: v.to(device) for k, v in tokens.items()}

    with torch.no_grad():
        outputs = roberta_model(**tokens)

    cls = outputs.last_hidden_state[:, 0, :]
    conf = float(torch.sigmoid(cls.mean()).item())

    label = "Fake News" if conf > 0.5 else "Real News"
    return [(label, conf)]


# =========================================================
# ================== DISTILBERT ===========================
# =========================================================
distil_tokenizer = AutoTokenizer.from_pretrained(
    os.path.join(BASE_DIR, "model", "DISTILBERT", "distilbert_model")
)

distil_model = AutoModelForSequenceClassification.from_pretrained(
    os.path.join(BASE_DIR, "model", "DISTILBERT", "distilbert_model")
).to(device)

distil_model.eval()


def predict_distil(text):
    inputs = distil_tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=256
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = distil_model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    conf, pred = torch.max(probs, dim=1)

    label = "Real News" if pred.item() == 1 else "Fake News"
    return [(label, float(conf.item()))]


# =========================================================
# ================== FINAL ENSEMBLE =======================
# =========================================================
def final_ensemble(all_results):
    fake_score = sum(c for l, c in all_results if "Fake" in l)
    real_score = sum(c for l, c in all_results if "Real" in l)

    final_label = "Fake News" if fake_score > real_score else "Real News"
    total = fake_score + real_score
    confidence = max(fake_score, real_score) / total if total > 0 else 0.5

    return final_label, round(confidence, 4)


# =========================================================
# ================== FORMAT OUTPUT ========================
# =========================================================
def format_models(results):
    formatted = {}

    for group, preds in results.items():
        formatted[group] = [
            {"prediction": label, "confidence": round(conf, 4)} for label, conf in preds
        ]

    return formatted


# =========================================================
# ================== FLASK ================================
# =========================================================
app = Flask(__name__)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "text" not in data:
            return jsonify({"error": "Provide 'text'"}), 400

        title = data.get("title", "")
        text = data["text"]

        full_text = title + " " + text

        results = {}
        all_results = []

        # HYBRID
        h = predict_hybrid(full_text)
        results["hybrid"] = h
        all_results += h

        # NAIVE
        n = predict_naive(full_text)
        results["naive"] = n
        all_results += n

        # BERT
        b = predict_bert(full_text)
        results["bert"] = b
        all_results += b

        # ROBERTA
        r = predict_roberta(full_text)
        results["roberta"] = r
        all_results += r

        # DISTILBERT
        d = predict_distil(full_text)
        results["distilbert"] = d
        all_results += d

        final_label, final_conf = final_ensemble(all_results)

        formatted_models = format_models(results)

        return jsonify(
            {
                "title": title,
                "prediction": final_label,
                "confidence": final_conf,
                "models": formatted_models,
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ==============================
# RUN SERVER
# ==============================
if __name__ == "__main__":
    app.run(port=5000, debug=True)
