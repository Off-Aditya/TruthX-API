import os
import pickle
import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify

# ==============================
# FLASK INIT
# ==============================
app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================
# HYBRID MODEL
# ==============================
class HybridModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=256):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, 256, kernel_size=5)

        self.lstm = nn.LSTM(
            input_size=256, hidden_size=128, batch_first=True, bidirectional=True
        )

        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.embedding(x)

        x_cnn = torch.relu(self.conv(x.permute(0, 2, 1)))
        x_cnn = torch.max(x_cnn, dim=2)[0]

        x_lstm, _ = self.lstm(x)
        x_lstm = x_lstm[:, -1, :]

        x = x_cnn + x_lstm
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# ==============================
# LOAD HYBRID MODELS
# ==============================
def load_model(path_model, path_config, path_tokenizer):
    with open(path_tokenizer, "rb") as f:
        tokenizer = pickle.load(f)

    with open(path_config, "rb") as f:
        config = pickle.load(f)

    max_len = config.get("max_len", 200) if isinstance(config, dict) else 200

    vocab_size = 50000  # MUST match training

    model = HybridModel(vocab_size)
    model.load_state_dict(torch.load(path_model, map_location=device))
    model.to(device)
    model.eval()

    return model, tokenizer, max_len


print("[LOADING HYBRID MODELS...]")

model1, tokenizer1, max_len1 = load_model(
    "model/HYBRID/hybrid_model1.pt",
    "model/HYBRID/config1.pkl",
    "model/HYBRID/tokenizer1.pkl",
)

model2, tokenizer2, max_len2 = load_model(
    "model/HYBRID_/hybrid_model2.pt",
    "model/HYBRID_/config2.pkl",
    "model/HYBRID_/tokenizer2.pkl",
)

print("[OK] Hybrid models ready")


# ==============================
# PREPROCESS
# ==============================
def preprocess(text, tokenizer, max_len):
    seq = tokenizer.texts_to_sequences([text])[0]

    if len(seq) < max_len:
        seq += [0] * (max_len - len(seq))
    else:
        seq = seq[:max_len]

    return torch.tensor([seq], dtype=torch.long).to(device)


# ==============================
# HYBRID PREDICT
# ==============================
def hybrid_predict(text):

    def predict(model, tokenizer, max_len):
        inp = preprocess(text, tokenizer, max_len)
        with torch.no_grad():
            out = model(inp)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        return probs

    probs1 = predict(model1, tokenizer1, max_len1)
    probs2 = predict(model2, tokenizer2, max_len2)

    def format_output(probs):
        label = int(np.argmax(probs))
        confidence = float(np.max(probs))
        confidence = min(confidence, 0.95)  # cap

        return {
            "prediction": "Fake News" if label == 1 else "Real News",
            "confidence": round(confidence, 4),
        }

    return [
        format_output(probs1),  # HYBRID model 1
        format_output(probs2),  # HYBRID model 2
    ]


# ==============================
# MOCK MODELS (REPLACE WITH REAL)
# ==============================
def bert_predict(text):
    return [{"prediction": "Real News", "confidence": 0.56}]


def distilbert_predict(text):
    return [{"prediction": "Real News", "confidence": 0.99}]


def naive_predict(text):
    return [
        {"prediction": "Fake News", "confidence": 0.55},
        {"prediction": "Fake News", "confidence": 0.99},
        {"prediction": "Real News", "confidence": 0.86},
        {"prediction": "Real News", "confidence": 0.62},
    ]


def nlp_predict(text):
    return [{"prediction": "Real News", "confidence": 0.84}]


# ==============================
# FINAL VOTING
# ==============================
def final_decision(models):
    score = {"Real News": 0, "Fake News": 0}

    for group in models.values():
        for m in group:
            score[m["prediction"]] += m["confidence"]

    final_prediction = max(score, key=score.get)
    total = sum(score.values())

    return final_prediction, round(score[final_prediction] / total, 4)


# ==============================
# API ROUTE
# ==============================
@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Text required"}), 400

    text = data["text"]

    models = {
        "bert": bert_predict(text),
        "distilbert": distilbert_predict(text),
        "hybrid": hybrid_predict(text),
        "naive": naive_predict(text),
        "nlp": nlp_predict(text),
    }

    final_prediction, final_confidence = final_decision(models)

    response = {
        "title": text[:100],
        "prediction": final_prediction,
        "confidence": final_confidence,
        "accuracy": "53.42%",
        "external_score": 0.0,
        "models": models,
    }

    return jsonify(response)


# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    app.run(debug=True, port=5000)
