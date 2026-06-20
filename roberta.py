import os
import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification

# ==============================
# DEVICE
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# BASE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================
# PATHS
# ==============================
ROBERTA_PATH = os.path.join(BASE_DIR, "model", "ROBERTA", "best_model.pt")
DISTILBERT_PATH = os.path.join(BASE_DIR, "model", "DISTILBERT", "distilbert_model")

# ==============================
# LOAD ROBERTA
# ==============================
roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
roberta_base = AutoModel.from_pretrained("roberta-base")

class RobertaArch(nn.Module):
    def __init__(self, bert):
        super(RobertaArch, self).__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 2)

    def forward(self, sent_id, mask):
        outputs = self.bert(sent_id, attention_mask=mask)
        cls_hs = outputs.last_hidden_state[:, 0, :]

        x = self.fc1(cls_hs)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

roberta_model = RobertaArch(roberta_base)

roberta_model.load_state_dict(
    torch.load(ROBERTA_PATH, map_location=device, weights_only=True)
)

roberta_model.to(device)
roberta_model.eval()

print("✅ RoBERTa loaded")

# ==============================
# LOAD DISTILBERT
# ==============================
distil_tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_PATH)
distil_model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_PATH)

distil_model.to(device)
distil_model.eval()

print("✅ DistilBERT loaded")

# ==============================
# FLASK APP
# ==============================
app = Flask(__name__)

# ==============================
# ROBERTA PREDICT
# ==============================
def predict_roberta(text):
    tokens = roberta_tokenizer(
        [text],
        max_length=256,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    tokens = {k: v.to(device) for k, v in tokens.items()}

    with torch.no_grad():
        outputs = roberta_model(
            sent_id=tokens['input_ids'],
            mask=tokens['attention_mask']
        )

    probs = torch.softmax(outputs, dim=1)
    pred = torch.argmax(probs, dim=1).item()
    conf = probs.max().item()

    label = "Fake News" if pred == 0 else "Real News"
    return label, float(conf)

# ==============================
# DISTILBERT PREDICT
# ==============================
def predict_distilbert(text):
    inputs = distil_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = distil_model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    conf, pred = torch.max(probs, dim=1)

    label = "Real News" if pred.item() == 1 else "Fake News"
    return label, float(conf.item())

# ==============================
# ENSEMBLE
# ==============================
def ensemble_predict(text):
    results = {}

    l1, c1 = predict_roberta(text)
    l2, c2 = predict_distilbert(text)

    results["roberta"] = {"prediction": l1, "confidence": round(c1, 4)}
    results["distilbert"] = {"prediction": l2, "confidence": round(c2, 4)}

    # ==========================
    # MAJORITY (2 models → tie handling)
    # ==========================
    votes = [
        1 if "Fake" in l1 else 0,
        1 if "Fake" in l2 else 0
    ]

    if votes[0] == votes[1]:
        final_vote = votes[0]
    else:
        final_vote = votes[0] if c1 > c2 else votes[1]

    final_label = "Fake News" if final_vote == 1 else "Real News"

    # ==========================
    # AVG CONFIDENCE
    # ==========================
    avg_conf = (c1 + c2) / 2

    return results, final_label, round(avg_conf, 4)

# ==============================
# ROUTE
# ==============================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({"error": "Provide 'text'"}), 400

        title = data.get("title", "")
        text = data["text"]

        full_text = title + " " + text

        results, final_label, avg_conf = ensemble_predict(full_text)

        return jsonify({
            "title": title,
            "prediction": final_label,
            "confidence": avg_conf,
            "models": results
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    app.run(debug=True, port=5003)