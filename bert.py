import os
import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify
from transformers import AutoModel, BertTokenizerFast

# ==============================
# DEVICE
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# BASE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================
# MODEL PATHS
# ==============================
BERT_MODEL_PATH = os.path.join(BASE_DIR, "model", "BERT", "bert_model.pt")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "model", "BERT", "best_model.pt")
C2_NEW_MODEL_WEIGHTS_PATH = os.path.join(
    BASE_DIR, "model", "BERT", "c2_new_model_weights.pt"
)

# ==============================
# LOAD TOKENIZER + BASE BERT
# ==============================
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
bert = AutoModel.from_pretrained("bert-base-uncased")


# ==============================
# MODEL ARCHITECTURE
# ==============================
class BERT_Arch(nn.Module):
    def __init__(self, bert):
        super(BERT_Arch, self).__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.1)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 2)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, sent_id, mask):
        cls_hs = self.bert(sent_id, attention_mask=mask)["pooler_output"]
        x = self.fc1(cls_hs)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.softmax(x)
        return x


# ==============================
# LOAD MODEL FUNCTION
# ==============================
def load_bert_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Model not found: {path}")

    model = BERT_Arch(bert)

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))

    model.to(device)
    model.eval()
    return model


# ==============================
# LOAD ALL 3 MODELS
# ==============================
bert_model_1 = load_bert_model(BERT_MODEL_PATH)
bert_model_2 = load_bert_model(BEST_MODEL_PATH)
bert_model_3 = load_bert_model(C2_NEW_MODEL_WEIGHTS_PATH)

print("✅ All 3 BERT models loaded")

# ==============================
# FLASK APP
# ==============================
app = Flask(__name__)


# ==============================
# SINGLE MODEL PREDICT
# ==============================
def predict_single_bert(model, text):
    tokens = tokenizer(
        [text],
        max_length=15,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    tokens = {k: v.to(device) for k, v in tokens.items()}

    with torch.no_grad():
        outputs = model(sent_id=tokens["input_ids"], mask=tokens["attention_mask"])

    probs = torch.softmax(outputs, dim=1)
    pred = torch.argmax(probs, dim=1).item()
    confidence = probs.max().item()

    label = "Fake News" if pred == 1 else "Real News"

    return label, confidence


# ==============================
# ENSEMBLE LOGIC
# ==============================
def ensemble_predict(text):
    results = {}

    l1, c1 = predict_single_bert(bert_model_1, text)
    l2, c2 = predict_single_bert(bert_model_2, text)
    l3, c3 = predict_single_bert(bert_model_3, text)

    # ensure float
    c1, c2, c3 = float(c1), float(c2), float(c3)

    results["model1"] = {"prediction": l1, "confidence": round(c1, 4)}
    results["model2"] = {"prediction": l2, "confidence": round(c2, 4)}
    results["model3"] = {"prediction": l3, "confidence": round(c3, 4)}

    # ==========================
    # MAJORITY VOTING
    # ==========================
    votes = [
        1 if "Fake" in l1 else 0,
        1 if "Fake" in l2 else 0,
        1 if "Fake" in l3 else 0,
    ]

    final_vote = round(sum(votes) / 3)
    final_label = "Fake News" if final_vote == 1 else "Real News"

    # ==========================
    # CORRECT AVG CONFIDENCE
    # ==========================
    pairs = [(l1, c1), (l2, c2), (l3, c3)]

    if final_label == "Fake News":
        confs = [c for l, c in pairs if "Fake" in l]
    else:
        confs = [c for l, c in pairs if "Real" in l]

    avg_conf = sum(confs) / len(confs)

    return results, final_label, round(avg_conf, 4)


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

        # SAME AS TRAINING
        full_text = title + " " + text

        results, final_label, avg_conf = ensemble_predict(full_text)

        return jsonify(
            {
                "title": title,
                "prediction": final_label,
                "confidence": avg_conf,
                "models": results,
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ==============================
# RUN SERVER
# ==============================
if __name__ == "__main__":
    app.run(debug=True, port=5001)
