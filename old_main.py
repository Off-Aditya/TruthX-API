import os
import pickle
import json
import uuid
import requests
import re
import nltk
import numpy as np
import pandas as pd
import traceback
from flask import Flask, request, jsonify
from urllib.parse import quote
from dotenv import load_dotenv
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

load_dotenv()

try:
    nltk.download('stopwords', quiet=True)
except Exception as e:
    print(f"NLTK Download Warning: {e}")


app = Flask(__name__)

MODEL_PATH = os.path.join('model', 'NLP', 'model2.pkl')
VECTORIZER_PATH = os.path.join('model', 'NLP', 'tfidfvect2.pkl')
API_KEYS_FILE = 'api_keys.json'

try:
    model = pickle.load(open(MODEL_PATH, 'rb'))
    vectorizer = pickle.load(open(VECTORIZER_PATH, 'rb'))
    print("Model and Vectorizer loaded successfully.")
except Exception as e:
    print(f"Error loading model or vectorizer: {e}")
    model = None
    vectorizer = None

ps = PorterStemmer()
try:
    all_stopwords = stopwords.words('english')
except:
    all_stopwords = []
    print("Warning: Could not load NLTK stopwords. Using empty list.")

NEWSDATA_KEY = os.getenv('NEWSDATA_API_KEY')
NEWSAPI_KEY = os.getenv('NEWSAPI_API_KEY')
GNEWS_KEY = os.getenv('GNEWS_API_KEY')
MEDIASTACK_KEY = os.getenv('MEDIASTACK_API_KEY')



def load_truthx_api_keys():
    """Load API keys from JSON file for existing users."""
    if os.path.exists(API_KEYS_FILE):
        with open(API_KEYS_FILE, 'r') as f:
            try:
                return json.load(f)
            except:
                return {}
    return {}

def save_truthx_api_keys(keys):
    """Save API keys to JSON file for persistence."""
    try:
        with open(API_KEYS_FILE, 'w') as f:
            json.dump(keys, f)
    except Exception as e:
        print(f"Error saving API keys: {e}")

# Initialize API keys from file
truthx_api_keys = load_truthx_api_keys()

def verify_api_key(api_key):
    """Check if the provided API key is valid and authorized."""
    return api_key in truthx_api_keys

def preprocess_text(text):
    """Clean, normalize, and prepare text for the ML model with stemming and stopword removal."""
    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower()
    review = review.split()
    review = [ps.stem(word) for word in review if word not in all_stopwords]
    review = ' '.join(review)
    return review

def check_external_news(query):
    """Cross-verify news by checking if it appears in major news APIs."""
    if not query:
        return 0.0
        
    sources_found = 0
    total_sources = 4
    
    encoded_query = quote(query)

    try:
        url = f"https://newsdata.io/api/1/news?apikey={NEWSDATA_KEY}&q={encoded_query}"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200 and resp.json().get('totalResults', 0) > 0:
            sources_found += 1
    except:
        pass

    try:
        url = f"https://newsapi.org/v2/everything?apiKey={NEWSAPI_KEY}&q={encoded_query}&pageSize=1"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200 and resp.json().get('totalResults', 0) > 0:
            sources_found += 1
    except:
        pass

    try:
        url = f"https://gnews.io/api/v4/search?token={GNEWS_KEY}&q={encoded_query}&max=1"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200 and resp.json().get('totalArticles', 0) > 0:
            sources_found += 1
    except:
        pass

    try:
        url = f"http://api.mediastack.com/v1/news?access_key={MEDIASTACK_KEY}&keywords={encoded_query}&limit=1"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200 and resp.json().get('pagination', {}).get('total', 0) > 0:
            sources_found += 1
    except:
        pass

    return sources_found / total_sources


@app.route('/generate_key', methods=['POST'])
def generate_key():
    """Generate a new API key for user authentication and store it persistently."""
    user_id = request.json.get('user_id', 'anonymous') if (request.json and isinstance(request.json, dict)) else 'anonymous'
    new_key = str(uuid.uuid4())
    truthx_api_keys[new_key] = user_id
    save_truthx_api_keys(truthx_api_keys)
    return jsonify({
        "status": "success",
        "api_key": new_key,
        "message": "Store this key safely. You'll need it for the /verify endpoint."
    })

@app.route('/verify', methods=['POST'])
def verify_news():
    """Verify news authenticity using NLP model and external news source validation."""
    try:
        api_key = request.headers.get('X-API-KEY')
        if not verify_api_key(api_key):
            return jsonify({"error": "Invalid or missing API key. Use /generate_key to get one."}), 401

        data = request.get_json(silent=True)
        if not data or 'text' not in data:
            return jsonify({"error": "Please provide 'text' in the request body"}), 400

        news_text = data['text']
        news_title = data.get('title', news_text[:100])

        if not model or not vectorizer:
            return jsonify({"error": "Model not loaded"}), 500

        preprocessed_text = preprocess_text(news_text)
        transformed_text = vectorizer.transform([preprocessed_text])
        
        prediction = model.predict(transformed_text)[0]
        
        decision_score = model.decision_function(transformed_text)[0]
        nlp_confidence = 1 / (1 + np.exp(-abs(decision_score)))

        external_score = check_external_news(news_title)

        base_acc = nlp_confidence * 100
        
        if prediction == 1:
            final_acc = (base_acc * 0.6) + (external_score * 100 * 0.4)
            result = "True News"
        else:
            if external_score > 0:
                final_acc = base_acc * (1 - external_score)
            else:
                final_acc = base_acc
            result = "False News"

        accuracy = round(final_acc, 2)
        if accuracy > 100: accuracy = 100.0
        if accuracy < 0: accuracy = 0.0

        return jsonify({
            "news": news_title,
            "prediction": result,
            "accuracy": f"{accuracy}%",
            "external_score":external_score,
        })
    except Exception as e:
        print(f"Verification error: {e}")
        traceback.print_exc()
        return jsonify({"error": "An unexpected error occurred during verification", "details": str(e)}), 500

@app.route('/', methods=['GET'])
def index():
    """Display API documentation and available endpoints."""
    return jsonify({
        "message": "Welcome to TruthXAPI",
        "endpoints": {
            "/generate_key": "POST - returns a new API key",
            "/verify": "POST - verifies news truthfulness (requires X-API-KEY header)"
        }
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
