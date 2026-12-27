
from flask import Flask, render_template, request, jsonify
import joblib
import re

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        news = data.get("news", "").strip()

        if len(news) < 30:
            return jsonify({
                "error": "Please enter at least 30 characters."
            }), 400

        cleaned_news = clean_text(news)

        features = vectorizer.transform([cleaned_news])

        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]

        return jsonify({
            "prediction": (
                "Real News" if prediction == 1 else "Fake News"
            ),
            "fake_score": round(float(probabilities[0] * 100), 2),
            "real_score": round(float(probabilities[1] * 100), 2)
        })

    except Exception:
        return jsonify({
            "error": "Unable to analyze this news. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
