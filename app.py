from flask import Flask, render_template, request
import pickle
import sqlite3
from datetime import datetime
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ============================================
# Download Stopwords
# ============================================

nltk.download("stopwords")

# ============================================
# Flask App
# ============================================

app = Flask(__name__)

# ============================================
# Initialize SQLite Database
# ============================================

def init_db():

    conn = sqlite3.connect("database.db")

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        news TEXT,

        result TEXT,

        confidence REAL,

        created_at TEXT

    )
    """)

    conn.commit()

    conn.close()


# ============================================
# Load ML Model
# ============================================

model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

init_db()

# ============================================
# NLP Setup
# ============================================

stemmer = PorterStemmer()

stop_words = set(stopwords.words("english"))

# ============================================
# Clean Text
# ============================================

def clean_text(text):

    text = str(text)

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"[^a-zA-Z]", " ", text)

    text = text.lower()

    words = text.split()

    words = [

        stemmer.stem(word)

        for word in words

        if word not in stop_words

    ]

    return " ".join(words)


# ============================================
# Dashboard
# ============================================

@app.route("/")
def home():

    return render_template(

        "index.html",

        prediction=None,

        confidence=None,

        color=None,

        icon=None

    )


# ============================================
# Prediction
# ============================================

@app.route("/predict", methods=["POST"])

def predict():

    news = request.form.get("news")

    if not news:

        return render_template(

            "index.html",

            prediction="Please Enter News.",

            confidence=0

        )

    cleaned = clean_text(news)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)

    confidence = round(max(probability[0]) * 100, 2)

    if prediction == 0:

        result = "FAKE NEWS"

        color = "#ef4444"

        icon = "❌"

    else:

        result = "REAL NEWS"

        color = "#22c55e"

        icon = "✅"

    # ====================================
    # Save Prediction
    # ====================================

    conn = sqlite3.connect("database.db")

    cursor = conn.cursor()

    cursor.execute("""

    INSERT INTO predictions

    (news,result,confidence,created_at)

    VALUES(?,?,?,?)

    """,

    (

        news,

        result,

        confidence,

        datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    )

    )

    conn.commit()

    conn.close()

    return render_template(

        "index.html",

        prediction=result,

        confidence=confidence,

        color=color,

        icon=icon

    )


# ============================================
# History Page
# ============================================

@app.route("/history")

def history():

    conn = sqlite3.connect("database.db")

    cursor = conn.cursor()

    cursor.execute("""

    SELECT

    news,

    result,

    confidence,

    created_at

    FROM predictions

    ORDER BY id DESC

    """)

    data = cursor.fetchall()

    conn.close()

    return render_template(

        "history.html",

        data=data

    )
# ============================================
# Statistics Page
# ============================================

@app.route("/statistics")
def statistics():

    conn = sqlite3.connect("database.db")

    cursor = conn.cursor()

    # Total Predictions
    cursor.execute("SELECT COUNT(*) FROM predictions")
    total_predictions = cursor.fetchone()[0]

    # Real News Count
    cursor.execute("SELECT COUNT(*) FROM predictions WHERE result='REAL NEWS'")
    real_news = cursor.fetchone()[0]

    # Fake News Count
    cursor.execute("SELECT COUNT(*) FROM predictions WHERE result='FAKE NEWS'")
    fake_news = cursor.fetchone()[0]

    conn.close()

    return render_template(

        "statistics.html",

        total_predictions=total_predictions,

        real_news=real_news,

        fake_news=fake_news

    )


# ============================================
# AI Model Page
# ============================================

@app.route("/model")
def model_page():

    return render_template("model.html")


# ============================================
# Developer Page
# ============================================

@app.route("/developer")
def developer():

    return render_template("developer.html")


# ============================================
# Run Application
# ============================================

if __name__ == "__main__":

    app.run(debug=True)
    