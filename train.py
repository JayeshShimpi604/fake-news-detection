# ================================
# Fake News Detection System
# Model Training File
# ================================

# Import Libraries
import pandas as pd
import re
import pickle
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords (only first time)
nltk.download('stopwords')

# -------------------------------
# Load Dataset
# -------------------------------

print("Loading Dataset...")

true_news = pd.read_csv("dataset/True.csv")
fake_news = pd.read_csv("dataset/Fake.csv")

# Add Labels
true_news["label"] = 1
fake_news["label"] = 0

# Merge Dataset
data = pd.concat([true_news, fake_news], ignore_index=True)

# Shuffle Dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset Loaded Successfully")
print("Total Records :", len(data))

# -------------------------------
# Text Cleaning
# -------------------------------

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def clean_text(text):

    text = str(text)

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove Special Characters
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # Convert to Lowercase
    text = text.lower()

    # Tokenization
    words = text.split()

    # Remove Stopwords + Stemming
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


print("Cleaning Text...")

data["content"] = data["title"] + " " + data["text"]
data["content"] = data["content"].apply(clean_text)

print("Text Cleaning Completed")

# -------------------------------
# Feature Extraction
# -------------------------------

print("Converting Text into TF-IDF Features...")

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(data["content"])

y = data["label"]

# -------------------------------
# Split Dataset
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------

print("Training Model...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model Training Completed")

# -------------------------------
# Prediction
# -------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy : {:.2f}%".format(accuracy * 100))

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# -------------------------------
# Save Model
# -------------------------------

pickle.dump(model, open("model/model.pkl", "wb"))

pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("\nModel Saved Successfully")

print("vectorizer.pkl Saved Successfully")

print("\nTraining Completed Successfully")