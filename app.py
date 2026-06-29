import pandas as pd
import streamlit as st
import joblib
import os
import sqlite3
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


MODEL_FILE = "spam_model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"
DATA_FILE = "spam.csv"
DATABASE_FILE = "spam_history.db"


# ---------------- DATABASE PART ----------------

def create_database():
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT NOT NULL,
            result TEXT NOT NULL,
            predicted_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_to_database(message, result):
    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO prediction_history (message, result, predicted_at)
        VALUES (?, ?, ?)
    """, (message, result, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

    connection.commit()
    connection.close()


def get_prediction_history():
    connection = sqlite3.connect(DATABASE_FILE)

    data = pd.read_sql_query(
        "SELECT id, message, result, predicted_at FROM prediction_history ORDER BY id DESC",
        connection
    )

    connection.close()
    return data


# ---------------- MACHINE LEARNING PART ----------------

def train_model():
    data = pd.read_csv(DATA_FILE)

    data = data[["label", "message"]]
    data = data.dropna()
    data["message"] = data["message"].astype(str)

    data["label_num"] = data["label"].map({"ham": 0, "spam": 1})
    data = data.dropna(subset=["label_num"])

    X = data["message"]
    y = data["label_num"].astype(int)

    vectorizer = CountVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)

    return model, vectorizer, accuracy


def load_model():
    if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
        model = joblib.load(MODEL_FILE)
        vectorizer = joblib.load(VECTORIZER_FILE)
        return model, vectorizer
    else:
        model, vectorizer, accuracy = train_model()
        return model, vectorizer


def predict_message(message, model, vectorizer):
    input_vector = vectorizer.transform([message])
    prediction = model.predict(input_vector)[0]

    if prediction == 1:
        return "Spam Message"
    else:
        return "Not Spam Message"


# ---------------- STREAMLIT FRONTEND ----------------

st.set_page_config(page_title="Email Spam Detection System", page_icon="📧")

create_database()

st.title("📧 Email Spam Detection System")
st.write("This system uses NLP and Machine Learning to detect whether a message is Spam or Not Spam.")

model, vectorizer = load_model()

st.subheader("Enter Email or Message")

user_input = st.text_area("Type your message here:")

if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        result = predict_message(user_input, model, vectorizer)
        save_to_database(user_input, result)

        if result == "Spam Message":
            st.error("Result: Spam Message")
        else:
            st.success("Result: Not Spam Message")

st.subheader("Prediction History from Database")

history = get_prediction_history()

if history.empty:
    st.info("No prediction history available yet.")
else:
    st.dataframe(history)

st.sidebar.title("Project Information")
st.sidebar.write("Topic: Email Spam Detection System")
st.sidebar.write("Frontend: Streamlit")
st.sidebar.write("Backend: Python")
st.sidebar.write("Database: SQLite")
st.sidebar.write("Dataset: CSV File")
st.sidebar.write("NLP Method: CountVectorizer")
st.sidebar.write("Algorithm: Naive Bayes")