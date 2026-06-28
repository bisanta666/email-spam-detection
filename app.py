import pandas as pd
import streamlit as st
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


MODEL_FILE = "spam_model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"
DATA_FILE = "spam.csv"


def train_model():
    data = pd.read_csv(DATA_FILE)

    # Keep only needed columns
    data = data[["label", "message"]]

    # Remove blank rows
    data = data.dropna()

    # Convert message column to string
    data["message"] = data["message"].astype(str)

    # Convert labels
    data["label_num"] = data["label"].map({"ham": 0, "spam": 1})

    # Remove rows where label is wrong or blank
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
    # Always train fresh so CSV changes work
    model, vectorizer, accuracy = train_model()
    return model, vectorizer


st.set_page_config(page_title="Email Spam Detection System", page_icon="📧")

st.title("📧 Email Spam Detection System")
st.write("This system uses NLP and Machine Learning to detect whether a message is Spam or Not Spam.")

model, vectorizer = load_model()

st.subheader("Enter Email or Message")

user_input = st.text_area("Type your message here:")

if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]

        if prediction == 1:
            st.error("Result: Spam Message")
        else:
            st.success("Result: Not Spam Message")

st.sidebar.title("Project Information")
st.sidebar.write("Topic: Email Spam Detection System")
st.sidebar.write("Technology: Python, NLP, Machine Learning")
st.sidebar.write("Algorithm: Naive Bayes")
st.sidebar.write("Frontend: Streamlit")