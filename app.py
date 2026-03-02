import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -------------------------------
# Load Saved Model & Vectorizer
# -------------------------------
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("vectorizer.pkl")

# -------------------------------
# Text Cleaning Setup
# -------------------------------
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

def predict_spam(message):
    message = clean_text(message)
    vector = tfidf.transform([message]).toarray()
    result = model.predict(vector)[0]
    return "🚨 Spam" if result == 1 else "✅ Not Spam"

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Spam Detector", page_icon="📩")

st.title("📩 SMS & Email Spam Classifier")
st.write("Enter a message below to check whether it is Spam or Not.")

user_input = st.text_area("Enter your message here:")

if st.button("Check"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        prediction = predict_spam(user_input)
        st.success(f"Prediction: {prediction}")