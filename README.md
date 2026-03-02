# 📩 SMS & Email Spam Classification System

A Machine Learning–based web application that detects whether a message is **Spam** or **Not Spam (Ham)** using Natural Language Processing (NLP) and TF-IDF Vectorization.

This project demonstrates a complete end-to-end Machine Learning pipeline — from data preprocessing to deployment using Streamlit.

---

## 🚀 Project Overview

Spam messages are a major problem in digital communication systems.  
This project builds an intelligent classifier that can automatically detect spam messages from SMS and Email text.

The system:

- Cleans and preprocesses raw text
- Converts text into numerical features using TF-IDF
- Trains a Multinomial Naive Bayes classifier
- Evaluates performance using classification metrics
- Deploys the trained model using Streamlit

---

## 🧠 Machine Learning Workflow

1. Data Loading (SMS + Email datasets)
2. Data Cleaning & Text Preprocessing
3. Label Encoding (Ham = 0, Spam = 1)
4. TF-IDF Feature Extraction
5. Train-Test Split
6. Model Training (Multinomial Naive Bayes)
7. Model Evaluation
8. Model Saving using Joblib
9. Deployment using Streamlit

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit
- Joblib

---

## 📂 Project Structure

SMS-Email-Spam-Classifier/
│
├── app.py                    # Streamlit web application
├── spam_model.pkl            # Trained ML model
├── vectorizer.pkl            # TF-IDF vectorizer
├── requirements.txt          # Project dependencies
├── README.md                 # Project documentation
│
├── data/
│   ├── spam_dataset.xlsx     # SMS dataset
│   └── emails.csv            # Email dataset
│
├── notebooks/
│   └── model_training.ipynb  # Model training notebook
│
└── env/                      # Virtual environment (not pushed to GitHub)
