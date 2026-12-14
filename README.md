# SpamShield – SMS & Email Spam Classification

A Machine Learning web application that classifies SMS and email messages as **Spam** or **Not Spam** using Natural Language Processing (NLP), TF-IDF Vectorization, and Multinomial Naive Bayes.

**Live Demo:** [SpamShield – Try the Application](https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/)

## Overview

SpamShield is an end-to-end Machine Learning project designed to identify unwanted and potentially fraudulent messages.

The application processes message content, extracts meaningful text features, and uses a trained classification model to predict whether a message is spam or legitimate.

Built with Python and Streamlit, it supports individual message classification as well as bulk analysis through CSV uploads.

## Features

- SMS and email spam classification.
- Spam probability prediction.
- Text preprocessing using NLTK.
- TF-IDF feature extraction.
- Suspicious message indicators.
- CSV-based batch classification (up to 5,000 rows).
- Customizable classification threshold.
- Recent prediction history.
- Downloadable classification results.

## Machine Learning Workflow

1. Data collection and cleaning.
2. Text preprocessing and normalization.
3. Stopword removal using NLTK.
4. Stemming using Porter Stemmer.
5. Feature extraction using TF-IDF.
6. Model training using Multinomial Naive Bayes.
7. Model evaluation.
8. Model serialization using Joblib.
9. Deployment using Streamlit Community Cloud.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | NLTK |
| Feature Extraction | TF-IDF |
| Classification | Multinomial Naive Bayes |
| Model Serialization | Joblib |
| Web Framework | Streamlit |
| Development Tools | VS Code, Jupyter Notebook |
| Deployment | Streamlit Community Cloud |

## Project Structure

```text
SMS-Email-Spam-Classifier/
│
├── app.py
├── model_training.ipynb
├── spam_txt_to_csv.py
│
├── spam_model.pkl
├── vectorizer.pkl
│
├── email spam.csv
├── SMS Spam.txt
├── spam_dataset.xlsx
│
├── requirements.txt
└── README.md
```

## Installation & Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd SMS-Email-Spam-Classifier
```

**3. Create and activate a virtual environment**

```bash
python -m venv env
```

Windows:

```bash
env\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
streamlit run app.py
```

## Application

The application provides two classification options:

- **Single Message:** Enter an SMS or email and receive an instant classification with spam probability and warning indicators.
- **CSV Upload:** Upload a CSV file, select the message column, classify multiple messages, and download the results.

## Deployment

Deployed using Streamlit Community Cloud.

**Live Application:** [SpamShield](https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/)

## Author

**Anurag Srivastava**

B.Tech – Computer Science (Data Science)

---

*Built with Python, Machine Learning, NLP, and Streamlit.*
