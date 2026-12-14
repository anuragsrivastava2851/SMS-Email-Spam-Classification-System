# 🛡️ SpamShield | Intelligent SMS & Email Spam Detection

**An End-to-End Machine Learning Application for Detecting Spam Messages Using Natural Language Processing (NLP).**

\<p align="center">   \<a href="[https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/](https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/)">     \<img src="[https://img.shields.io/badge/🚀\_Live_Demo-Visit_SpamShield-2563EB?style=for-the-badge](https://img.shields.io/badge/🚀_Live_Demo-Visit_SpamShield-2563EB?style=for-the-badge)" alt="Live Demo">   \</a>   \<img src="[https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python">   \<img src="[https://img.shields.io/badge/Machine_Learning-Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Machine_Learning-Scikit--learn-F7931E?style=for-the-badge\&logo=scikitlearn\&logoColor=white)" alt="Machine Learning">   \<img src="[https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Streamlit"> \</p>

---

## 📌 Project Overview

SpamShield is a Machine Learning-powered web application designed to identify and classify unwanted SMS and email messages as **Spam** or **Not Spam (Ham)**.

The system leverages Natural Language Processing (NLP), TF-IDF (Term Frequency-Inverse Document Frequency) vectorization, and a Multinomial Naive Bayes classification algorithm to analyze message content and generate predictions.

Built with Python and Streamlit, the application provides an interactive interface for individual message analysis and bulk classification through CSV file uploads.

**The objective is to demonstrate a complete Machine Learning lifecycle, from data preprocessing and model training to application development and cloud deployment.**

### 🌐 Live Application

**Try SpamShield:**
[https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/](https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/)

---

## ✨ Key Features

| Feature                | Description                                                                                                  |
| ---------------------- | ------------------------------------------------------------------------------------------------------------ |
| SMS Classification     | Identifies unwanted and suspicious SMS messages.                                                             |
| Email Classification   | Detects spam and legitimate email content.                                                                   |
| ML-Based Prediction    | Uses a trained Multinomial Naive Bayes classifier.                                                           |
| Spam Probability       | Displays the estimated probability of a message being spam.                                                  |
| Text Preprocessing     | Performs cleaning, stopword removal, and stemming.                                                           |
| Warning Indicators     | Highlights suspicious patterns such as links, phone numbers, monetary references, and spam-related keywords. |
| Batch Processing       | Classifies multiple messages through CSV uploads.                                                            |
| Customizable Threshold | Allows users to adjust the spam classification threshold.                                                    |
| Recent Activity        | Maintains a history of recent classification results.                                                        |
| Download Reports       | Exports classification history and CSV prediction results.                                                   |
| Interactive Dashboard  | Provides a structured and user-friendly Streamlit interface.                                                 |

---

## 🧠 Machine Learning Approach

SpamShield implements a supervised Machine Learning approach to classify messages based on patterns learned from labeled training data.

### Model Architecture

**Classification Algorithm:** Multinomial Naive Bayes

**Feature Extraction:** TF-IDF Vectorization

**Text Processing:** NLTK

### Machine Learning Pipeline

```text
              SMS & Email Datasets
                       |
                       ▼
                 Data Loading
                       |
                       ▼
                  Data Cleaning
                       |
                       ▼
               Text Preprocessing
                       |
             ┌─────────┴─────────┐
             ▼                   ▼
       Stopword Removal       Stemming
             └─────────┬─────────┘
                       |
                       ▼
               TF-IDF Vectorization
                       |
                       ▼
              Train-Test Splitting
                       |
                       ▼
             Model Training
                       |
                       ▼
          Multinomial Naive Bayes
                       |
                       ▼
               Model Evaluation
                       |
                       ▼
             Model Serialization
                 (Joblib)
                       |
                       ▼
             Streamlit Application
                       |
                       ▼
              Spam / Not Spam
```

### Workflow Explanation

1. **Data Collection:** SMS and email datasets are loaded for model development.

2. **Data Cleaning:** Unnecessary data, duplicate records, and irrelevant content are handled during preprocessing.

3. **Text Normalization:** Messages are converted into lowercase, and unwanted characters are removed.

4. **Stopword Removal:** Common English words are removed using NLTK stopwords.

5. **Stemming:** Porter Stemmer reduces words to their root forms.

6. **Feature Extraction:** TF-IDF converts processed text into numerical feature vectors.

7. **Model Training:** A Multinomial Naive Bayes classifier learns patterns from the training dataset.

8. **Model Evaluation:** Classification performance is assessed using machine learning evaluation metrics.

9. **Model Serialization:** The trained classifier and TF-IDF vectorizer are saved using Joblib.

10. **Deployment:** The trained model is integrated into a Streamlit application and deployed on Streamlit Community Cloud.

---

## 🛠️ Technology Stack

| Category                    | Technologies              |
| --------------------------- | ------------------------- |
| Programming Language        | Python                    |
| Data Manipulation           | Pandas, NumPy             |
| Machine Learning            | Scikit-learn              |
| Natural Language Processing | NLTK                      |
| Feature Extraction          | TF-IDF Vectorizer         |
| Classification Algorithm    | Multinomial Naive Bayes   |
| Model Serialization         | Joblib                    |
| Web Application Framework   | Streamlit                 |
| Development Tools           | VS Code, Jupyter Notebook |
| Version Control             | Git, GitHub               |
| Deployment Platform         | Streamlit Community Cloud |

---

## 📂 Project Structure

```text
SMS-Email-Spam-Classifier/
│
├── .vscode/
│
├── env/                         # Local virtual environment
│
├── app.py                       # Main Streamlit application
│
├── model_training.ipynb         # Model training and experimentation
│
├── spam_txt_to_csv.py           # SMS text dataset conversion script
│
├── spam_model.pkl               # Trained Machine Learning model
│
├── vectorizer.pkl               # Saved TF-IDF vectorizer
│
├── email spam.csv               # Email spam dataset
│
├── SMS Spam.txt                 # SMS spam dataset
│
├── spam_dataset.xlsx            # Spam dataset in Excel format
│
├── requirements.txt             # Project dependencies
│
└── README.md                    # Project documentation
```

---

## ⚙️ Installation & Setup

Follow these steps to run SpamShield on your local machine.

### Prerequisites

- Python 3.x
- Git
- pip

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd SMS-Email-Spam-Classifier
```

### 3. Create a Virtual Environment

```bash
python -m venv env
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
env\Scripts\activate
```

**Linux / macOS:**

```bash
source env/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will be available locally through the URL displayed in your terminal.

---

## 💻 Application Usage

### 1. Individual Message Detection

- Open the SpamShield web application.
- Navigate to the **Check a Message** section.
- Enter or paste an SMS or email message.
- Click the **Analyze Message** button.
- View the classification result and spam probability.
- Explore additional warning indicators and analysis details.

### 2. Bulk Message Classification

- Navigate to the **Check a CSV File** section.
- Upload a CSV file containing messages.
- Select the column containing the message text.
- Click **Analyze File**.
- Review the classification results.
- Download the processed results in CSV format.

**Note:** The application processes a maximum of 5,000 rows per CSV upload.

---

## ☁️ Deployment

SpamShield is deployed using **Streamlit Community Cloud**, making the application accessible through a web browser without requiring local installation.

**Deployment Platform:** Streamlit Community Cloud

**Live Application:**
[https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/](https://sms-email-spam-classification-system-enjf8hsyksuvzeuz3fuqmr.streamlit.app/)

---

## 🔮 Future Enhancements

Potential improvements to extend the capabilities of SpamShield include:

- Multilingual spam message detection.
- Experimentation with advanced classification algorithms.
- Improved model performance through hyperparameter optimization.
- Enhanced feature engineering and model evaluation.
- Integration with real-time email security systems.
- Advanced phishing URL detection.
- Expanded dataset coverage for better generalization.

---

## ⚠️ Limitations

- Currently designed for English-language messages.
- Predictions depend on the quality and coverage of the training dataset.
- Spam probability represents the model's estimated prediction, not a guarantee of correctness.
- The application should be used as an additional screening tool rather than a replacement for security verification.

---

## 👨‍💻 Author

### Anurag Srivastava

B.Tech Computer Science (Data Science)

Interested in Machine Learning, Data Science, Natural Language Processing, and Artificial Intelligence.

---

\<p align="center">

**🛡️ SpamShield**

*Making Digital Communication Safer, One Message at a Time.*

Built with Python | Machine Learning | NLP | Streamlit

\</p>
