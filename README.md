# SMS Spam Detection System

An AI-powered SMS Spam Detection application built using Python and Machine Learning.

## Project Overview

This project classifies SMS messages into two categories:

- Spam
- Ham (Normal Message)

Users can enter an SMS message through a web interface and receive a prediction from the trained Machine Learning model.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
- Joblib

## Machine Learning Workflow

1. Dataset Collection
2. Data Preprocessing
3. Exploratory Data Analysis
4. Train-Test Split
5. TF-IDF Feature Extraction
6. Multinomial Naive Bayes Training
7. Model Evaluation
8. Custom SMS Prediction

## Model Performance

Balanced Multinomial Naive Bayes Model:

| Metric | Score |
|---|---:|
| Accuracy | 97.08% |
| Spam Precision | 93.64% |
| Spam Recall | 81.75% |
| Spam F1-score | 87.29% |

*Evaluation results are based on the project's held-out test dataset.*

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```text
sms-spam-detection/
├── app.py
├── models/
├── notebooks/
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

SMS Spam Collection Dataset – UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/228/sms+spam+collection


