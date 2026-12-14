# SMS Spam Detection System

An AI-powered SMS Spam Detection application built using Python and Machine Learning.

## 🚀 Live Demo

Try the application here:

[🛡️ SMS Shield – Live Demo](https://sms-spam-detection-p3eusn6aak3caah2gbgqoh.streamlit.app/)

## 📝 Project Article

I documented my learning journey and the development process of this project in a Medium article.

**Read the full article:**

[Building My Simple Machine Learning Project: An SMS Spam Detection System Using Python](https://medium.com/@chamodyaishani10/building-my-simple-machine-learning-project-an-sms-spam-detection-system-using-python-846c1c06cb76)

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

Dataset Collection – Used the SMS Spam Collection dataset.

Data Preprocessing – Converted text to lowercase, removed punctuation, normalized whitespace, and removed duplicate messages.

Feature Extraction – Converted text messages into numerical features using TF-IDF.

Train-Test Split – Split the dataset into training and testing sets using an 80:20 ratio.

Model Training – Trained a Multinomial Naive Bayes classifier.

Model Evaluation – Evaluated the model using Accuracy, Precision, Recall, F1-score, and a Confusion Matrix.

Deployment – Saved the trained model and vectorizer using Joblib and deployed the application using Streamlit Community Cloud.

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

🎯 Learning Outcomes

Through this project, I gained practical experience in:

Understanding Supervised Machine Learning.

Working with text classification problems.

Data cleaning and preprocessing.

Feature extraction using TF-IDF.

Training and evaluating classification models.

Understanding Precision, Recall, F1-score, and Accuracy.

Saving and loading ML models using Joblib.

Building interactive applications with Streamlit.

Deploying Machine Learning applications online.



