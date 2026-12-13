import streamlit as st
import joblib
import re

# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="SMS Shield - Spam Detector",
    page_icon="🛡️",
    layout="centered"
)

# -----------------------------
# Custom CSS (Responsive UI)
# -----------------------------

st.markdown("""
<style>
    /* Container width - responsive */
    .block-container {
        max-width: 760px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Responsive gradient title */
    h1 {
        text-align: center;
        background: linear-gradient(90deg, #4F46E5, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: clamp(1.8rem, 5vw, 2.4rem) !important;
        font-weight: 800 !important;
    }

    h3 {
        text-align: center;
        color: #6B7280;
        font-size: clamp(0.95rem, 3vw, 1.15rem) !important;
        font-weight: 500 !important;
    }

    /* Text area styling */
    .stTextArea textarea {
        border-radius: 12px !important;
        border: 2px solid #E5E7EB !important;
        font-size: 1rem !important;
        padding: 0.75rem !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .stTextArea textarea:focus {
        border-color: #4F46E5 !important;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.15) !important;
    }

    /* Button styling */
    .stButton > button {
        border-radius: 12px !important;
        background: linear-gradient(90deg, #4F46E5, #06B6D4) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
        border: none !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(79, 70, 229, 0.35);
    }
    .stButton > button:active {
        transform: translateY(0);
    }

    /* Result cards */
    .result-card {
        padding: 1.1rem 1.25rem;
        border-radius: 14px;
        margin-top: 0.5rem;
        text-align: center;
        animation: fadeIn 0.35s ease-in;
    }
    .result-spam {
        background: linear-gradient(135deg, #FEE2E2, #FECACA);
        border: 2px solid #EF4444;
        color: #991B1B;
    }
    .result-ham {
        background: linear-gradient(135deg, #D1FAE5, #A7F3D0);
        border: 2px solid #10B981;
        color: #065F46;
    }
    .result-title {
        font-size: clamp(1.05rem, 3vw, 1.3rem);
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .result-sub {
        font-size: clamp(0.85rem, 2.5vw, 0.95rem);
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Mobile tweaks */
    @media (max-width: 640px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Trained Models
# -----------------------------

@st.cache_resource
def load_models():
    model = joblib.load("models/spam_classifier.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer

model, tfidf = load_models()

# -----------------------------
# Text Preprocessing
# -----------------------------

def clean_message(message):
    message = message.lower()
    message = re.sub(r"[^a-zA-Z0-9\s]", "", message)
    message = re.sub(r"\s+", " ", message).strip()
    return message

# -----------------------------
# Prediction Function
# -----------------------------

def predict_message(message):
    cleaned_message = clean_message(message)
    message_vector = tfidf.transform([cleaned_message])
    prediction = model.predict(message_vector)[0]
    return prediction

# -----------------------------
# Session State
# -----------------------------

if "message_input" not in st.session_state:
    st.session_state.message_input = ""

# -----------------------------
# User Interface
# -----------------------------

st.title("🛡️ SMS Shield")
st.subheader("AI-Powered SMS Spam Detection")
st.write(
    "Enter an SMS message below to check whether it is "
    "**Spam** or a **Normal Message**."
)

st.divider()

# Message input
user_message = st.text_area(
    "Enter your SMS message:",
    key="message_input",
    placeholder="Example: Congratulations! You won a free prize...",
    height=150,
)

# Predict button
if st.button("🔍 Check Message", use_container_width=True):

    if not user_message.strip():
        st.warning("Please enter an SMS message first.")
    else:
        prediction = predict_message(user_message)
        st.divider()

        if prediction == "spam":
            st.markdown(
                """
                <div class="result-card result-spam">
                    <div class="result-title">🚨 SPAM MESSAGE DETECTED!</div>
                    <div class="result-sub">This message may be unwanted or suspicious.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="result-card result-ham">
                    <div class="result-title">✅ NORMAL MESSAGE</div>
                    <div class="result-sub">This message was classified as a normal message.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.divider()

st.caption("Powered by Machine Learning | Multinomial Naive Bayes + TF-IDF")