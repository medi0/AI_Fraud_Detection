# =============================================================================
# MODULE 3: EMAIL SPAM DETECTION
# =============================================================================
# Description : Classifies emails as Spam or Legitimate using Logistic Regression.
# Dataset     : Enron Email Dataset / SpamAssassin (Kaggle)
#               https://www.kaggle.com/datasets/balaka18/email-spam-classification-dataset-csv
# Model Used  : Logistic Regression
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import os

import scipy.sparse as sp
from sklearn.preprocessing import MinMaxScaler

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import joblib

nltk.download('stopwords',   quiet=True)
nltk.download('wordnet',     quiet=True)
nltk.download('punkt',       quiet=True)
nltk.download('punkt_tab',   quiet=True)

# ── Resolve paths relative to THIS script, not the working directory ──────────
_SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR     = os.path.join(_SCRIPT_DIR, "models")
VIZ_DIR        = os.path.join(_SCRIPT_DIR, "visualizations")
DATA_PATH      = os.path.join(_SCRIPT_DIR, "data", "emails.csv")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VIZ_DIR,    exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_email_data(filepath: str) -> pd.DataFrame:
    print("📂 Loading email dataset...")
    df = pd.read_csv(filepath, encoding='latin-1')

    # Rename label column
    df.rename(columns={'Prediction': 'label'}, inplace=True)

    # Drop the non-feature identifier column
    df.drop(columns=['Email No.'], inplace=True)

    # Reconstruct 'text' from word-frequency columns
    word_cols = [col for col in df.columns if col != 'label']

    def row_to_text(row):
        words = []
        for word in word_cols:
            count = int(row[word])
            if count > 0:
                words.extend([word] * count)
        return ' '.join(words)

    print("🔧 Reconstructing text from word-frequency columns...")
    df['text'] = df[word_cols].apply(row_to_text, axis=1)

    if df['label'].dtype == object:
        df['label'] = df['label'].map({'ham': 0, 'spam': 1, 'legitimate': 0})

    print(f"✅ Loaded {len(df):,} emails")
    print(f"\n📊 Class distribution:\n{df['label'].value_counts()}")
    print(f"⚠️  Spam percentage: {df['label'].mean()*100:.2f}%")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — ADVANCED TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

lemmatizer  = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

EMAIL_PATTERNS = [
    (r'http\S+|www\S+',           'URL'),
    (r'\S+@\S+',                  'EMAIL'),
    (r'\b\d{10,}\b',              'PHONE'),
    (r'\$[\d,]+|\d+%',            'MONEY'),
    (r'<[^>]+>',                  ''),
    (r'[^\w\s]',                  ' '),
    (r'\s+',                      ' '),
]


def clean_email(text: str) -> str:
    """
    Clean a single email with email-specific preprocessing.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    for pattern, replacement in EMAIL_PATTERNS:
        text = re.sub(pattern, replacement, text)

    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 2
    ]

    return ' '.join(tokens)


def preprocess_emails(df: pd.DataFrame) -> pd.DataFrame:
    """Apply email cleaning and feature extraction to entire dataset."""
    print("\n🔧 Preprocessing emails...")
    df = df.copy()

    sample_before = df['text'].iloc[0][:200]
    df['cleaned_text'] = df['text'].apply(clean_email)
    sample_after = df['cleaned_text'].iloc[0][:200]

    print(f"\n📝 Example preprocessing:")
    print(f"   Before : {sample_before}...")
    print(f"   After  : {sample_after}...")

    df['char_count'] = df['text'].apply(len)
    df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))

    # ── FIX: uppercase_ratio is used as extra feature in both training AND
    #         inference (app_streamlit.py), so we compute it here during training
    #         to keep them in sync.
    df['uppercase_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
    )

    print(f"\n✅ {len(df):,} emails preprocessed.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def extract_email_features(df: pd.DataFrame, max_features: int = 8000):
    """
    TF-IDF vectorization + 2 scaled extra features: uppercase_ratio, word_count.

    IMPORTANT: The Streamlit app (render_email_page) also builds these exact
    2 extra features in the same column order.  Keep them in sync:
        col 0 → uppercase_ratio
        col 1 → word_count
    """
    print(f"\n🔤 Extracting TF-IDF features (top {max_features})...")

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3
    )

    X_text = vectorizer.fit_transform(df['cleaned_text'])

    # ── FIX: scale BOTH extra features together so the scaler knows 2 columns
    scaler = MinMaxScaler()
    extra_raw    = df[['uppercase_ratio', 'word_count']].values   # shape (n, 2)
    extra_scaled = scaler.fit_transform(extra_raw)                # shape (n, 2)

    X_extra = sp.csr_matrix(extra_scaled)
    X       = sp.hstack([X_text, X_extra])
    y       = df['label']

    print(f"✅ Final feature matrix : {X.shape}")
    return X, y, vectorizer, scaler


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_logistic_regression_email(X_train, y_train):
    print("\n🤖 Training Logistic Regression for email spam...")
    lr = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    )
    lr.fit(X_train, y_train)
    print("✅ Logistic Regression trained!")
    return lr


def train_nb_email(X_train, y_train):
    print("\n🤖 Training Naive Bayes for comparison...")
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_train, y_train)
    print("✅ Naive Bayes trained!")
    return nb


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — EVALUATION & COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_email_model(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"📊 {model_name} — Email Spam Detection Results")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Spam']))

    return {'model': model_name, 'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1': f1, 'y_pred': y_pred}


def plot_email_confusion_matrix(y_test, y_pred, model_name: str, save_path: str = None):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=['Predicted Legit', 'Predicted Spam'],
                yticklabels=['Actual Legit', 'Actual Spam'])
    plt.title(f'Confusion Matrix — {model_name} (Email)', fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def compare_email_models(lr_results: dict, nb_results: dict, save_path: str = None):
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(metrics))
    width = 0.3

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#9b59b6', '#1abc9c']

    for i, (result, color) in enumerate([(lr_results, colors[0]), (nb_results, colors[1])]):
        vals = [result[m] * 100 for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=result['model'],
                      color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{v:.1f}%', ha='center', fontsize=9)

    ax.set_title('Email Spam Detection — Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax.set_ylim(0, 115)
    ax.set_ylabel('Score (%)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — PREDICT A SINGLE EMAIL
# ─────────────────────────────────────────────────────────────────────────────

def predict_email(model, vectorizer, scaler, email_text: str) -> dict:
    """
    Classify a single email.
    Extra features match training: [uppercase_ratio, word_count] (2 columns).
    """
    cleaned         = clean_email(email_text)
    x_text          = vectorizer.transform([cleaned])

    uppercase_ratio = sum(1 for c in email_text if c.isupper()) / max(len(email_text), 1)
    word_count      = len(email_text.split())

    # ── FIX: pass both features as a (1, 2) array to match scaler fitted on 2 cols
    extra_scaled = scaler.transform([[uppercase_ratio, word_count]])
    x_extra      = sp.csr_matrix(extra_scaled)

    features    = sp.hstack([x_text, x_extra])
    prediction  = model.predict(features)[0]
    spam_prob   = model.predict_proba(features)[0][1]

    risk_level = (
        "🔴 HIGH RISK — Likely Spam"     if spam_prob > 0.7 else
        "🟡 MEDIUM RISK — Uncertain"     if spam_prob > 0.4 else
        "🟢 LOW RISK — Likely Legitimate"
    )

    return {
        'prediction' : 'SPAM' if prediction == 1 else 'LEGITIMATE',
        'spam_prob'  : round(spam_prob * 100, 2),
        'risk_level' : risk_level
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print("⚠️  Email dataset not found. Creating synthetic demo data...")
        spam_emails = [
            "CONGRATULATIONS! You have won $1,000,000! Click http://claim-now.com to get your prize today!",
            "FREE Offer! Get 50% discount on all products. LIMITED TIME ONLY. Buy NOW!",
            "Your account has been compromised. Verify immediately at http://fake-bank.com",
            "URGENT: You owe taxes. Pay $500 to avoid legal action. Call 1-800-FAKE now.",
            "Hot singles in your area want to meet you! Click here for FREE access.",
        ] * 200
        legit_emails = [
            "Hi John, the project report is due on Friday. Please send it by 5pm.",
            "Team meeting scheduled for Monday at 10am in conference room B.",
            "Your order has been shipped. Expected delivery: Dec 15th.",
            "Please review the attached quarterly report and share your feedback.",
            "Reminder: dental appointment tomorrow at 2:30pm at Dr. Smith's clinic.",
        ] * 500
        labels = [1] * len(spam_emails) + [0] * len(legit_emails)
        texts  = spam_emails + legit_emails
        df = pd.DataFrame({'text': texts, 'label': labels})
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"✅ Synthetic email dataset created ({len(df)} emails)")
    else:
        df = load_email_data(DATA_PATH)

    df = preprocess_emails(df)
    X, y, vectorizer, scaler = extract_email_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    lr_model = train_logistic_regression_email(X_train, y_train)
    nb_model = train_nb_email(X_train, y_train)

    lr_results = evaluate_email_model(lr_model, X_test, y_test, "Logistic Regression")
    nb_results = evaluate_email_model(nb_model, X_test, y_test, "Naive Bayes")

    plot_email_confusion_matrix(
        y_test, lr_results['y_pred'], "Logistic Regression",
        save_path=os.path.join(VIZ_DIR, "cm_lr_email.png")
    )
    compare_email_models(
        lr_results, nb_results,
        save_path=os.path.join(VIZ_DIR, "email_model_comparison.png")
    )

    # ── FIX: save ALL three artefacts BEFORE doing test predictions ────────────
    joblib.dump(lr_model,   os.path.join(MODELS_DIR, "email_lr_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "email_vectorizer.pkl"))
    joblib.dump(scaler,     os.path.join(MODELS_DIR, "email_scaler.pkl"))
    print(f"\n✅ Models saved to: {MODELS_DIR}")

    # Test prediction
    test_email = "WINNER! You have been selected. Call now to claim your FREE prize worth $5000!"
    result = predict_email(lr_model, vectorizer, scaler, test_email)
    print(f"\n🧪 Test email prediction:")
    print(f"   Prediction : {result['prediction']}")
    print(f"   Spam Prob  : {result['spam_prob']}%")
    print(f"   Risk Level : {result['risk_level']}")

    print("\n🎉 Email Spam Detection pipeline complete!")
