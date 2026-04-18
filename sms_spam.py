# =============================================================================
# MODULE 2: SMS SPAM DETECTION
# =============================================================================
# Description : Classifies SMS messages as Spam or Ham (legitimate).
# Dataset     : SMS Spam Collection Dataset (Kaggle / UCI)
#               https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
# Model Used  : Naive Bayes (MultinomialNB)
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import joblib
import os

# Download required NLTK data (only needed once)
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)


# ── Resolve paths relative to THIS script, not the working directory ──────────
_SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR     = os.path.join(_SCRIPT_DIR, "models")
VIZ_DIR        = os.path.join(_SCRIPT_DIR, "visualizations")
DATA_PATH      = os.path.join(_SCRIPT_DIR, "data", "spam.csv")
 
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VIZ_DIR,    exist_ok=True)
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_sms_data(filepath: str) -> pd.DataFrame:
    """
    Load the SMS Spam Collection dataset.

    The CSV has 2 columns:
      - label   : 'ham' (legitimate) or 'spam'
      - message : the raw SMS text

    We convert labels to binary: ham → 0, spam → 1
    """
    print("📂 Loading SMS dataset...")

    df = pd.read_csv(r"C:\Users\Laptop\ML_Project\data\spam.csv", encoding='latin-1')

    # The original dataset sometimes has extra empty columns — drop them
    df = df.iloc[:, :2]
    df.columns = ['label', 'message']

    # Encode labels numerically
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    print(f"✅ Loaded {len(df):,} SMS messages")
    print(f"\n📊 Class distribution:\n{df['label'].value_counts()}")
    print(f"⚠️  Spam percentage: {df['label_num'].mean()*100:.2f}%")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    """
    Clean a single SMS message through these steps:

    1. Lowercase          → "FREE PRIZE" → "free prize"
    2. Remove numbers     → "win 100$" → "win $"
    3. Remove punctuation → "hello!" → "hello"
    4. Tokenize           → split into word list
    5. Remove stopwords   → remove "the", "is", "a", etc.
    6. Stem words         → "running" → "run", "prizes" → "prize"
    7. Rejoin to string   → feed into vectoriser

    WHY DO THIS?
    Raw text has noise (punctuation, numbers, common words) that doesn't
    help the model decide spam vs ham. Cleaning reduces vocabulary size
    and focuses on meaningful words like "free", "win", "urgent".
    """
    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove numbers
    text = re.sub(r'\d+', '', text)

    # Step 3: Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Step 4: Tokenize (split into words)
    tokens = word_tokenize(text)

    # Steps 5 & 6: Remove stopwords and stem
    tokens = [stemmer.stem(word) for word in tokens
              if word not in stop_words and len(word) > 2]

    # Step 7: Join back to string
    return ' '.join(tokens)


def preprocess_sms(df: pd.DataFrame) -> pd.DataFrame:
    """Apply clean_text() to every message in the dataset."""
    print("\n🔧 Preprocessing SMS messages...")
    df = df.copy()

    # Show a before/after example
    sample_original = df['message'].iloc[0]
    df['cleaned_message'] = df['message'].apply(clean_text)
    sample_cleaned = df['cleaned_message'].iloc[0]

    print(f"\n📝 Example preprocessing:")
    print(f"   Before : {sample_original}")
    print(f"   After  : {sample_cleaned}")

    # Add useful text statistics
    df['message_length']  = df['message'].apply(len)
    df['word_count']      = df['message'].apply(lambda x: len(x.split()))

    print(f"\n✅ Preprocessing complete. {len(df):,} messages cleaned.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — FEATURE EXTRACTION (TF-IDF)
# ─────────────────────────────────────────────────────────────────────────────

def extract_tfidf_features(df: pd.DataFrame, max_features: int = 5000):
    """
    Convert text into numerical features using TF-IDF Vectorization.

    WHAT IS TF-IDF?
    ─────────────────
    TF  = Term Frequency    → How often a word appears in one message
    IDF = Inverse Document Frequency → How rare the word is across all messages

    TF-IDF Score = TF × IDF

    RESULT:
    - Common words like "the" get low TF-IDF (appear everywhere → not useful).
    - Rare words like "WINNER" or "URGENT" get HIGH TF-IDF (appear in spam only).

    The vectoriser converts each message into a vector of 5000 numbers.
    These numbers are the features we feed into the ML model.

    Args:
        max_features: Keep only the top 5000 most important words.
    """
    print(f"\n🔤 Extracting TF-IDF features (top {max_features} terms)...")

    vectorizer = TfidfVectorizer(
        max_features=max_features,   # Vocabulary size
        ngram_range=(1, 2),          # Include single words AND pairs ("free prize")
        min_df=2                     # Ignore words appearing in only 1 message
    )

    X = vectorizer.fit_transform(df['cleaned_message'])
    y = df['label_num']

    print(f"✅ Feature matrix shape : {X.shape}")
    print(f"   ({X.shape[0]} messages × {X.shape[1]} features)")

    # Show top spam indicator words
    feature_names = vectorizer.get_feature_names_out()
    print(f"\n📌 Sample vocabulary: {list(feature_names[:10])}")

    return X, y, vectorizer


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_sms_distribution(df: pd.DataFrame, save_path: str = None):
    """Visualise spam vs ham counts and message length comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("SMS Spam Analysis", fontsize=16, fontweight='bold')

    colors = {'ham': '#2ecc71', 'spam': '#e74c3c'}

    # Count chart
    counts = df['label'].value_counts()
    axes[0].bar(counts.index, counts.values,
                color=[colors[l] for l in counts.index], edgecolor='black')
    axes[0].set_title("Ham vs Spam Count")
    axes[0].set_ylabel("Number of Messages")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 10, str(v), ha='center', fontweight='bold')

    # Message length distribution
    for label, color in colors.items():
        subset = df[df['label'] == label]['message_length']
        axes[1].hist(subset, bins=50, alpha=0.6, color=color, label=label)
    axes[1].set_title("Message Length Distribution")
    axes[1].set_xlabel("Character Count")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    # Word count by class
    df.boxplot(column='word_count', by='label', ax=axes[2],
               patch_artist=True)
    axes[2].set_title("Word Count by Class")
    axes[2].set_xlabel("Class")
    axes[2].set_ylabel("Word Count")
    plt.sca(axes[2])
    plt.title("Word Count by Class")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def train_naive_bayes(X_train, y_train):
    """
    Train a Multinomial Naive Bayes classifier.

    WHY NAIVE BAYES FOR TEXT?
    ─────────────────────────
    Naive Bayes is based on Bayes' Theorem:
        P(Spam | words) ∝ P(words | Spam) × P(Spam)

    It calculates the probability of a message being spam given the words in it.
    It's called "Naive" because it assumes all words are independent of each other.
    Despite this simplification, it works VERY WELL for text classification!

    Advantages:
    - Fast to train (even on millions of messages)
    - Works great with sparse TF-IDF features
    - Naturally handles multi-class problems
    """
    print("\n🤖 Training Naive Bayes classifier...")
    nb = MultinomialNB(alpha=1.0)   # alpha=1.0 is Laplace smoothing
    nb.fit(X_train, y_train)
    print("✅ Naive Bayes trained!")
    return nb


def evaluate_sms_model(model, X_test, y_test, vectorizer, save_dir: str = None):
    """Evaluate model and show top spam-indicator words."""
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"📊 Naive Bayes SMS Spam Detection — Results")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(f"\nFull Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['Predicted Ham', 'Predicted Spam'],
                yticklabels=['Actual Ham', 'Actual Spam'])
    plt.title('Confusion Matrix — Naive Bayes (SMS)', fontweight='bold')
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "cm_sms.png"), dpi=150, bbox_inches='tight')
    plt.show()

    # Top spam words
    feature_names = vectorizer.get_feature_names_out()
    log_probs = model.feature_log_prob_[1]   # Log probs for spam class
    top_indices = log_probs.argsort()[-20:][::-1]
    top_spam_words = [(feature_names[i], round(np.exp(log_probs[i]), 4))
                      for i in top_indices]

    print("\n🔥 Top 20 spam indicator words:")
    for word, prob in top_spam_words:
        bar = "█" * int(prob * 20)
        print(f"   {word:20s} {bar} ({prob:.4f})")

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'y_pred': y_pred}


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — PREDICT A SINGLE SMS
# ─────────────────────────────────────────────────────────────────────────────

def predict_sms(model, vectorizer, message: str) -> dict:
    """
    Classify a single SMS message.

    Args:
        model      : Trained Naive Bayes model
        vectorizer : Fitted TF-IDF vectoriser
        message    : Raw SMS text from user

    Returns:
        dict with prediction, confidence, and risk level
    """
    cleaned   = clean_text(message)
    features  = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]
    spam_prob  = proba[1]

    risk_level = (
        "🔴 HIGH RISK — Likely Spam"    if spam_prob > 0.7 else
        "🟡 MEDIUM RISK — Uncertain"    if spam_prob > 0.4 else
        "🟢 LOW RISK — Likely Legitimate"
    )

    return {
        'prediction' : 'SPAM' if prediction == 1 else 'HAM (Legitimate)',
        'spam_prob'  : round(spam_prob * 100, 2),
        'risk_level' : risk_level,
        'cleaned'    : cleaned
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_PATH = "../data/spam.csv"

    if not os.path.exists(DATA_PATH):
        print("⚠️  SMS dataset not found. Creating synthetic demo data...")
        spam_messages = [
            "FREE entry in 2 a weekly competition to win FA Cup Final tkts",
            "WINNER!! You have been selected to receive a $1000 award. Call now!",
            "Congratulations! You won a prize. Text WIN to 12345 to claim.",
            "Urgent! Your mobile account needs attention. Call 0800 now.",
            "You have won a Nokia 3310. To claim call 09061701461",
        ] * 100
        ham_messages = [
            "Hey, are you coming to the party tonight?",
            "Can you pick up some milk on the way home?",
            "The meeting is at 3pm tomorrow.",
            "I'll be there in 10 minutes.",
            "Happy birthday! Hope you have a great day.",
        ] * 400
        labels = ['spam'] * len(spam_messages) + ['ham'] * len(ham_messages)
        messages = spam_messages + ham_messages
        df = pd.DataFrame({'label': labels, 'message': messages})
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"✅ Synthetic SMS dataset created ({len(df)} messages)")
    else:
        df = load_sms_data(DATA_PATH)

    # Preprocess
    df = preprocess_sms(df)
    plot_sms_distribution(df, save_path="../visualizations/sms_distribution.png")


    # extra part from online
    # 1. Check your actual column names to see what's there
    print(df.columns)

# 2. Rename columns to standard names if they are 'v1' and 'v2'
    df.rename(columns={'v1': 'label', 'v2': 'text'}, inplace=True)

# 3. Create the 'label_num' column by mapping 'ham' to 0 and 'spam' to 1
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# 4. Verify it worked
    print(df.head())
#extra part ends here

    # Feature extraction
    X, y, vectorizer = extract_tfidf_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train and evaluate
    nb_model = train_naive_bayes(X_train, y_train)
    results  = evaluate_sms_model(nb_model, X_test, y_test, vectorizer,
                                  save_dir="../visualizations")

    # Save
    joblib.dump(nb_model,   "../models/sms_nb_model.pkl")
    joblib.dump(vectorizer, "../models/sms_vectorizer.pkl")

    # Test prediction
    test_msg = "Congratulations! You've won a free iPhone. Click here to claim now!"
    result = predict_sms(nb_model, vectorizer, test_msg)
    print(f"\n🧪 Test prediction:")
    print(f"   Message   : {test_msg}")
    print(f"   Prediction: {result['prediction']}")
    print(f"   Spam Prob : {result['spam_prob']}%")
    print(f"   Risk Level: {result['risk_level']}")

    print("\n🎉 SMS Spam Detection pipeline complete!")
