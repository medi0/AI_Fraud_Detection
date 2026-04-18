import os

# ── Resolve paths relative to THIS script's location ──────────────────────────
# This ensures models/visualizations are always saved to the correct place
# regardless of which directory you run the script from.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(_BASE_DIR, "models")
VIZ_DIR    = os.path.join(_BASE_DIR, "visualizations")
DATA_DIR   = os.path.join(_BASE_DIR, "data")

os.makedirs(VIZ_DIR,    exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

# =============================================================================
# MODULE 1: TRANSACTION FRAUD DETECTION
# =============================================================================
# Description : Detects fraudulent credit card transactions using ML models.
# Dataset     : Credit Card Fraud Detection (Kaggle)
#               https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Models Used : Logistic Regression, Random Forest
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — LOAD & EXPLORE DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the credit card fraud CSV dataset into a DataFrame.

    The dataset has 31 columns:
      - V1 to V28 : PCA-transformed anonymised transaction features
      - Time       : Seconds since first transaction
      - Amount     : Transaction amount in USD
      - Class      : 0 = Legitimate  |  1 = Fraudulent
    """
    print("📂 Loading dataset...")
    df = pd.read_csv(r"C:\Users\Laptop\ML_Project\data\creditcard.csv")
    print(f"✅ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\n🔍 Class distribution:\n{df['Class'].value_counts()}")
    print(f"\n⚠️  Fraud percentage: {df['Class'].mean()*100:.4f}%")
    return df


def explore_data(df: pd.DataFrame):
    """Print basic statistics to understand the dataset."""
    print("\n📊 First 5 rows:")
    print(df.head())
    print("\n📋 Data types & nulls:")
    print(df.info())
    print("\n📈 Statistical summary:")
    print(df.describe())


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_class_distribution(df: pd.DataFrame, save_path: str = None):
    """
    Plot bar chart of fraud vs non-fraud transactions.

    WHY THIS MATTERS:
    The dataset is heavily imbalanced — only ~0.17% of rows are fraud.
    This visualisation makes that imbalance obvious.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Transaction Class Distribution", fontsize=16, fontweight='bold')

    # Count plot
    counts = df['Class'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    axes[0].bar(['Legitimate (0)', 'Fraud (1)'], counts.values, color=colors, edgecolor='black')
    axes[0].set_title("Transaction Count")
    axes[0].set_ylabel("Number of Transactions")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 50, f'{v:,}', ha='center', fontweight='bold')

    # Pie chart
    axes[1].pie(counts.values, labels=['Legitimate', 'Fraud'],
                colors=colors, autopct='%1.3f%%', startangle=90,
                explode=(0, 0.1))
    axes[1].set_title("Percentage Distribution")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📸 Chart saved → {save_path}")
    plt.show()


def plot_amount_distribution(df: pd.DataFrame, save_path: str = None):
    """Compare transaction amounts for fraud vs legitimate."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fraud = df[df['Class'] == 1]['Amount']
    legit = df[df['Class'] == 0]['Amount']

    axes[0].hist(legit, bins=60, color='#2ecc71', alpha=0.7, label='Legitimate', log=True)
    axes[0].hist(fraud, bins=60, color='#e74c3c', alpha=0.7, label='Fraud', log=True)
    axes[0].set_title("Transaction Amount Distribution (Log Scale)")
    axes[0].set_xlabel("Amount (USD)")
    axes[0].set_ylabel("Count (log)")
    axes[0].legend()

    # Box plot
    df_plot = df[['Amount', 'Class']].copy()
    df_plot['Label'] = df_plot['Class'].map({0: 'Legitimate', 1: 'Fraud'})
    legit_amounts = df_plot[df_plot['Class'] == 0]['Amount']
    fraud_amounts = df_plot[df_plot['Class'] == 1]['Amount']
    axes[1].boxplot([legit_amounts, fraud_amounts], labels=['Legitimate', 'Fraud'],
                    patch_artist=True,
                    boxprops=dict(facecolor='#3498db', alpha=0.5))
    axes[1].set_title("Amount Box Plot (capped at $500)")
    axes[1].set_ylim(0, 500)
    axes[1].set_ylabel("Amount (USD)")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_data(df: pd.DataFrame):
    """
    Prepare features and labels for training.

    Steps:
    1. Scale 'Amount' and 'Time' (V1-V28 are already PCA-scaled).
    2. Drop original raw columns.
    3. Separate features (X) from label (y).
    4. Handle class imbalance via class_weight='balanced' in models.
    """
    print("\n🔧 Preprocessing data...")

    df = df.copy()

    # Scale Amount and Time so they have similar range to V1-V28
    scaler = StandardScaler()
    df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    df['scaled_time']   = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

    # Drop the raw columns we just scaled
    df.drop(['Time', 'Amount'], axis=1, inplace=True)

    # Features = everything except Class
    X = df.drop('Class', axis=1)
    y = df['Class']

    print(f"✅ Features shape : {X.shape}")
    print(f"✅ Labels shape   : {y.shape}")
    return X, y, scaler


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Split into training (80%) and testing (20%) sets.
    Stratify ensures both sets have the same fraud/legit ratio.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n📊 Train size : {len(X_train):,} | Test size : {len(X_test):,}")
    print(f"   Fraud in train : {y_train.sum()} | Fraud in test : {y_test.sum()}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression with class_weight='balanced'.

    WHY class_weight='balanced'?
    Because fraud rows are very rare. Without weighting, the model could
    predict "legitimate" for every transaction and still achieve 99.8% accuracy.
    class_weight='balanced' tells the model to penalise missing a fraud more.
    """
    print("\n🤖 Training Logistic Regression...")
    lr = LogisticRegression(
        class_weight='balanced',   # Handle imbalance
        max_iter=1000,             # Allow enough iterations to converge
        random_state=42
    )
    lr.fit(X_train, y_train)
    print("✅ Logistic Regression trained!")
    return lr


def train_random_forest(X_train, y_train):
    """
    Train Random Forest with class_weight='balanced'.

    WHY Random Forest?
    It builds many decision trees and combines their votes.
    It naturally handles non-linear patterns and is robust to outliers.
    """
    print("\n🌲 Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,          # Number of trees
        class_weight='balanced',   # Handle imbalance
        random_state=42,
        n_jobs=-1                  # Use all CPU cores
    )
    rf.fit(X_train, y_train)
    print("✅ Random Forest trained!")
    return rf


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """
    Evaluate a trained model and print all key metrics.

    METRICS EXPLAINED:
    - Accuracy  : % of all predictions that are correct
    - Precision : Of all 'fraud' predictions, how many were truly fraud?
    - Recall    : Of all actual frauds, how many did we catch?
    - F1-Score  : Balance between Precision and Recall (best for imbalanced data)

    NOTE: For fraud detection, RECALL is most important —
          missing a fraud (False Negative) is worse than a false alarm.
    """
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"📊 {model_name} — Evaluation Report")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(f"\nFull Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))

    return {'model': model_name, 'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1': f1, 'y_pred': y_pred}


def plot_confusion_matrix(y_test, y_pred, model_name: str, save_path: str = None):
    """Visualise how many fraud/legit transactions were correctly classified."""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Legit', 'Predicted Fraud'],
                yticklabels=['Actual Legit', 'Actual Fraud'],
                linewidths=0.5)
    plt.title(f'Confusion Matrix — {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    tn, fp, fn, tp = cm.ravel()
    print(f"\n📌 Confusion Matrix Breakdown ({model_name}):")
    print(f"   True Negatives  (Legit correctly identified) : {tn:,}")
    print(f"   False Positives (Legit flagged as Fraud)     : {fp:,}")
    print(f"   False Negatives (Fraud missed!)              : {fn:,}  ← minimise this")
    print(f"   True Positives  (Fraud correctly caught)     : {tp:,}")


def plot_model_comparison(results: list, save_path: str = None):
    """Bar chart comparing Logistic Regression vs Random Forest."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    labels  = [r['model'] for r in results]
    colors  = ['#3498db', '#e67e22']

    x = np.arange(len(metrics))
    width = 0.3

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (result, color) in enumerate(zip(results, colors)):
        vals = [result[m] * 100 for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=result['model'], color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{v:.1f}%', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Metric')
    ax.set_ylabel('Score (%)')
    ax.set_title('Model Comparison — Fraud Detection', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax.set_ylim(0, 115)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — SAVE / LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, path: str):
    """Persist a trained model to disk using joblib."""
    joblib.dump(model, path)
    print(f"💾 Model saved → {path}")


def load_model(path: str):
    """Load a previously saved model from disk."""
    model = joblib.load(path)
    print(f"📥 Model loaded ← {path}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — PREDICT A SINGLE TRANSACTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_transaction(model, transaction_features: np.ndarray) -> dict:
    """
    Predict whether a single transaction is fraudulent.

    Args:
        model              : Trained ML model
        transaction_features: 1D array of feature values (30 features)

    Returns:
        dict with prediction label, probability, and risk level
    """
    features = transaction_features.reshape(1, -1)
    prediction   = model.predict(features)[0]
    probability  = model.predict_proba(features)[0][1]  # Prob of being Fraud

    risk_level = (
        "🔴 HIGH"   if probability > 0.7 else
        "🟡 MEDIUM" if probability > 0.4 else
        "🟢 LOW"
    )

    return {
        'prediction' : 'FRAUD' if prediction == 1 else 'LEGITIMATE',
        'fraud_prob' : round(probability * 100, 2),
        'risk_level' : risk_level
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — Run full pipeline
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Step 1: Load data ────────────────────────────────────────────────────
    # Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    DATA_PATH = os.path.join(DATA_DIR, "creditcard.csv")

    if not os.path.exists(DATA_PATH):
        print("⚠️  Dataset not found. Using synthetic demo data...")
        # Generate small synthetic dataset for demonstration
        np.random.seed(42)
        n = 10000
        data = {f'V{i}': np.random.randn(n) for i in range(1, 29)}
        data['Time']   = np.random.randint(0, 172800, n)
        data['Amount'] = np.abs(np.random.exponential(50, n))
        data['Class']  = np.random.choice([0, 1], n, p=[0.998, 0.002])
        df = pd.DataFrame(data)
        df.to_csv(DATA_PATH, index=False)
        print("✅ Synthetic dataset created.")
    else:
        df = load_data(DATA_PATH)

    # ── Step 2: Explore & visualise ──────────────────────────────────────────
    explore_data(df)
    plot_class_distribution(df, save_path=os.path.join(VIZ_DIR, "class_distribution.png"))
    plot_amount_distribution(df, save_path=os.path.join(VIZ_DIR, "amount_distribution.png"))

    # ── Step 3: Preprocess ───────────────────────────────────────────────────
    X, y, scaler = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # ── Step 4: Train models ─────────────────────────────────────────────────
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # ── Step 5: Evaluate models ──────────────────────────────────────────────
    lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    plot_confusion_matrix(y_test, lr_results['y_pred'], "Logistic Regression",
                          save_path=os.path.join(VIZ_DIR, "cm_lr_fraud.png"))
    plot_confusion_matrix(y_test, rf_results['y_pred'], "Random Forest",
                          save_path=os.path.join(VIZ_DIR, "cm_rf_fraud.png"))
    plot_model_comparison([lr_results, rf_results],
                          save_path=os.path.join(VIZ_DIR, "model_comparison_fraud.png"))

    # ── Step 6: Save models ───────────────────────────────────────────────────
    save_model(lr_model, os.path.join(MODELS_DIR, "fraud_lr_model.pkl"))
    save_model(rf_model, os.path.join(MODELS_DIR, "fraud_rf_model.pkl"))
    joblib.dump(scaler,  os.path.join(MODELS_DIR, "fraud_scaler.pkl"))
    print(f"\n📁 Models saved to: {MODELS_DIR}")

    print("\n🎉 Transaction Fraud Detection pipeline complete!")
