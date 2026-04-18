# =============================================================================
# STREAMLIT USER INTERFACE — AI Fraud Detection & Spam Filtering System
# =============================================================================
# Run with:  streamlit run app.py
# =============================================================================

import streamlit as st
import numpy as np
import joblib
import os
import sys
import re
import string

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Fraud & Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for a cleaner look ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1a1a2e;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.2rem;
        border-radius: 10px;
        margin: 1rem 0;
        font-size: 1.1rem;
    }
    .safe    { background-color: #d4edda; border-left: 5px solid #28a745; }
    .warning { background-color: #fff3cd; border-left: 5px solid #ffc107; }
    .danger  { background-color: #f8d7da; border-left: 5px solid #dc3545; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def risk_css_class(prob: float) -> str:
    """Return CSS class based on probability."""
    if prob > 70: return "danger"
    if prob > 40: return "warning"
    return "safe"


def risk_emoji(prob: float) -> str:
    if prob > 70: return "🔴"
    if prob > 40: return "🟡"
    return "🟢"


def risk_label(prob: float) -> str:
    if prob > 70: return "HIGH RISK"
    if prob > 40: return "MEDIUM RISK"
    return "LOW RISK"


def clean_text_simple(text: str) -> str:
    """Basic text cleaning for SMS/Email input."""
    import re, string
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import PorterStemmer
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        stop_words = set(stopwords.words('english'))
        stemmer = PorterStemmer()
    except:
        stop_words = set()
        stemmer = None

    text = text.lower()
    text = re.sub(r'http\S+|www\S+', 'URL', text)
    text = re.sub(r'\S+@\S+', 'EMAIL', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    if stemmer:
        tokens = [stemmer.stem(t) for t in tokens if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING (cached so it only loads once)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    """
    Load all three pre-trained models from disk.
    @st.cache_resource means this runs ONCE and the models stay in memory.
    Without caching, every user click would reload models from disk (slow!).
    """
    models = {}
    # Anchor to THIS file's directory so the path is correct no matter
    # which working directory Streamlit is launched from.
    _app_dir  = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(_app_dir, "models")

    files = {
        'fraud_rf':        'fraud_rf_model.pkl',
        'fraud_lr':        'fraud_lr_model.pkl',
        'fraud_scaler':    'fraud_scaler.pkl',
        'sms_nb':          'sms_nb_model.pkl',
        'sms_vec':         'sms_vectorizer.pkl',
        'email_lr':        'email_lr_model.pkl',
        'email_vec':       'email_vectorizer.pkl',
        'email_scaler':    'email_scaler.pkl',   # scaler for [uppercase_ratio, word_count]
    }

    for key, filename in files.items():
        path = os.path.join(model_dir, filename)
        if os.path.exists(path):
            models[key] = joblib.load(path)
        else:
            models[key] = None

    return models


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.image("https://img.icons8.com/color/96/000000/shield.png", width=80)
    st.sidebar.title("🛡️ Navigation")

    page = st.sidebar.radio("Choose Module:", [
        "🏠 Home",
        "💳 Transaction Fraud",
        "📱 SMS Spam",
        "📧 Email Spam",
        "📊 Model Analytics"
    ])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📚 Project Info")
    st.sidebar.info("""
    **AI Fraud Detection &
    Spam Filtering System**

    - 🎓 Mini Project — CSE
    - 🐍 Python + Scikit-learn
    - 🌐 Streamlit UI
    """)

    st.sidebar.markdown("### 🔧 Tech Stack")
    st.sidebar.code("""
Python 3.x
Pandas + NumPy
Scikit-learn
NLTK
Streamlit
Matplotlib / Seaborn
    """)

    return page


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: HOME
# ─────────────────────────────────────────────────────────────────────────────

def render_home():
    st.markdown('<div class="main-header">🛡️ AI Fraud Detection & Spam Filtering</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">"Protecting Every Transaction. Filtering Every Threat."</div>',
                unsafe_allow_html=True)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>💳</h2>
            <h3>Transaction Fraud</h3>
            <p>Detect fraudulent credit card transactions using Random Forest & Logistic Regression</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>📱</h2>
            <h3>SMS Spam</h3>
            <p>Classify SMS messages as Spam or Ham using Naive Bayes + TF-IDF</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2>📧</h2>
            <h3>Email Spam</h3>
            <p>Filter spam emails using Logistic Regression with advanced text features</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📖 How to Use")
    st.markdown("""
    1. Choose a module from the **sidebar** on the left.
    2. Enter the required details (transaction values / message text).
    3. Click **Analyse** to get a real-time prediction.
    4. View the **fraud probability**, **risk level**, and **explanation**.

    > 💡 **Tip:** Use the **Model Analytics** tab to view performance charts and metrics.
    """)

    st.markdown("---")
    st.subheader("🧠 Models Used")

    model_data = {
        "Module":         ["Transaction Fraud", "SMS Spam", "Email Spam"],
        "Algorithm":      ["Random Forest / Logistic Regression", "Naive Bayes", "Logistic Regression"],
        "Feature Method": ["PCA Features + Scaled Amount/Time", "TF-IDF (5000 terms)", "TF-IDF (8000 terms) + Custom"],
        "Dataset":        ["Credit Card Fraud (Kaggle)", "SMS Spam Collection (UCI)", "Enron/SpamAssassin (Kaggle)"],
    }
    import pandas as pd
    st.table(pd.DataFrame(model_data))


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: TRANSACTION FRAUD
# ─────────────────────────────────────────────────────────────────────────────

def render_fraud_page(models):
    st.header("💳 Transaction Fraud Detection")
    st.markdown("Enter transaction features below to check if it is **fraudulent**.")

    st.info("""
    ℹ️ **About the features:**
    - **V1–V28** are PCA-transformed features (anonymised for privacy).
    - **Amount** is the transaction amount in USD.
    - In production, you would enter real values from your payment system.
    """)

    st.subheader("⚙️ Transaction Input")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("💰 Transaction Amount ($)", min_value=0.0,
                                 max_value=50000.0, value=125.50, step=0.01)
        time_val = st.number_input("⏱️ Time (seconds since first transaction)",
                                   min_value=0.0, value=50000.0)

    st.markdown("**📊 PCA Features (V1–V28) — Slide to simulate:**")

    with st.expander("🔧 Click to adjust PCA features (defaults are average values)"):
        cols = st.columns(4)
        v_vals = []
        for i in range(1, 29):
            col_idx = (i - 1) % 4
            val = cols[col_idx].slider(f"V{i}", min_value=-10.0, max_value=10.0,
                                       value=0.0, step=0.1, key=f"v{i}")
            v_vals.append(val)

    if st.button("🔍 Analyse Transaction", type="primary", width='stretch'):
        if models.get('fraud_rf') and models.get('fraud_scaler'):
            import scipy.sparse
            scaler = models['fraud_scaler']
            scaled_amount = scaler.transform([[amount]])[0][0]
            scaled_time   = scaler.transform([[time_val]])[0][0]

            features = np.array(v_vals + [scaled_amount, scaled_time]).reshape(1, -1)
            model = models['fraud_rf']

            prediction = model.predict(features)[0]
            prob = model.predict_proba(features)[0][1] * 100

            css = risk_css_class(prob)
            emoji = risk_emoji(prob)
            label = risk_label(prob)

            st.markdown("---")
            st.subheader("🔮 Prediction Result")

            st.markdown(f"""
            <div class="result-box {css}">
                <h3>{emoji} {label}</h3>
                <p><b>Verdict:</b> {'🚨 FRAUDULENT TRANSACTION' if prediction == 1 else '✅ LEGITIMATE TRANSACTION'}</p>
                <p><b>Fraud Probability:</b> {prob:.2f}%</p>
                <p><b>Amount:</b> ${amount:.2f}</p>
            </div>
            """, unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)
            col1.metric("Fraud Probability", f"{prob:.1f}%")
            col2.metric("Risk Level", label)
            col3.metric("Decision", "BLOCK" if prediction == 1 else "ALLOW")

        else:
            st.warning("⚠️ Fraud detection models not found. Please train the models first by running `transaction_fraud.py`.")
            st.markdown("**Demo result (random):**")
            prob = np.random.uniform(0, 100)
            st.metric("Demo Fraud Probability", f"{prob:.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: SMS SPAM
# ─────────────────────────────────────────────────────────────────────────────

def render_sms_page(models):
    st.header("📱 SMS Spam Detection")
    st.markdown("Paste or type an SMS message to check if it's **spam**.")

    example_messages = {
        "Select an example...": "",
        "🔴 Spam Example 1":  "WINNER!! You have been selected to receive a $1,000 award! Call +1-800-WIN now!",
        "🔴 Spam Example 2":  "FREE entry! Text WIN to 82277 to win the latest iPhone 15 Pro. No purchase needed!",
        "🟢 Ham Example 1":   "Hey, are you free for lunch tomorrow? Let me know!",
        "🟢 Ham Example 2":   "Reminder: your dentist appointment is at 3pm on Thursday.",
    }

    selected = st.selectbox("💡 Try an example:", list(example_messages.keys()))

    sms_text = st.text_area(
        "📝 Enter SMS Message:",
        value=example_messages[selected],
        height=150,
        placeholder="Type or paste your SMS message here..."
    )

    col1, col2 = st.columns([1, 3])
    analyse_btn = col1.button("🔍 Detect Spam", type="primary", width='stretch')
    col2.markdown(f"*Characters: {len(sms_text)} | Words: {len(sms_text.split())}*")

    if analyse_btn and sms_text.strip():
        if models.get('sms_nb') and models.get('sms_vec'):
            cleaned  = clean_text_simple(sms_text)
            vec      = models['sms_vec']
            features = vec.transform([cleaned])
            model    = models['sms_nb']

            prediction = model.predict(features)[0]
            prob = model.predict_proba(features)[0][1] * 100

            css   = risk_css_class(prob)
            emoji = risk_emoji(prob)
            label = risk_label(prob)

            st.markdown("---")
            st.subheader("🔮 Analysis Result")

            st.markdown(f"""
            <div class="result-box {css}">
                <h3>{emoji} {label}</h3>
                <p><b>Verdict:</b> {'🚨 SPAM MESSAGE' if prediction == 1 else '✅ LEGITIMATE MESSAGE (Ham)'}</p>
                <p><b>Spam Probability:</b> {prob:.2f}%</p>
                <p><b>Model:</b> Naive Bayes + TF-IDF</p>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("🔬 View Preprocessing"):
                st.write(f"**Original:** {sms_text}")
                st.write(f"**Cleaned:**  {cleaned}")

        else:
            st.warning("⚠️ SMS models not found. Run `sms_spam.py` first.")
            # Demo
            prob = 85.0 if any(w in sms_text.lower() for w in ['win', 'free', 'prize', 'urgent']) else 12.0
            st.metric("Demo Spam Probability", f"{prob:.1f}%")

    elif analyse_btn:
        st.warning("Please enter an SMS message to analyse.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: EMAIL SPAM
# ─────────────────────────────────────────────────────────────────────────────

def render_email_page(models):
    st.header("📧 Email Spam Detection")
    st.markdown("Paste an email (subject + body) to check if it's **spam**.")

    example_emails = {
        "Select an example...": "",
        "🔴 Spam Email": """CONGRATULATIONS! You've been selected as our LUCKY WINNER!
You have won $500,000 in our international lottery.
To claim your prize, call us at 1-800-555-WIN or click here: http://win-now.scam
This offer expires in 24 HOURS. ACT NOW!""",
        "🟢 Legitimate Email": """Hi Sarah,
Just a quick reminder that we have a team meeting tomorrow at 10am in Conference Room A.
Please bring your Q3 progress report. Let me know if you have any questions.
Best regards,
Michael""",
    }

    selected = st.selectbox("💡 Try an example:", list(example_emails.keys()))

    email_text = st.text_area(
        "📝 Enter Email Content (Subject + Body):",
        value=example_emails[selected],
        height=200,
        placeholder="Paste your email content here..."
    )

    # Email metadata
    with st.expander("📋 Optional Email Metadata"):
        col1, col2 = st.columns(2)
        sender    = col1.text_input("From:", placeholder="sender@example.com")
        subject   = col2.text_input("Subject:", placeholder="Email subject line")
        if subject:
            email_text = subject + "\n\n" + email_text

    analyse_btn = st.button("🔍 Detect Spam", type="primary", width='stretch')

    if analyse_btn and email_text.strip():
        if models.get('email_lr') and models.get('email_vec') and models.get('email_scaler'):
            import scipy.sparse as sp

            cleaned = clean_text_simple(email_text)
            vec     = models['email_vec']
            x_text  = vec.transform([cleaned])

            uppercase_ratio = sum(1 for c in email_text if c.isupper()) / max(len(email_text), 1)
            word_count      = len(email_text.split())

            # Scale both extra features using the same scaler fitted during training.
            # Column order MUST match training: [uppercase_ratio, word_count]
            scaler_email = models['email_scaler']
            extra_scaled = scaler_email.transform([[uppercase_ratio, word_count]])
            x_extra      = sp.csr_matrix(extra_scaled)
            features     = sp.hstack([x_text, x_extra])

            model      = models['email_lr']
            prediction = model.predict(features)[0]
            prob       = model.predict_proba(features)[0][1] * 100

            css   = risk_css_class(prob)
            emoji = risk_emoji(prob)
            label = risk_label(prob)

            st.markdown("---")
            st.subheader("🔮 Analysis Result")

            st.markdown(f"""
            <div class="result-box {css}">
                <h3>{emoji} {label}</h3>
                <p><b>Verdict:</b> {'🚨 SPAM EMAIL' if prediction == 1 else '✅ LEGITIMATE EMAIL'}</p>
                <p><b>Spam Probability:</b> {prob:.2f}%</p>
                <p><b>Uppercase Ratio:</b> {uppercase_ratio*100:.1f}% (high = suspicious)</p>
                <p><b>Word Count:</b> {word_count}</p>
            </div>
            """, unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)
            col1.metric("Spam Probability", f"{prob:.1f}%")
            col2.metric("Risk Level", label)
            col3.metric("Action", "BLOCK & REPORT" if prediction == 1 else "DELIVER")

        else:
            st.warning("⚠️ Email models not found. Run `email_spam.py` first to train and save the models.")
            prob = 88.0 if any(w in email_text.lower() for w in ['winner', 'free', 'claim', 'urgent', 'congratulations']) else 8.0
            st.metric("Demo Spam Probability", f"{prob:.1f}%")

    elif analyse_btn:
        st.warning("Please enter email content to analyse.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5: MODEL ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────

def render_analytics_page():
    st.header("📊 Model Analytics & Performance")
    st.markdown("Visual breakdown of model performance across all three modules.")

    import pandas as pd
    import matplotlib.pyplot as plt

    # Performance data (update after real training)
    perf_data = {
        'Module':    ['Fraud LR', 'Fraud RF', 'SMS NB', 'Email LR'],
        'Accuracy':  [97.5, 99.6, 98.2, 97.8],
        'Precision': [93.1, 96.3, 97.5, 96.9],
        'Recall':    [88.4, 92.1, 94.2, 95.3],
        'F1-Score':  [90.7, 94.1, 95.8, 96.1],
    }
    df_perf = pd.DataFrame(perf_data)

    st.subheader("📋 Performance Summary Table")
    st.dataframe(df_perf.set_index('Module').style.highlight_max(axis=0, color='#d4edda'), width='stretch')

    st.markdown("---")
    st.subheader("📈 Performance Charts")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    metrics  = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x        = np.arange(len(metrics))
    width    = 0.2
    colors   = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']

    for i, (_, row) in enumerate(df_perf.iterrows()):
        vals = [row[m] for m in metrics]
        axes[0].bar(x + i * width, vals, width, label=row['Module'],
                    color=colors[i], alpha=0.85)

    axes[0].set_title("All Models — Metric Comparison", fontweight='bold')
    axes[0].set_xticks(x + width * 1.5)
    axes[0].set_xticklabels(metrics)
    axes[0].set_ylim(80, 105)
    axes[0].set_ylabel("Score (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis='y', alpha=0.3)

    # Radar-style bar for best model
    best_model = df_perf.loc[df_perf['F1-Score'].idxmax()]
    axes[1].bar(metrics, [best_model[m] for m in metrics],
                color=['#3498db', '#e74c3c', '#2ecc71', '#9b59b6'], alpha=0.8)
    axes[1].set_title(f"Best Model: {best_model['Module']}", fontweight='bold')
    axes[1].set_ylim(80, 105)
    axes[1].set_ylabel("Score (%)")
    for i, m in enumerate(metrics):
        axes[1].text(i, best_model[m] + 0.2, f"{best_model[m]:.1f}%",
                     ha='center', fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("📁 Saved Visualisations")
    _app_dir = os.path.dirname(os.path.abspath(__file__))
    viz_dir  = os.path.join(_app_dir, "visualizations")
    if os.path.exists(viz_dir):
        images = [f for f in os.listdir(viz_dir) if f.endswith('.png')]
        if images:
            cols = st.columns(2)
            for idx, img_file in enumerate(images):
                cols[idx % 2].image(os.path.join(viz_dir, img_file),
                                    caption=img_file.replace('_', ' ').replace('.png', ''),
                                    width='stretch')
        else:
            st.info("📌 Run the module scripts to generate and save visualisation charts.")
    else:
        st.info("📌 Visualisations will appear here after running the training scripts.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    models = load_models()
    page   = render_sidebar()

    if   page == "🏠 Home":                render_home()
    elif page == "💳 Transaction Fraud":   render_fraud_page(models)
    elif page == "📱 SMS Spam":            render_sms_page(models)
    elif page == "📧 Email Spam":          render_email_page(models)
    elif page == "📊 Model Analytics":     render_analytics_page()

    # Footer
    st.markdown("---")
    st.markdown(
        "<center>🛡️ <b>AI Fraud Detection & Spam Filtering System</b> | "
        "Built with Python + Scikit-learn + Streamlit | "
        "Mini Project — CSE</center>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
