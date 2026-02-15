import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import pandas as pd
import plotly.express as px
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------- CONFIG ----------------
PROJECT_TITLE = "Behavioral Malware Classification System"

st.set_page_config(
    page_title=PROJECT_TITLE,
    layout="wide",
    page_icon="🛡️"
)

# ---------------- SESSION ----------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# ==========================================================
# LOGIN PAGE
# ==========================================================
if not st.session_state.authenticated:

    st.markdown("""
    <style>
    .login-card {
        padding: 40px;
        border-radius: 15px;
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(10px);
        box-shadow: 0px 0px 25px rgba(0, 140, 255, 0.2);
    }
    .login-title {
        font-size: 26px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 8px;
    }
    .login-subtitle {
        font-size: 14px;
        text-align: center;
        color: gray;
        margin-bottom: 25px;
    }
    div.stButton > button {
        width: 100%;
        height: 45px;
        font-weight: 600;
        border-radius: 8px;
        background-color: #1f4e79;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

    # Center using columns (safe method)
    left, center, right = st.columns([1, 2, 1])

    with center:
        st.markdown('<div class="login-card">', unsafe_allow_html=True)

        st.markdown('<div class="login-title">🛡️ Malware Detection Portal</div>', unsafe_allow_html=True)
        st.markdown('<div class="login-subtitle">Secure CNN-BiLSTM Behavioral Analysis</div>', unsafe_allow_html=True)

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        login_btn = st.button("🔐 Secure Login")

        if login_btn:
            if username == "admin" and password == "admin123":
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Invalid credentials.")

        st.markdown('</div>', unsafe_allow_html=True)


# ==========================================================
# MAIN APPLICATION
# ==========================================================
else:

    # ---------------- LOAD MODEL ----------------
    @st.cache_resource
    def load_assets():
        model = tf.keras.models.load_model("models/malware_model.h5")
        with open("models/tokenizer.pickle", "rb") as f:
            tokenizer = pickle.load(f)
        with open("models/label_encoder.pickle", "rb") as f:
            le = pickle.load(f)
        return model, tokenizer, le

    model, tokenizer, le = load_assets()

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("System Control")
        if st.button("Logout"):
            st.session_state.authenticated = False
            st.rerun()

        st.divider()
        st.write("**Model Information**")
        st.write("Architecture: CNN + BiLSTM")
        st.write("Classes: 8 Malware Families")
        st.write("Accuracy: 96.5%")

    # ---------------- MAIN DASHBOARD ----------------
    st.markdown("## 🛡️ Malware Detection Result")

    seq_input = st.text_area(
        "Paste API Execution Trace:",
        height=200,
        placeholder="ldrloaddll ldrgetprocedureaddress ntopenkey ..."
    )

    if st.button("Analyze Malware") and seq_input:

        with st.spinner("Analyzing Behavioral Pattern..."):

            # -------- PREPROCESSING --------
            raw_tokens = seq_input.split()

            compressed = [raw_tokens[0]]
            for i in range(1, len(raw_tokens)):
                if raw_tokens[i] != raw_tokens[i - 1]:
                    compressed.append(raw_tokens[i])

            seq = tokenizer.texts_to_sequences([" ".join(compressed)])
            padded = pad_sequences(seq, maxlen=500, padding="post")

            # -------- PREDICTION --------
            preds = model.predict(padded)[0]

            max_index = np.argmax(preds)
            max_family = le.inverse_transform([max_index])[0]
            max_prob = float(preds[max_index])

            st.divider()

            # -------- CONFIDENCE LOGIC --------
            if max_prob >= 0.70:
                st.error("🚨 HIGH CONFIDENCE MALWARE DETECTED")
            elif max_prob >= 0.40:
                st.warning("⚠️ MODERATE CONFIDENCE MALWARE DETECTED")
            else:
                st.info("🔎 LOW CONFIDENCE – Further Analysis Recommended")

            st.markdown("### 🧠 Detected Malware Family")

            st.metric(
                label="Malware Type",
                value=max_family,
                delta=f"{max_prob*100:.2f}% Confidence"
            )

            st.progress(max_prob)

            st.divider()

            # -------- GRAPH --------
            prob_df = pd.DataFrame({
                "Malware Family": le.classes_,
                "Probability (%)": preds * 100
            })

            fig = px.bar(
                prob_df,
                x="Malware Family",
                y="Probability (%)",
                template="plotly_dark"
            )

            fig.update_traces(
                marker_color=[
                    "red" if fam == max_family else "#1f77b4"
                    for fam in prob_df["Malware Family"]
                ]
            )

            fig.update_layout(
                yaxis_title="Confidence (%)",
                xaxis_title="Malware Family"
            )

            st.plotly_chart(fig, use_container_width=True)
