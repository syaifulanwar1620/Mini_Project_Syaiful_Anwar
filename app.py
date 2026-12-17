import streamlit as st
import pandas as pd
import joblib

# ===================== KONFIGURASI HALAMAN =====================
st.set_page_config(
    page_title="Prediksi Customer Churn - Telco",
    page_icon="📉",
    layout="centered"
)

# ===================== LOAD MODEL =====================
@st.cache_resource
def load_model():
    return joblib.load("model_terbaik.pkl")

model = load_model()

# ===================== HEADER =====================
st.title("📉 Prediksi Customer Churn - Telco")
st.markdown(
    "Aplikasi ini memprediksi apakah seorang pelanggan berisiko **churn** "
    "(berhenti berlangganan) berdasarkan profil dan riwayat layanannya. "
    "Model: **Decision Tree** hasil tuning (CRISP-DM Mini Project)."
)
st.divider()

# ===================== FORM INPUT =====================
st.subheader("Masukkan Data Pelanggan")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen_label = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.number_input("Tenure (bulan berlangganan)", min_value=0, max_value=100, value=12, step=1)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "No phone service", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "No internet service", "Yes"])
    online_backup = st.selectbox("Online Backup", ["No", "No internet service", "Yes"])

with col2:
    device_protection = st.selectbox("Device Protection", ["No", "No internet service", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No", "No internet service", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "No internet service", "Yes"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]
    )
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0, step=1.0)

senior_citizen = 1 if senior_citizen_label == "Yes" else 0

st.divider()

# ===================== PREDIKSI =====================
if st.button("🔍 Prediksi Churn", use_container_width=True):

    # Susun input persis sesuai kolom & urutan fitur yang diharapkan pipeline
    input_df = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]  # probabilitas kelas Churn=1

    st.subheader("Hasil Prediksi")

    if pred == 1:
        st.error(f"⚠️ **Berisiko Tinggi Churn** — Probabilitas: {proba*100:.2f}%")
        st.markdown("**Rekomendasi tindakan retensi:**")
        st.markdown(
            "- Hubungi pelanggan untuk menawarkan diskon atau promo loyalitas\n"
            "- Tawarkan migrasi ke kontrak jangka panjang (1 atau 2 tahun) dengan insentif\n"
            "- Evaluasi kepuasan terhadap layanan internet/tambahan yang dipakai\n"
            "- Prioritaskan pelanggan dengan tenure rendah dan kontrak bulanan untuk program retensi"
        )
    else:
        st.success(f"✅ **Aman / Stay** — Probabilitas Churn: {proba*100:.2f}%")
        st.markdown(
            "Pelanggan ini diprediksi akan tetap bertahan. "
            "Tetap pertahankan kualitas layanan untuk menjaga loyalitas."
        )

    with st.expander("Lihat detail input yang dikirim ke model"):
        st.dataframe(input_df.T.rename(columns={0: "Nilai"}))

st.divider()
st.caption("Model: Decision Tree (criterion=entropy, max_depth=3) — Mini Project End-to-End ML, CRISP-DM.")