import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(
    page_title="Heart Disease Prediction",  # teks di tab browser
    page_icon="❤️",                         # optional: icon di tab
    layout="wide"                           # optional: biar lebar
)

# ============================================================
# 1. LOAD SCALER, PCA, MODEL, DAN FEATURE NAMES DARI PICKLE
# ============================================================


with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('pca.pkl', 'rb') as f:
    pca = pickle.load(f)

with open('final_model_dt.pkl', 'rb') as f:
    model = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)   # list: ['age','sex','cp',...,'thal']


# ============================================================
# 2. FUNGSI PREDIKSI UNTUK DATAFRAME
# ============================================================
def predict_heart_df(df: pd.DataFrame):
    """
    df: DataFrame yang kolomnya HARUS mengandung semua feature_names.
        Bisa 1 baris (satu pasien) atau banyak baris (dari CSV).
    """
    # Susun kolom sesuai urutan feature_names
    X = df[feature_names].values

    # Scaling
    X_scaled = scaler.transform(X)

    # PCA
    X_reduced = pca.transform(X_scaled)

    # Prediksi
    preds = model.predict(X_reduced)

    # Konversi 0/1 ke teks
    labels = np.where(preds == 1, "Yes Heart Disease", "No Heart Disease")
    return labels


# ============================================================
# 3. FUNGSI UNTUK INPUT MANUAL DARI SIDEBAR
# ============================================================
def user_input_features():
    st.sidebar.header("Input Manual Fitur Pasien")

    # Range slider bisa kamu sesuaikan dari statistik dataset
    age = st.sidebar.slider('Age', 20, 90, 50)
    sex = st.sidebar.selectbox('Sex (1 = male, 0 = female)', [0, 1])
    cp = st.sidebar.slider('Chest Pain Type (cp)', 0, 3, 1)
    trestbps = st.sidebar.slider('Resting Blood Pressure (trestbps)', 80, 200, 130)
    chol = st.sidebar.slider('Serum Cholesterol (chol)', 100, 600, 250)
    fbs = st.sidebar.selectbox('Fasting Blood Sugar > 120 mg/dl (fbs)', [0, 1])
    restecg = st.sidebar.slider('Resting ECG (restecg)', 0, 2, 1)
    thalach = st.sidebar.slider('Max Heart Rate Achieved (thalach)', 70, 210, 150)
    exang = st.sidebar.selectbox('Exercise Induced Angina (exang)', [0, 1])
    oldpeak = st.sidebar.slider('Oldpeak (ST depression)', 0.0, 6.5, 1.0)
    slope = st.sidebar.slider('Slope of ST segment (slope)', 0, 2, 1)
    ca = st.sidebar.slider('Number of major vessels (ca)', 0, 4, 0)
    thal = st.sidebar.slider('Thal (0 = normal, 1 = fixed defect, 2 = reversable defect)', 0, 3, 2)

    data = {
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs,
        'restecg': restecg,
        'thalach': thalach,
        'exang': exang,
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }

    # DataFrame 1 baris
    features = pd.DataFrame(data, index=[0])
    return features


# ============================================================
# 4. FUNGSI UTAMA APP
# ============================================================
def heart_disease_app():
    st.write("""
    # Heart Disease Prediction App

    Aplikasi ini memprediksi kemungkinan **Penyakit Jantung** berdasarkan parameter klinis.

    Model menggunakan:
    - StandardScaler
    - PCA (9 komponen utama)
    - Decision Tree (hasil tuning)
    """)

    st.sidebar.header("Input Data")

    # Opsi: upload CSV atau input manual
    upload_option = st.sidebar.radio(
        "Pilih cara input data:",
        ("Input Manual", "Upload CSV")
    )

    if upload_option == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload file CSV", type=["csv"])
        if uploaded_file is not None:
            input_df = pd.read_csv(uploaded_file)
            st.subheader("Data yang di-upload:")
            st.write(input_df)

            if st.sidebar.button("Predict!"):
                labels = predict_heart_df(input_df)
                st.subheader("Hasil Prediksi:")
                result_df = input_df.copy()
                result_df["Prediction"] = labels
                st.write(result_df)
        else:
            st.info("Silakan upload file CSV terlebih dahulu.")
    else:
        # Input manual
        input_df = user_input_features()
        st.subheader("Data Input:")
        st.write(input_df)

        if st.sidebar.button("Predict!"):
            labels = predict_heart_df(input_df)
            st.subheader("Hasil Prediksi:")
            st.write(f"Prediction: **{labels[0]}**")
            
def introduction_app():
    st.title("Welcome to the Heart Disease Prediction System ❤️")

    st.write("""
    ## Apa itu Penyakit Jantung?

    **Penyakit jantung (Heart Disease)** adalah kondisi medis yang memengaruhi kemampuan jantung 
    untuk memompa darah ke seluruh tubuh. Ini merupakan salah satu penyebab kematian terbesar 
    di dunia dan seringkali berkembang secara perlahan tanpa gejala awal yang jelas.  
    Beberapa faktor risiko meliputi:

    - Tekanan darah tinggi  
    - Kadar kolesterol tinggi  
    - Diabetes  
    - Kebiasaan merokok  
    - Obesitas dan kurang olahraga  
    - Riwayat keluarga  

    Dengan menganalisis parameter klinis tertentu, kita dapat memprediksi apakah seseorang 
    berisiko mengalami penyakit jantung sehingga dapat dilakukan pencegahan lebih dini.
    """)
    
       
def about_app():
    st.title("Welcome to the Heart Disease Prediction System ❤️")
    st.write("""
    ## Tentang Aplikasi

    Aplikasi ini dirancang untuk membantu memberikan prediksi risiko penyakit jantung secara cepat 
    menggunakan model Machine Learning. Sistem ini mengolah input klinis melalui beberapa tahapan:

    ### 🔎 Fitur Utama:
    - Input manual atau upload data CSV  
    - *StandardScaler* → menormalkan data  
    - *PCA (Principal Component Analysis)* → menyederhanakan variabel tanpa kehilangan informasi penting  
    - *Decision Tree* → model prediksi yang sudah melalui proses tuning  
    
    ## Parameter yang Dibutuhkan untuk Prediksi

    Anda perlu memasukkan **13 parameter klinis** berikut:

    | Parameter | Penjelasan |
    |-----------|------------|
    | **age** | Usia pasien (tahun). Risiko meningkat pada usia > 45 (pria) dan > 55 (wanita). |
    | **sex** | Jenis kelamin (1 = pria, 0 = wanita). Pria cenderung berisiko lebih tinggi. |
    | **cp** | *Chest Pain Type* (0–3). Jenis nyeri dada, sangat penting untuk mendeteksi iskemia jantung. |
    | **trestbps** | Tekanan darah saat istirahat (mmHg). Nilai tinggi → hipertensi. |
    | **chol** | Kadar kolesterol total (mg/dl). Kolesterol tinggi meningkatkan risiko plak arteri. |
    | **fbs** | *Fasting Blood Sugar* > 120 mg/dl? (1 = ya). Terkait diabetes—faktor risiko utama. |
    | **restecg** | Hasil elektrokardiogram saat istirahat (0–2). Abnormalitas dapat indikasi masalah jantung. |
    | **thalach** | Denyut jantung maksimum yang dicapai selama uji stres. Nilai sangat rendah/tinggi → abnormal. |
    | **exang** | Nyeri dada karena olahraga (*Exercise Induced Angina*). (1 = ya). |
    | **oldpeak** | Depresi ST dibanding kondisi istirahat. Indikator iskemia miokard. |
    | **slope** | Kemiringan segmen ST setelah olahraga (0–2). |
    | **ca** | Jumlah pembuluh darah utama yang tampak ber-kalsifikasi (0–4). |
    | **thal** | Kondisi thalassemia: 0 normal, 1 fixed defect, 2 reversible defect. |

    Parameter-parameter ini mencerminkan kondisi fungsi jantung, tekanan darah, kolesterol, serta respons tubuh terhadap aktivitas fisik.
   

    ### 🛠 Cara Menggunakan:
    1. Pilih aplikasi **Heart Disease Prediction** di sidebar  
    2. Masukkan data pasien secara manual atau unggah file CSV  
    3. Klik tombol **Predict!**  
    4. Hasil prediksi akan muncul secara otomatis  

    Aplikasi ini ditujukan sebagai **alat bantu edukasi**, bukan sebagai diagnosis medis.
    Untuk keputusan klinis, tetap diperlukan konsultasi langsung dengan tenaga kesehatan profesional.
    """)

    st.info("Silakan pilih aplikasi dari menu di sebelah kiri untuk memulai.")


# ============================================================
# 5. SELECTBOX UNTUK MILIH APP
# ============================================================
def main():
    st.sidebar.title("Menu Aplikasi")

    add_selectitem = st.sidebar.selectbox(
        "Pilih aplikasi:",
        ("Introduction","Tentang Aplikasi", "Heart Disease Prediction",)
    )

    if add_selectitem == "Heart Disease Prediction":
        heart_disease_app()
    
    if add_selectitem == "Introduction":
        introduction_app()
    
    if add_selectitem == "Tentang Aplikasi":
            about_app()


if __name__ == "__main__":
    main()
