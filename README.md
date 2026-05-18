# Data-Science-Engagement-TikTok
Automated Decision Support System for TikTok Engagement Analysis using Data Science and Machine Learning

# 📱 Automated Decision Support System (ADSS) - TikTok Engagement & Product Classification

Proyek ini merupakan implementasi Tugas Akhir / Skripsi yang berfokus pada rancang bangun **Automated Decision Support System (ADSS)** atau Sistem Pendukung Keputusan Otomatis. Sistem ini dirancang untuk mendeteksi, mengklasifikasikan tingkat *engagement* konten, serta memetakan kategori produk unggulan pada platform TikTok menggunakan pendekatan *Data Science* (Studi Kasus: Dataset Konten Digital Fashion Brand X).

Aplikasi web dikembangkan menggunakan framework **Streamlit** untuk membantu *content creator*, *social media specialist*, maupun tim pemasaran dalam mengambil keputusan yang objektif, berbasis data, dan *real-time* sebelum mengunggah materi konten kreatif mereka ke TikTok.

---

## 🚀 Fitur Utama Aplikasi (Streamlit ADSS)

1. **📊 Interactive Analytics Dashboard**
   * Visualisasi tren data historis performa media sosial secara interaktif menggunakan Plotly.
   * Analisis waktu unggah terbaik (*top posting hours*) berdasarkan akumulasi interaksi tertinggi.
   * Pemetaan tren kata kunci (*caption* dan *hashtag*) untuk mengidentifikasi klaster produk yang paling diminati audiens.

2. **🔮 Simulator Posting (Predictor Model)**
   * Mengintegrasikan model machine learning **Random Forest Regressor** secara langsung.
   * Pengguna dapat mensimulasikan teks *caption* serta pilihan jam unggah konten.
   * Sistem akan memprediksi estimasi nilai *Engagement Rate* (ER) secara otomatis dan mengeluarkan rekomendasi keputusan akhir:
     * ✅ **LAYAK UNTUK DIUNGGAH** (Jika prediksi ER berada di atas rata-rata performa historis).
     * ⚠️ **REVISI CAPTION ATAU JADWAL** (Jika prediksi ER di bawah rata-rata, menandakan konten perlu optimasi kata kunci atau jam posting).

3. **🔢 Engagement Calculator**
   * Alat hitung praktis mandiri untuk mengklasifikasikan level interaksi konten (Rendah, Sedang, Tinggi) berdasarkan data riil jumlah *views, likes, shares,* dan *saves* menggunakan rumus pembobotan metrik sosial yang terstandarisasi.



## 🛠️ Teknologi dan Library yang Digunakan

* **Bahasa Pemrograman**: Python 3.x
* **Web Framework**: Streamlit (dioptimalkan dengan Custom Minimalist CSS UI)
* **Pemodelan Machine Learning**: Scikit-Learn
* **Pengolahan & Manipulasi Data**: Pandas, NumPy
* **Visualisasi Data Interaktif**: Plotly Express, Plotly Graph Objects
* **Analisis Teks**: TfidfVectorizer (untuk ekstraksi fitur teks pada caption/hashtag)

---

## 💻 Cara Menjalankan Aplikasi Secara Lokal

1. **Clone Repositori**
   ```bash
   git clone [https://github.com/username-kamu/nama-repo-kamu.git](https://github.com/username-kamu/nama-repo-kamu.git)
   cd nama-repo-kamu
