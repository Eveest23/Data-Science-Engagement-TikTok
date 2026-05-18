import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
import os

#UI STYLE (PALETTE: 343434, 8E8B82, E9DCBE, FFFFFF)

st.set_page_config(page_title="ADSS TikTok Analytics", layout="wide")

# Custom CSS Minimalist
st.markdown(f"""
<style>
    /* Background utama putih bersih */
    .stApp {{ 
        background-color: #FFFFFF; 
        color: #343434; 
        font-family: 'Inter', sans-serif;
    }}

    /* Card Metric yang Clean */
    div[data-testid="metric-container"] {{
        background-color: #FDFCFB;
        border: 1px solid #E9DCBE;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }}

    /* Styling tulisan Label Metric */
    div[data-testid="stMetricLabel"] {{
        color: #8E8B82 !important;
        font-weight: 500;
    }}

    /* Header & Sidebar */
    [data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
    
    /* Styling Tabs Minimalist */
    .stTabs [data-baseweb="tab-list"] {{ 
        gap: 10px; 
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: #FFFFFF; 
        border: 1px solid #E9DCBE;
        border-radius: 5px; 
        padding: 8px 25px; 
        color: #8E8B82;
        font-weight: 500;
        transition: all 0.3s ease;
    }}
    .stTabs [aria-selected="true"] {{ 
        background-color: #343434 !important; 
        color: #E9DCBE !important; 
        border: 1px solid #343434 !important;
    }}

    /* Button & Inputs */
    .stButton>button {{
        background-color: #343434;
        color: #E9DCBE;
        border-radius: 5px;
        border: none;
        width: 100%;
    }}
    
    h1, h2, h3 {{ color: #343434; font-weight: 700; letter-spacing: -0.5px; }}
</style>
""", unsafe_allow_html=True)

CHART_COLORS = ['#343434', '#8E8B82', '#E9DCBE']

# ==========================================
# 2. DATA ENGINE
# ==========================================
def load_data(file, brand_name):
    df = pd.read_csv(file)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    df['brand_label'] = brand_name
    if 'hour' not in df.columns:
        df['hour'] = 0
    return df

# ==========================================
# 3. HEADER SECTION WITH LOGO
# ==========================================
col_logo, col_title = st.columns([0.07, 0.93])

with col_logo:
    # Pastikan file logo ada di folder yang sama
    if os.path.exists("tiktoklogo.png"):
        st.image("tiktoklogo.png", width=70)
    else:
        st.write("🎵") # Fallback jika gambar tidak ada

with col_title:
    st.title("TikTok Automated Decision Support System")

st.markdown(f"Halo! uplaod data CSV ")

# Area Upload
with st.expander("📂 Konfigurasi Sumber Data (CSV)", expanded=True):
    c1, c2, c3 = st.columns(3)
    f1 = c1.file_uploader("Data Erigo", type="csv")
    f2 = c2.file_uploader("Data Aerostreet", type="csv")
    f3 = c3.file_uploader("Data Broguy", type="csv")

if not f1:
    st.info("Silakan unggah dataset terlebih dahulu untuk mengaktifkan dashboard.")
    st.stop()

# Penggabungan Data
data_list = []
if f1: data_list.append(load_data(f1, "Erigo"))
if f2: data_list.append(load_data(f2, "Aerostreet"))
if f3: data_list.append(load_data(f3, "Broguy"))
df_final = pd.concat(data_list, ignore_index=True)

# ==========================================
# 4. DASHBOARD TABS
# ==========================================
tab_trend, tab_prod, tab_adss = st.tabs(["📈 TREN PERFORMA", "🏆 ANALISIS PRODUK", "🤖 ADSS SYSTEM"])

# --- TAB 1: TREN & KLASIFIKASI ---
with tab_trend:
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("Fluktuasi Engagement Harian")
        trend_df = df_final.groupby(['date', 'brand_label'])['engagementRate'].mean().reset_index().sort_values('date')
        
        fig_trend = px.line(trend_df, x='date', y='engagementRate', color='brand_label',
                            markers=True, line_shape='spline',
                            color_discrete_sequence=CHART_COLORS)
        fig_trend.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=True, gridcolor='#F5F5F5', title="Periode"),
            yaxis=dict(showgrid=True, gridcolor='#F5F5F5', title="ER (%)"),
            hovermode="x unified"
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        
    with col_right:
        st.subheader("Porsi Level Engagement")
        level_col = 'engagementLevel' if 'engagementLevel' in df_final.columns else 'level'
        fig_pie = px.pie(df_final, names=level_col, 
                         color_discrete_sequence=CHART_COLORS)
        fig_pie.update_layout(showlegend=True, paper_bgcolor='rgba(0,0,0,0)', margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")
    st.subheader("Golden Hours (Waktu Posting Terbaik)")
    best_hours = df_final.groupby('hour')['engagementRate'].mean().nlargest(3)
    cols = st.columns(3)
    for i, (hr, val) in enumerate(best_hours.items()):
        cols[i].metric(f"Rekomendasi {i+1}", f"Pukul {hr}:00", f"Avg ER: {val:.2f}%")

# --- TAB 2: ANALISIS PRODUK ---
with tab_prod:
    st.subheader("Data Performa Konten Tertinggi")
    st.dataframe(df_final.nlargest(10, 'engagementRate')[['brand_label', 'caption', 'engagementRate', 'engagementLevel']], use_container_width=True)
    
    st.markdown("---")
    cp1, cp2 = st.columns(2)
    with cp1:
        st.subheader("Kategori Produk Paling Berpengaruh")
        prod_df = df_final.groupby('produk')['engagementRate'].mean().nlargest(10).reset_index().sort_values('engagementRate')
        fig_prod = px.bar(prod_df, x='engagementRate', y='produk', orientation='h',
                          color_discrete_sequence=['#343434'])
        fig_prod.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                               xaxis_title="Average Engagement Rate")
        st.plotly_chart(fig_prod, use_container_width=True)
        
    with cp2:
        st.subheader("Benchmarking Antar Akun")
        brand_comp = df_final.groupby('brand_label')['engagementRate'].mean().reset_index()
        fig_brand = px.bar(brand_comp, x='brand_label', y='engagementRate', 
                           color='brand_label', color_discrete_sequence=CHART_COLORS)
        fig_brand.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_brand, use_container_width=True)

# --- TAB 3: ADSS SYSTEM (MACHINE LEARNING) ---
with tab_adss:
    st.subheader("Automated Decision Support System Engine")
    
    # Preprocessing & Model Training
    df_ml = df_final.dropna(subset=['caption'])
    vectorizer = TfidfVectorizer(max_features=100)
    X_text = vectorizer.fit_transform(df_ml['caption'].str.lower())
    X_hour = df_ml[['hour']].values
    
    # Inisialisasi Model Random Forest sesuai Bab 4
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    model_rf.fit(hstack([X_text, X_hour]), df_ml['engagementRate'])

    cs1, cs2 = st.columns(2)
    with cs1:
        st.markdown("### 🔮 Content Predictor")
        st.caption("Gunakan alat ini untuk menguji rencana konten Anda sebelum dipublikasikan.")
        with st.form("sim_form"):
            in_cap = st.text_input("Draf Caption Konten", placeholder="Masukkan caption di sini...")
            in_hr = st.slider("Rencana Jam Posting", 0, 23, 19)
            submit = st.form_submit_button("Jalankan Prediksi Sistem")
            
            if submit:
                vec_in = vectorizer.transform([in_cap.lower()])
                pred = model_rf.predict(hstack([vec_in, [[in_hr]]]))[0]
                
                st.write(f"Estimasi Engagement Rate: **{pred:.2f}%**")
                if pred > df_final['engagementRate'].mean():
                    st.success("✅ KEPUTUSAN ADSS: LAYAK UNTUK DIUNGGAH")
                else:
                    st.warning("⚠️ KEPUTUSAN ADSS: REVISI CAPTION ATAU JADWAL")
                    
    with cs2:
        st.markdown("### 🔢 Engagement Calculator")
        st.caption("Hitung secara manual level engagement berdasarkan data views dan interaksi.")
        with st.form("calc_form"):
            v = st.number_input("Views", min_value=1, value=1000)
            l = st.number_input("Likes", min_value=0, value=100)
            s = st.number_input("Shares", min_value=0, value=10)
            sv = st.number_input("Save", min_value=0, value=20)
            calc_btn = st.form_submit_button("Hitung Klasifikasi")
            
            if calc_btn:
                # Rumus sesuai variabel yang ditetapkan
                res_er = (((l*3) + (s*2) + sv) / v) * 100
                q1, q2 = df_final['engagementRate'].quantile([0.33, 0.66])
                lvl = "Rendah" if res_er <= q1 else ("Sedang" if res_er <= q2 else "Tinggi")
                
                st.metric("Hasil Hitung ER", f"{res_er:.2f}%")
                st.info(f"Kategori Konten: **{lvl}**")

