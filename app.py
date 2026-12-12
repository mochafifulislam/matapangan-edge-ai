import re
import time
import cv2
import joblib
import numpy as np
import onnxruntime as ort
import pytesseract
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="MataPangan — On-Device Nutrition & Health Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 1220px; }
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.5rem;
    border: 1px solid rgba(255,255,255,0.08); box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.15);
}
.hero-title { font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; margin: 0; }
.hero-sub { font-size: 0.95rem; color: #94a3b8; margin-top: 0.35rem; }
.badge-edge {
    display: inline-block; background: rgba(16, 185, 129, 0.18); color: #34d399;
    padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
    border: 1px solid rgba(52, 211, 153, 0.3); margin-bottom: 0.6rem;
}
.empty-state {
    background: #f8fafc; border: 2px dashed #cbd5e1; border-radius: 16px;
    padding: 3rem 2rem; text-align: center; color: #475569; margin-top: 0.5rem;
}
.score-card {
    background: #ffffff; border-radius: 14px; padding: 1.25rem 1.5rem;
    border: 1px solid #e2e8f0; box-shadow: 0 4px 12px rgba(0,0,0,0.03); margin-bottom: 1rem;
}
.risk-card {
    background: #ffffff; border-radius: 12px; padding: 1.1rem 1.35rem;
    border-left: 5px solid #cbd5e1; border-top: 1px solid #e2e8f0;
    border-right: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0;
    margin-bottom: 0.9rem; box-shadow: 0 2px 6px rgba(0,0,0,0.02);
}
.risk-high { border-left-color: #ef4444; background: #fef2f2; }
.risk-med  { border-left-color: #f59e0b; background: #fffbeb; }
.risk-low  { border-left-color: #3b82f6; background: #eff6ff; }
.risk-safe { border-left-color: #10b981; background: #f0fdf4; }
.card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem; }
.card-title { font-weight: 700; font-size: 1.02rem; color: #0f172a; }
.pill { padding: 0.18rem 0.65rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
.pill-high { background: #fee2e2; color: #b91c1c; }
.pill-med  { background: #fef3c7; color: #b45309; }
.pill-low  { background: #dbeafe; color: #1d4ed8; }
.pill-safe { background: #d1fae5; color: #047857; }
.action-box {
    background: rgba(255,255,255,0.9); border-radius: 8px; padding: 0.65rem 0.9rem;
    margin-top: 0.65rem; font-size: 0.88rem; color: #1e293b; border: 1px solid rgba(0,0,0,0.06);
}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    vec = joblib.load("outputs/tfidf_vectorizer.pkl")
    sess = ort.InferenceSession("outputs/matapangan_int8.onnx", providers=["CPUExecutionProvider"])
    return vec, sess

vectorizer, sess = load_artifacts()

if "active_text" not in st.session_state:
    st.session_state.active_text = ""
if "has_analyzed" not in st.session_state:
    st.session_state.has_analyzed = False

LEXICON = {
    "sugar": {
        "keywords": [
            "gula", "sukrosa", "sirup fruktosa", "fruktosa", "sirup glukosa", "glukosa",
            "maltodekstrin", "dekstrosa", "laktosa", "maltosa", "pemanis buatan", "aspartam",
            "asesulfam", "sukralosa", "sakarin", "madu", "gula aren", "gula merah", "karamel"
        ],
        "title": "Gula Tersembunyi & Indeks Glikemik",
        "risks": [
            "Lonjakan glukosa darah cepat: Maltodekstrin dan sirup fruktosa tinggi memiliki indeks glikemik lebih tinggi dari gula pasir biasa.",
            "Beban metabolik hati & resistensi insulin bila dikonsumsi rutin tanpa serat pendamping."
        ],
        "actions": {
            "TINGGI": "Hindari konsumsi rutin, terutama bagi penderita diabetes/pradiabetes. Jika dikonsumsi, batasi maksimal 1/3 kemasan dan minum air putih.",
            "SEDANG": "Perhatikan gramasi gula di tabel nilai gizi. Hindari menggabungkannya dengan minuman manis di hari yang sama.",
            "RENDAH": "Pemanis berada di urutan akhir komposisi (kadar minor), aman dikonsumsi sesekali dalam batas wajar.",
            "BEBAS": "Tidak terdeteksi gula tambahan maupun pemanis samaran pada daftar komposisi."
        }
    },
    "allergen": {
        "keywords": [
            "terigu", "gluten", "gandum", "susu", "keju", "whey", "kasein", "mentega",
            "kacang tanah", "kacang almond", "kacang mede", "kacang", "kedelai", "lesitin kedelai",
            "telur", "udang", "kepiting", "krustasea", "ikan", "wijen", "sulfit"
        ],
        "title": "Pemicu Alergi Utama (8 Kelompok Alergen)",
        "risks": [
            "Reaksi imun akut pada individu sensitif: gatal/biduran, pembengkakan bibir, kram pencernaan, hingga sesak napas (anafilaksis).",
            "Intoleransi laktosa atau sensitivitas gluten bagi penderita gangguan pencernaan spesifik."
        ],
        "actions": {
            "ADA": "Wajib dihindari apabila Anda atau keluarga memiliki riwayat alergi terhadap bahan yang disorot di atas.",
            "BEBAS": "Tidak ditemukan 8 kelompok alergen pangan utama dalam daftar komposisi ini."
        }
    },
    "additive": {
        "keywords": [
            "mononatrium glutamat", "msg", "penguat rasa", "dinatrium inosinat", "dinatrium guanilat",
            "natrium benzoat", "kalium sorbat", "natrium nitrit", "pengawet", "perisa sintetik",
            "perisa artifisial", "pewarna sintetik", "tartrazin", "kuning fcf", "merah allura",
            "penstabil", "pengemulsi", "antioksidan tbhq", "bha", "bht"
        ],
        "title": "Pengawet, Penyedap & Aditif Sintetik",
        "risks": [
            "Beban natrium tersembunyi (MSG / dinatrium / natrium benzoat) yang dapat memicu kenaikan tekanan darah.",
            "Sensitivitas tenggorokan dan risiko hiperaktivitas pada anak bila dikonsumsi setiap hari."
        ],
        "actions": {
            "TINGGI": "Termasuk kategori ultra-processed food dengan aditif dominan. Tidak disarankan untuk konsumsi harian anak maupun penderita hipertensi.",
            "SEDANG": "Konsumsi sesekali saja (occasional) dan imbangi dengan makanan segar kaya kalium (buah/sayur).",
            "RENDAH": "Aditif hanya digunakan dalam kadar jejak di urutan akhir sebagai penstabil tekstur.",
            "BEBAS": "Bersih dari penguat rasa, pengawet kimia, maupun pewarna sintetik."
        }
    }
}

def process_image_offline(pil_image: Image.Image):
    img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] < 1000:
        scale = 1000 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    try:
        text = pytesseract.image_to_string(enhanced, lang="ind+eng")
    except Exception:
        text = pytesseract.image_to_string(enhanced)
    return enhanced, text.strip()

def analyze_product(text: str, profile: str):
    t0 = time.perf_counter()
    clean_txt = re.sub(r"(?i)^.*?komposisi\s*:?", "", text).strip()
    tokens = [t.strip() for t in re.split(r"[,;•\n]+", clean_txt) if len(t.strip()) > 1]

    vec = vectorizer.transform([text.lower()]).toarray().astype(np.float32)
    onnx_preds = sess.run(None, {"float_input": vec})[0][0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    results = {}
    penalty = 0

    for idx_cat, cat_key in enumerate(["sugar", "allergen", "additive"]):
        info = LEXICON[cat_key]
        matched = []
        w_score = 0.0

        for pos, tok in enumerate(tokens):
            if any(kw in tok.lower() for kw in info["keywords"]):
                weight = 1.0 if pos < 3 else (0.6 if pos < 6 else 0.3)
                w_score += weight
                matched.append(f"{tok} (urutan #{pos+1})")

        if cat_key == "allergen":
            level = "ADA" if (len(matched) > 0 or onnx_preds[idx_cat] == 1) else "BEBAS"
            if level == "ADA":
                penalty += 35 if profile == "Riwayat Alergi Berat" else 15
        else:
            if w_score >= 1.3 or len(matched) >= 3:
                level = "TINGGI"
                penalty += 35
            elif w_score >= 0.6 or len(matched) == 2 or onnx_preds[idx_cat] == 1:
                level = "SEDANG"
                penalty += 20
            elif len(matched) == 1:
                level = "RENDAH"
                penalty += 8
            else:
                level = "BEBAS"

        if cat_key == "sugar" and profile == "Diabetes / Pradiabetes" and level in ["TINGGI", "SEDANG"]:
            penalty += 20
        if cat_key == "additive" and profile in ["Hipertensi", "Anak-anak"] and level in ["TINGGI", "SEDANG"]:
            penalty += 15

        results[cat_key] = {
            "title": info["title"],
            "level": level,
            "matched": matched,
            "risks": info["risks"],
            "action": info["actions"][level]
        }

    safety_score = max(5, 100 - penalty)
    return results, safety_score, latency_ms

with st.sidebar:
    st.markdown("### Profil Kesehatan Anda")
    st.caption("Sistem menyesuaikan tingkat kewaspadaan berdasarkan kondisi tubuh Anda.")
    health_profile = st.selectbox(
        "Pilih Fokus Kesehatan:",
        ["Umum (Keluarga)", "Diabetes / Pradiabetes", "Riwayat Alergi Berat", "Hipertensi", "Anak-anak"]
    )
    st.divider()
    st.markdown("### Arsitektur Edge AI")
    st.markdown("""
- **Vision:** CLAHE Contrast Enhancement
- **OCR Engine:** Tesseract Offline (`ind+eng`)
- **Model:** Quantized MLP (`ONNX INT8`)
- **Ukuran Model:** `87.57 KB` (-73.8%)
- **Privasi:** 100% Lokal di Perangkat
""")

st.markdown('<div class="hero-banner"><div class="badge-edge">● 100% OFFLINE ON-DEVICE AI • PRIVACY-FIRST</div><div class="hero-title">MataPangan — Pemindai Nutrisi & Penasihat Risiko Pangan</div><div class="hero-sub">Terjemahkan label komposisi kemasan yang rumit menjadi keputusan kesehatan instan yang mudah dipahami.</div></div>', unsafe_allow_html=True)

col_left, col_right = st.columns([1, 1.25], gap="large")

with col_left:
    st.markdown("#### 1. Pilih Sampel atau Pindai Kemasan")
    tab_sample, tab_upload, tab_cam = st.tabs(["🧪 Sampel Kemasan", "📁 Unggah Foto", "📷 Kamera"])

    with tab_sample:
        sample_choice = st.radio(
            "Pilih contoh produk lokal untuk simulasi cepat:",
            [
                "Biskuit Cokelat Kacang (Tinggi Gula Samaran + Alergen)",
                "Minuman Teh Kemasan Manis (Sirup Fruktosa + Pengawet)",
                "Keripik Singkong Alami UMKM (Minimalis & Bebas Aditif)"
            ]
        )
        if st.button("⚡ Jalankan Simulasi Sampel Ini", type="primary", use_container_width=True):
            if "Biskuit" in sample_choice:
                st.session_state.active_text = "Komposisi: Tepung terigu, sirup fruktosa tinggi, maltodekstrin, minyak nabati, kacang tanah panggang, susu bubuk skim, penguat rasa mononatrium glutamat (MSG), lesitin kedelai, garam."
            elif "Minuman" in sample_choice:
                st.session_state.active_text = "Komposisi: Air, gula pasir, sirup glukosa, ekstrak teh hitam, pengatur keasaman asam sitrat, perisa sintetik melati, pengawet natrium benzoat."
            else:
                st.session_state.active_text = "Komposisi: Singkong pilihan, minyak goreng kelapa, bawang putih, ketumbar, garam laut alami."
            st.session_state.has_analyzed = True

    with tab_upload:
        up_file = st.file_uploader("Pilih foto bagian komposisi (JPG/PNG)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if up_file:
            pil_img = Image.open(up_file)
            enh_img, ocr_txt = process_image_offline(pil_img)
            st.image(enh_img, caption="Citra Terkalibrasi (CLAHE)", use_container_width=True)
            if ocr_txt:
                st.session_state.active_text = ocr_txt
                st.session_state.has_analyzed = True
                st.success("Teks komposisi berhasil diekstrak dari gambar.")
            else:
                st.warning("Teks kurang jelas terbaca. Silakan ketik manual di kotak bawah lalu klik Analisis.")

    with tab_cam:
        cam_file = st.camera_input("Arahkan kamera ke label komposisi")
        if cam_file:
            pil_img = Image.open(cam_file)
            enh_img, ocr_txt = process_image_offline(pil_img)
            if ocr_txt:
                st.session_state.active_text = ocr_txt
                st.session_state.has_analyzed = True
                st.success("Teks dari kamera berhasil diekstrak.")

    st.divider()
    manual_input = st.text_area(
        "Atau Ketik / Sunting Teks Komposisi (Urutan BPOM: Terbanyak ke Tersedikit):",
        value=st.session_state.active_text,
        placeholder="Contoh: Komposisi: Tepung terigu, gula pasir, sirup glukosa, susu bubuk...",
        height=115
    )
    if st.button("🔍 Analisis Teks Komposisi", use_container_width=True):
        if manual_input.strip():
            st.session_state.active_text = manual_input.strip()
            st.session_state.has_analyzed = True

with col_right:
    st.markdown(f"#### 2. Hasil Analisis Kesehatan *(Profil: {health_profile})*")
    if not st.session_state.has_analyzed or not st.session_state.active_text.strip():
        st.markdown('<div class="empty-state"><div style="font-size:2.2rem; margin-bottom:0.5rem;">🛡️</div><div style="font-size:1.1rem; font-weight:700; color:#0f172a;">Belum Ada Kemasan yang Dipindai</div><div style="font-size:0.9rem; margin-top:0.4rem;">Pilih salah satu contoh produk di tab <b>Sampel Kemasan</b> lalu klik <b>Jalankan Simulasi</b>, atau unggah foto komposisi kemasan di sebelah kiri untuk melihat hasil analisis medisnya.</div></div>', unsafe_allow_html=True)
    else:
        results, safety_score, lat_ms = analyze_product(st.session_state.active_text, health_profile)

        score_color = "#10b981" if safety_score >= 75 else ("#f59e0b" if safety_score >= 45 else "#ef4444")
        verdict_text = "RELATIF AMAN DIKONSUMSI" if safety_score >= 75 else ("PERLU PEMBATASAN PORSI" if safety_score >= 45 else "RISIKO TINGGI UNTUK PROFIL ANDA")

        score_html = (
            f'<div class="score-card">'
            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<div><div style="font-size:0.8rem; color:#64748b; font-weight:600; text-transform:uppercase;">Indeks Keamanan Pangan Personal</div>'
            f'<div style="font-size:1.25rem; font-weight:700; color:{score_color}; margin-top:2px;">{verdict_text}</div></div>'
            f'<div style="text-align:right;"><span style="font-size:2.1rem; font-weight:800; color:{score_color};">{safety_score}</span>'
            f'<span style="font-size:0.95rem; color:#94a3b8;">/100</span></div></div>'
            f'<div style="font-size:0.78rem; color:#64748b; margin-top:8px;">⚡ Diproses lokal oleh model <b>ONNX INT8</b> dalam <b>{lat_ms:.2f} ms</b> tanpa koneksi internet.</div>'
            f'</div>'
        )
        st.markdown(score_html, unsafe_allow_html=True)

        for key in ["sugar", "allergen", "additive"]:
            item = results[key]
            lvl = item["level"]
            if lvl in ["TINGGI", "ADA"]:
                card_cls, pill_cls = "risk-high", "pill-high"
            elif lvl == "SEDANG":
                card_cls, pill_cls = "risk-med", "pill-med"
            elif lvl == "RENDAH":
                card_cls, pill_cls = "risk-low", "pill-low"
            else:
                card_cls, pill_cls = "risk-safe", "pill-safe"

            matched_html = ", ".join([f"<b>{m}</b>" for m in item["matched"]]) if item["matched"] else "<i>Tidak ditemukan bahan berisiko</i>"
            risks_html = "".join([f"<li style='margin-bottom:3px;'>{r}</li>" for r in item["risks"]]) if lvl != "BEBAS" else ""
            risk_section = f"<div style='font-size:0.85rem; color:#334155; margin-top:6px;'><b>Dampak bagi Tubuh:</b><ul style='margin:3px 0 0 18px; padding:0;'>{risks_html}</ul></div>" if risks_html else ""

            card_html = (
                f'<div class="risk-card {card_cls}">'
                f'<div class="card-header"><span class="card-title">{item["title"]}</span><span class="pill {pill_cls}">{lvl}</span></div>'
                f'<div style="font-size:0.86rem; color:#475569;"><b>Bahan Terdeteksi:</b> {matched_html}</div>'
                f'{risk_section}'
                f'<div class="action-box"><b>Saran Tindak Lanjut:</b> {item["action"]}</div>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)
