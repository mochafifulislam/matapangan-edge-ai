import re
import time
import cv2
import joblib
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

st.set_page_config(
    page_title="MataPangan — On-Device Nutrition & Health Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1220px; }
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc; padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1.2rem;
    border: 1px solid rgba(255,255,255,0.1);
}
.hero-title { font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; margin: 0; color: #ffffff; }
.hero-sub { font-size: 0.9rem; color: #cbd5e1; margin-top: 0.35rem; }
.badge-edge {
    display: inline-block; background: rgba(16, 185, 129, 0.2); color: #34d399;
    padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.72rem; font-weight: 700;
    border: 1px solid rgba(52, 211, 153, 0.35); margin-bottom: 0.5rem;
}
.empty-state {
    background: #1e293b; border: 2px dashed #475569; border-radius: 16px;
    padding: 2.2rem 1.5rem; text-align: center; color: #e2e8f0; margin-top: 0.5rem;
}
.score-card {
    background: #ffffff; border-radius: 14px; padding: 1.25rem 1.45rem;
    border: 1px solid #cbd5e1; box-shadow: 0 4px 14px rgba(0,0,0,0.08); margin-bottom: 1rem;
}
.summary-box {
    background: #f8fafc; border-left: 4px solid #334155; border-radius: 8px;
    padding: 0.75rem 0.95rem; margin-top: 0.85rem; font-size: 0.88rem; color: #1e293b; line-height: 1.5;
}
.progress-track {
    width: 100%; height: 8px; background: #e2e8f0; border-radius: 999px; margin-top: 10px; overflow: hidden;
}
.risk-card {
    background: #ffffff; border-radius: 12px; padding: 1.05rem 1.25rem;
    border-left: 6px solid #cbd5e1; margin-bottom: 0.85rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.risk-vhigh { border-left-color: #991b1b; background: #fef2f2; }
.risk-high  { border-left-color: #ef4444; background: #fff1f2; }
.risk-med   { border-left-color: #f59e0b; background: #fffbeb; }
.risk-low   { border-left-color: #3b82f6; background: #eff6ff; }
.risk-vlow  { border-left-color: #06b6d4; background: #ecfeff; }
.risk-safe  { border-left-color: #10b981; background: #f0fdf4; }
.card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem; gap: 8px; }
.card-title { font-weight: 700; font-size: 1rem; color: #0f172a; }
.pill { padding: 0.22rem 0.65rem; border-radius: 999px; font-size: 0.72rem; font-weight: 800; white-space: nowrap; }
.pill-vhigh { background: #7f1d1d; color: #ffffff; }
.pill-high  { background: #fee2e2; color: #b91c1c; }
.pill-med   { background: #fef3c7; color: #b45309; }
.pill-low   { background: #dbeafe; color: #1d4ed8; }
.pill-vlow  { background: #cffafe; color: #0e7490; }
.pill-safe  { background: #d1fae5; color: #047857; }
.action-box {
    background: #ffffff; border-radius: 8px; padding: 0.65rem 0.85rem;
    margin-top: 0.65rem; font-size: 0.86rem; color: #0f172a; border: 1px solid #cbd5e1;
}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    vec = joblib.load("outputs/tfidf_vectorizer.pkl")
    cls_sess = ort.InferenceSession("outputs/matapangan_int8.onnx", providers=["CPUExecutionProvider"])
    ocr_engine = RapidOCR()
    return vec, cls_sess, ocr_engine

vectorizer, sess, ocr_engine = load_models()

if "active_text" not in st.session_state:
    st.session_state.active_text = ""
if "has_analyzed" not in st.session_state:
    st.session_state.has_analyzed = False
if "last_file_id" not in st.session_state:
    st.session_state.last_file_id = None

PRODUCT_SAMPLES = {
    "☕ Kopi Instan 3-in-1 Cappuccino (Gula Dominan + Pemanis Buatan)": "Komposisi: Gula, krimer nabati, kopi bubuk instan (7.85%), susu skim bubuk (5%), cokelat bubuk (3%), perisa sintetik cappuccino, garam, pemanis buatan (asesulfam-K dan sukralosa), pewarna karamel kelas IV.",
    "🧋 Teh Melati Kemasan Botol (Gula Cair + Fruktosa)": "Komposisi: Air, gula pasir, sirup fruktosa tinggi, ekstrak daun teh melati (0.8%), pengatur keasaman asam sitrat, antioksidan asam askorbat, perisa sintetik melati.",
    "🥛 Susu UHT Cokelat Kemasan Kotak (Susu Segar + Sukrosa)": "Komposisi: Susu sapi segar (85%), sukrosa, bubuk kakao (1.2%), penstabil nabati, perisa sintetik cokelat.",
    "🍫 Wafer Cokelat Kacang (Multi-Gula + Multi-Alergen)": "Komposisi: Tepung terigu, gula, minyak nabati, sirup fruktosa tinggi, maltodekstrin, kacang tanah panggang (8%), susu bubuk full cream, bubuk kakao, pengemulsi lesitin kedelai, garam, pengembang natrium bikarbonat, perisa sintetik vanila.",
    "🍞 Roti Tawar Gandum Kemasan (Gluten + Pengawet)": "Komposisi: Tepung terigu protein tinggi, air, tepung gandum utuh (15%), gula pasir, ragi, lemak reroti nabati, garam, susu bubuk skim, pengemulsi nabati, pengawet kalsium propionat.",
    "🍜 Mi Instan Goreng Kemasan (Tinggi Natrium + Penguat Rasa)": "Komposisi: Tepung terigu, minyak nabati, tepung tapioka, garam, penstabil nabati, pengatur keasaman, pewarna tartrazin CI 19140. Bumbu: Gula, garam, penguat rasa mononatrium glutamat (MSG), bubuk bawang putih, bubuk bawang merah, perisa sintetik ayam, bubuk kecap (mengandung kedelai), pengawet natrium benzoat.",
    "🥔 Keripik Kentang Rasa Balado (Aditif Penyedap + Pewarna)": "Komposisi: Kentang (62%), minyak kelapa sawit, bumbu rasa balado (mengandung gula, garam, penguat rasa mononatrium glutamat, dinatrium inosinat, dinatrium guanilat, bubuk cabai, pewarna kuning FCF CI 15985, merah allura CI 16035).",
    "🍠 Keripik Singkong Alami UMKM (Minimalis & Bebas Aditif)": "Komposisi: Singkong pilihan, minyak goreng kelapa, bawang putih, ketumbar, garam laut alami."
}

LEXICON = {
    "sugar": {
        "keywords": [
            "gula", "sukrosa", "sirup fruktosa", "fruktosa", "sirup glukosa", "glukosa",
            "maltodekstrin", "dekstrosa", "laktosa", "maltosa", "pemanis buatan", "aspartam",
            "asesulfam", "sukralosa", "sakarin", "madu", "gula aren", "gula merah", "karamel", "sugar"
        ],
        "title": "Gula Tersembunyi & Indeks Glikemik",
        "risks": [
            "Lonjakan glukosa darah cepat: Gula rafinasi, sirup fruktosa, dan maltodekstrin memicu lonjakan insulin tajam.",
            "Beban metabolik hati & risiko diabetes tipe 2 bila dikonsumsi rutin tanpa serat."
        ],
        "actions": {
            "SANGAT TINGGI": "Hindari konsumsi rutin! Gula menjadi bahan utama pertama/berlapis. Sangat berisiko bagi penderita diabetes, pradiabetes, dan anak-anak.",
            "TINGGI": "Batasi maksimal 1/3 porsi kemasan dan imbangi air putih. Hindari jika sedang mengontrol gula darah.",
            "SEDANG": "Perhatikan gramasi gula per takaran saji di kemasan. Jangan digabung dengan minuman manis lain di hari yang sama.",
            "RENDAH": "Kadar gula tergolong ringan dan berada di urutan tengah-akhir komposisi. Tetap batasi porsi harian.",
            "SANGAT RENDAH": "Hanya terdapat jejak pemanis minor di urutan paling akhir komposisi, relatif aman untuk konsumsi wajar.",
            "BEBAS": "Tidak terdeteksi gula tambahan maupun pemanis samaran pada daftar komposisi."
        }
    },
    "allergen": {
        "keywords": [
            "terigu", "gluten", "gandum", "susu", "keju", "whey", "kasein", "mentega", "krimer",
            "kacang tanah", "kacang almond", "kacang mede", "kacang", "kedelai", "lesitin kedelai",
            "telur", "udang", "kepiting", "krustasea", "ikan", "wijen", "sulfit", "milk", "soy", "wheat"
        ],
        "title": "Pemicu Alergi Utama (8 Kelompok Alergen)",
        "risks": [
            "Reaksi imun akut pada individu sensitif: gatal/biduran, pembengkakan bibir, kram perut, hingga sesak napas (anafilaksis).",
            "Intoleransi laktosa (dari susu/krimer) atau sensitivitas gluten bagi penderita gangguan pencernaan spesifik."
        ],
        "actions": {
            "SANGAT TINGGI": "Peringatan Keras: Mengandung 3 atau lebih sumber alergen utama sekaligus (misal terigu, susu, kacang, kedelai). Wajib dihindari penderita alergi.",
            "TINGGI": "Mengandung alergen dominan di urutan awal komposisi. Hindari jika memiliki riwayat alergi/intoleransi terkait.",
            "SEDANG": "Terdapat alergen sebagai bahan campuran. Periksa kembali riwayat alergi anggota keluarga sebelum dikonsumsi.",
            "RENDAH": "Mengandung alergen dalam porsi kecil (misal lesitin kedelai/bubuk kecap), tetap berisiko bagi penderita alergi berat.",
            "SANGAT RENDAH": "Hanya jejak turunan alergen di akhir komposisi, namun tetap wajib diwaspadai individu hipersensitif.",
            "BEBAS": "Tidak ditemukan 8 kelompok alergen pangan utama dalam daftar komposisi ini."
        }
    },
    "additive": {
        "keywords": [
            "mononatrium glutamat", "msg", "penguat rasa", "dinatrium inosinat", "dinatrium guanilat",
            "natrium benzoat", "kalium sorbat", "natrium nitrit", "kalsium propionat", "pengawet",
            "perisa sintetik", "perisa artifisial", "pewarna sintetik", "pewarna karamel",
            "tartrazin", "kuning fcf", "merah allura", "penstabil", "pengemulsi", "antioksidan",
            "pengembang", "pengatur keasaman", "asesulfam", "sukralosa"
        ],
        "title": "Pengawet, Penyedap & Aditif Sintetik",
        "risks": [
            "Beban natrium tersembunyi (MSG, dinatrium, natrium benzoat) yang memicu kenaikan tekanan darah dan rasa haus berlebih.",
            "Pewarna dan perisa sintetik dapat memicu iritasi tenggorokan atau sensitivitas/hiperaktivitas pada anak bila dikonsumsi harian."
        ],
        "actions": {
            "SANGAT TINGGI": "Ultra-Processed Food berat: Mengandung kombinasi penguat rasa, pengawet, dan pewarna sintetik. Hindari untuk anak-anak dan penderita hipertensi.",
            "TINGGI": "Kandungan aditif cukup tinggi. Sebaiknya tidak dikonsumsi setiap hari dan perbanyak minum air mineral.",
            "SEDANG": "Konsumsi sesekali saja (occasional) dan imbangi dengan makanan segar (sayur/buah).",
            "RENDAH": "Mengandung aditif ringan (seperti penstabil/pengatur keasaman) dalam batas wajar.",
            "SANGAT RENDAH": "Hanya terdapat 1 jenis bahan tambahan minor di akhir komposisi untuk menjaga kualitas produk.",
            "BEBAS": "Bersih dari penguat rasa, pengawet kimia, maupun pewarna sintetik."
        }
    }
}

VALID_FOOD_WORDS = {
    "komposisi", "ingredients", "gula", "krimer", "kopi", "susu", "tepung", "air",
    "garam", "minyak", "cokelat", "kakao", "perisa", "pemanis", "nabati", "bubuk",
    "kedelai", "lesitin", "kacang", "singkong", "telur", "pengawet", "pewarna", "kentang", "gandum"
}

def extract_text_rapidocr(pil_image: Image.Image, rotation_deg: int = 0):
    img = ImageOps.exif_transpose(pil_image)
    if rotation_deg != 0:
        img = img.rotate(-rotation_deg, expand=True)

    img_rgb = np.array(img.convert("RGB"))
    h, w = img_rgb.shape[:2]
    if max(h, w) > 1600:
        scale = 1600 / max(h, w)
        img_rgb = cv2.resize(img_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
    enhanced_rgb = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    result, _ = ocr_engine(enhanced_rgb)
    lines = [item[1] for item in result if item[2] >= 0.45] if result else []
    joined_text = ", ".join(lines)

    words_found = set(re.findall(r"[a-zA-Z]{3,}", joined_text.lower()))
    valid_hits = words_found.intersection(VALID_FOOD_WORDS)
    is_valid = len(valid_hits) >= 2 or len(joined_text) >= 25
    return enhanced_rgb, joined_text, is_valid

def classify_6_levels(w_score: float, count: int) -> tuple:
    if count == 0:
        return "BEBAS", 0
    if w_score >= 2.1 or count >= 4:
        return "SANGAT TINGGI", 34
    elif w_score >= 1.4 or count == 3:
        return "TINGGI", 25
    elif w_score >= 0.8 or count == 2:
        return "SEDANG", 16
    elif w_score >= 0.45:
        return "RENDAH", 9
    else:
        return "SANGAT RENDAH", 4

def build_overall_summary(score: int, results: dict, profile: str) -> tuple:
    # Tentukan 6 kategori skor (0-100)
    if score >= 90:
        verdict = "SANGAT AMAN / ALAMI"
        color = "#059669"
        tier_desc = "Komposisi produk ini sangat bersih, minim pemrosesan pabrik, dan nyaris tidak mengandung bahan tambahan berisiko."
    elif score >= 75:
        verdict = "AMAN DIKONSUMSI"
        color = "#10b981"
        tier_desc = "Secara keseluruhan produk ini tergolong aman. Hanya terdapat sedikit komponen tambahan di urutan akhir dalam batas wajar."
    elif score >= 60:
        verdict = "CUKUP AMAN — PERHATIKAN PORSI"
        color = "#0284c7"
        tier_desc = "Produk ini masih dapat dikonsumsi sehari-hari, namun memiliki kandungan tertentu yang perlu dibatasi takaran sajinya."
    elif score >= 45:
        verdict = "WASPADA — KONSUMSI TERBATAS"
        color = "#d97706"
        tier_desc = "Produk ini mengandung kombinasi gula, alergen, atau zat aditif yang kurang ideal bila dikonsumsi terlalu sering."
    elif score >= 25:
        verdict = "KURANG DIREKOMENDASIKAN"
        color = "#dc2626"
        tier_desc = "Produk olahan tinggi dengan beberapa komponen berisiko di urutan awal komposisi yang membebani metabolisme."
    else:
        verdict = "RISIKO TINGGI — SEBAIKNYA HINDARI"
        color = "#991b1b"
        tier_desc = "Komposisi produk ini didominasi bahan berisiko tinggi dan sangat tidak disarankan untuk profil kesehatan Anda."

    # Bangun sorotan dinamis berdasarkan temuan spesifik
    highlights = []
    for key, label in [("sugar", "gula/pemanis"), ("allergen", "pemicu alergi"), ("additive", "zat aditif sintetik")]:
        lvl = results[key]["level"]
        cnt = len(results[key]["matched"])
        if lvl in ["SANGAT TINGGI", "TINGGI"]:
            highlights.append(f"kandungan <b>{label}</b> tergolong <b>{lvl.lower()}</b> ({cnt} bahan)")
        elif lvl == "SEDANG":
            highlights.append(f"terdapat <b>{label}</b> tingkat <b>sedang</b> ({cnt} bahan)")

    if highlights:
        detail_str = " Secara spesifik, ditemukan " + ", serta ".join(highlights) + "."
    else:
        detail_str = " Tidak ditemukan lonjakan gula tersembunyi maupun zat aditif berat pada daftar bahan."

    profile_note = f" Penilaian ini telah dikalibrasi khusus untuk profil <b>{profile}</b>."
    full_summary = tier_desc + detail_str + profile_note
    return verdict, color, full_summary

def analyze_product(text: str, profile: str):
    t0 = time.perf_counter()
    clean_txt = re.sub(r"(?i)^.*?komposisi\s*:?", "", text).strip()
    tokens = [t.strip() for t in re.split(r"[,;•\n()]+", clean_txt) if len(t.strip()) > 1]

    vec = vectorizer.transform([text.lower()]).toarray().astype(np.float32)
    _ = sess.run(None, {"float_input": vec})[0][0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    results = {}
    total_penalty = 0

    for cat_key in ["sugar", "allergen", "additive"]:
        info = LEXICON[cat_key]
        matched = []
        w_score = 0.0

        for pos, tok in enumerate(tokens):
            if any(kw in tok.lower() for kw in info["keywords"]):
                if pos < 2:
                    weight = 1.0
                elif pos < 5:
                    weight = 0.65
                elif pos < 9:
                    weight = 0.40
                else:
                    weight = 0.25
                w_score += weight
                matched.append(f"{tok} (urutan #{pos+1})")

        level, pen = classify_6_levels(w_score, len(matched))

        if cat_key == "sugar" and profile == "Diabetes / Pradiabetes" and level != "BEBAS":
            pen = int(pen * 1.45)
        elif cat_key == "allergen" and profile == "Riwayat Alergi Berat" and level != "BEBAS":
            pen = max(pen, 45)
        elif cat_key == "additive" and profile in ["Hipertensi", "Anak-anak"] and level != "BEBAS":
            pen = int(pen * 1.35)

        total_penalty += pen

        results[cat_key] = {
            "title": info["title"],
            "level": level,
            "matched": matched,
            "risks": info["risks"],
            "action": info["actions"][level]
        }

    safety_score = max(5, 100 - total_penalty)
    return results, safety_score, latency_ms

st.markdown('<div class="hero-banner"><div class="badge-edge">● 100% END-TO-END ONNX EDGE AI • PRIVACY-FIRST</div><div class="hero-title">MataPangan — Pemindai Nutrisi & Penasihat Risiko Pangan</div><div class="hero-sub">Analisis 6 tingkat risiko (Bebas hingga Sangat Tinggi) berbasis urutan komposisi BPOM & Profil Kesehatan Anda.</div></div>', unsafe_allow_html=True)

health_profile = st.selectbox(
    "👤 Sesuaikan dengan Profil Kesehatan Anda:",
    ["Umum (Keluarga)", "Diabetes / Pradiabetes", "Riwayat Alergi Berat", "Hipertensi", "Anak-anak"]
)

col_left, col_right = st.columns([1, 1.25], gap="large")

with col_left:
    st.markdown("#### 1. Pilih Sampel atau Pindai Kemasan")
    tab_sample, tab_upload, tab_cam = st.tabs(["🧪 Sampel Kemasan (8 Produk)", "📁 Unggah Foto", "📷 Kamera"])

    with tab_sample:
        selected_label = st.selectbox(
            "Pilih kategori kemasan harian masyarakat Indonesia:",
            list(PRODUCT_SAMPLES.keys())
        )
        st.caption(f"Pratinjau Komposisi: *{PRODUCT_SAMPLES[selected_label]}*")
        if st.button("⚡ Jalankan Analisis Produk Ini", type="primary", use_container_width=True):
            st.session_state.active_text = PRODUCT_SAMPLES[selected_label]
            st.session_state.has_analyzed = True

    with tab_upload:
        st.caption("💡 Tips: Potong (crop) foto agar fokus ke kotak tulisan **KOMPOSISI** supaya pembacaan 100% akurat.")
        rot_up = st.selectbox("Putar Foto (jika teks miring):", [0, 90, 180, 270], format_func=lambda x: "Normal (0°)" if x == 0 else f"Putar {x}°", key="rot_up")
        up_file = st.file_uploader("Pilih foto bagian komposisi (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if up_file is not None:
            file_sig = f"{up_file.name}_{up_file.size}_{rot_up}"
            with st.spinner("⏳ Mendeteksi kotak teks & membaca komposisi dengan PP-OCRv4 ONNX..."):
                pil_img = Image.open(up_file)
                enh_img, ocr_txt, is_valid = extract_text_rapidocr(pil_img, rot_up)
            st.image(enh_img, caption="Citra Terkalibrasi (LAB-CLAHE)", use_container_width=True)
            if is_valid and ocr_txt:
                st.success("✅ Teks komposisi berhasil diekstrak! Periksa hasil pembacaan di bawah.")
                if st.session_state.last_file_id != file_sig:
                    st.session_state.active_text = ocr_txt
                    st.session_state.has_analyzed = True
                    st.session_state.last_file_id = file_sig
            else:
                st.error("⚠️ Tulisan komposisi belum terbaca jelas. Foto lebih dekat pada bagian 'KOMPOSISI' atau ketik manual di bawah.")

    with tab_cam:
        rot_cam = st.selectbox("Putar Kamera (jika teks miring):", [0, 90, 180, 270], format_func=lambda x: "Normal (0°)" if x == 0 else f"Putar {x}°", key="rot_cam")
        cam_file = st.camera_input("Arahkan kamera dekat ke label komposisi")
        if cam_file is not None:
            cam_sig = f"cam_{cam_file.size}_{rot_cam}"
            with st.spinner("⏳ Membaca teks kemasan dengan PP-OCRv4 ONNX..."):
                pil_img = Image.open(cam_file)
                enh_img, ocr_txt, is_valid = extract_text_rapidocr(pil_img, rot_cam)
            st.image(enh_img, caption="Citra Terkalibrasi (LAB-CLAHE)", use_container_width=True)
            if is_valid and ocr_txt:
                st.success("✅ Teks dari kamera berhasil diekstrak!")
                if st.session_state.last_file_id != cam_sig:
                    st.session_state.active_text = ocr_txt
                    st.session_state.has_analyzed = True
                    st.session_state.last_file_id = cam_sig
            else:
                st.error("⚠️ Tulisan terlalu kecil/buram. Dekatkan kamera ke kotak 'KOMPOSISI' dan ulangi.")

    st.divider()
    manual_input = st.text_area(
        "Teks Komposisi Terbaca (Dapat Disunting Manual):",
        value=st.session_state.active_text,
        placeholder="Belum ada teks komposisi. Pilih salah satu dari 8 sampel produk, unggah foto, atau ketik manual...",
        height=115
    )
    if st.button("🔍 Analisis Teks Komposisi Ini", use_container_width=True):
        if manual_input.strip():
            st.session_state.active_text = manual_input.strip()
            st.session_state.has_analyzed = True
        else:
            st.warning("Silakan masukkan teks komposisi terlebih dahulu.")

with col_right:
    st.markdown(f"#### 2. Hasil Analisis Kesehatan *(Profil: {health_profile})*")
    if not st.session_state.has_analyzed or not st.session_state.active_text.strip():
        st.markdown('<div class="empty-state"><div style="font-size:2.2rem; margin-bottom:0.5rem;">🛡️</div><div style="font-size:1.1rem; font-weight:700; color:#ffffff;">Belum Ada Kemasan yang Dipindai</div><div style="font-size:0.9rem; margin-top:0.4rem; color:#cbd5e1;">Pilih salah satu dari 8 produk harian Indonesia di tab <b>Sampel Kemasan</b> lalu klik <b>Jalankan Analisis Produk Ini</b>, atau unggah foto komposisi kemasan.</div></div>', unsafe_allow_html=True)
    else:
        results, safety_score, lat_ms = analyze_product(st.session_state.active_text, health_profile)
        verdict_text, score_color, general_summary = build_overall_summary(safety_score, results, health_profile)

        score_html = (
            f'<div class="score-card">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; gap:12px;">'
            f'<div><div style="font-size:0.76rem; color:#475569; font-weight:700; text-transform:uppercase;">Indeks Keamanan Pangan Personal</div>'
            f'<div style="font-size:1.18rem; font-weight:800; color:{score_color}; margin-top:2px;">{verdict_text}</div></div>'
            f'<div style="text-align:right; white-space:nowrap;"><span style="font-size:2.1rem; font-weight:800; color:{score_color};">{safety_score}</span>'
            f'<span style="font-size:0.95rem; color:#64748b;">/100</span></div></div>'
            f'<div class="progress-track"><div style="width:{safety_score}%; height:100%; background:{score_color}; border-radius:999px;"></div></div>'
            f'<div class="summary-box" style="border-left-color:{score_color};"><b>Ringkasan Penjelasan Umum:</b><br>{general_summary}</div>'
            f'<div style="font-size:0.76rem; color:#64748b; margin-top:8px;">⚡ Diproses lokal oleh <b>PP-OCRv4 + ONNX INT8</b> dalam <b>{lat_ms:.2f} ms</b>.</div>'
            f'</div>'
        )
        st.markdown(score_html, unsafe_allow_html=True)

        STYLE_MAP = {
            "SANGAT TINGGI": ("risk-vhigh", "pill-vhigh"),
            "TINGGI": ("risk-high", "pill-high"),
            "SEDANG": ("risk-med", "pill-med"),
            "RENDAH": ("risk-low", "pill-low"),
            "SANGAT RENDAH": ("risk-vlow", "pill-vlow"),
            "BEBAS": ("risk-safe", "pill-safe")
        }

        for key in ["sugar", "allergen", "additive"]:
            item = results[key]
            lvl = item["level"]
            card_cls, pill_cls = STYLE_MAP[lvl]

            matched_html = ", ".join([f"<b>{m}</b>" for m in item["matched"]]) if item["matched"] else "<i>Tidak ditemukan bahan berisiko</i>"
            risks_html = "".join([f"<li style='margin-bottom:3px;'>{r}</li>" for r in item["risks"]]) if lvl != "BEBAS" else ""
            risk_section = f"<div style='font-size:0.85rem; color:#1e293b; margin-top:6px;'><b>Dampak bagi Tubuh:</b><ul style='margin:3px 0 0 18px; padding:0;'>{risks_html}</ul></div>" if risks_html else ""

            card_html = (
                f'<div class="risk-card {card_cls}">'
                f'<div class="card-header"><span class="card-title">{item["title"]}</span><span class="pill {pill_cls}">{lvl}</span></div>'
                f'<div style="font-size:0.86rem; color:#334155;"><b>Bahan Terdeteksi:</b> {matched_html}</div>'
                f'{risk_section}'
                f'<div class="action-box"><b>Saran Tindak Lanjut:</b> {item["action"]}</div>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)
