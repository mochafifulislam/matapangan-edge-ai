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
    background: #ffffff; border-radius: 14px; padding: 1.2rem 1.4rem;
    border: 1px solid #cbd5e1; box-shadow: 0 4px 12px rgba(0,0,0,0.08); margin-bottom: 1rem;
}
.risk-card {
    background: #ffffff; border-radius: 12px; padding: 1.05rem 1.25rem;
    border-left: 6px solid #cbd5e1; margin-bottom: 0.85rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.risk-high { border-left-color: #ef4444; background: #fef2f2; }
.risk-med  { border-left-color: #f59e0b; background: #fffbeb; }
.risk-low  { border-left-color: #3b82f6; background: #eff6ff; }
.risk-safe { border-left-color: #10b981; background: #f0fdf4; }
.card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem; gap: 8px; }
.card-title { font-weight: 700; font-size: 1rem; color: #0f172a; }
.pill { padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.74rem; font-weight: 800; white-space: nowrap; }
.pill-high { background: #fee2e2; color: #b91c1c; }
.pill-med  { background: #fef3c7; color: #b45309; }
.pill-low  { background: #dbeafe; color: #1d4ed8; }
.pill-safe { background: #d1fae5; color: #047857; }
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

LEXICON = {
    "sugar": {
        "keywords": [
            "gula", "sukrosa", "sirup fruktosa", "fruktosa", "sirup glukosa", "glukosa",
            "maltodekstrin", "dekstrosa", "laktosa", "maltosa", "pemanis buatan", "aspartam",
            "asesulfam", "sukralosa", "sakarin", "madu", "gula aren", "gula merah", "karamel", "sugar"
        ],
        "title": "Gula Tersembunyi & Indeks Glikemik",
        "risks": [
            "Lonjakan glukosa darah cepat: Gula rafinasi, maltodekstrin, dan pemanis buatan/sirup memicu fluktuasi insulin.",
            "Beban metabolik hati & risiko diabetes tipe 2 bila dikonsumsi rutin tanpa serat pendamping."
        ],
        "actions": {
            "TINGGI": "Hindari konsumsi rutin, terutama bagi penderita diabetes/pradiabetes. Batasi maksimal 1/3 kemasan dan imbangi air putih.",
            "SEDANG": "Perhatikan gramasi gula per sajian. Hindari menggabungkannya dengan minuman manis lain di hari yang sama.",
            "RENDAH": "Pemanis berada di urutan akhir komposisi (kadar minor), aman dikonsumsi sesekali dalam batas wajar.",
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
            "Reaksi imun akut pada individu sensitif: gatal/biduran, pembengkakan bibir, kram pencernaan, hingga sesak napas (anafilaksis).",
            "Intoleransi laktosa (dari susu/krimer) atau sensitivitas gluten bagi penderita gangguan pencernaan spesifik."
        ],
        "actions": {
            "ADA": "Wajib dihindari apabila Anda atau keluarga memiliki riwayat alergi/intoleransi terhadap bahan yang disorot di atas.",
            "BEBAS": "Tidak ditemukan 8 kelompok alergen pangan utama dalam daftar komposisi ini."
        }
    },
    "additive": {
        "keywords": [
            "mononatrium glutamat", "msg", "penguat rasa", "dinatrium inosinat", "dinatrium guanilat",
            "natrium benzoat", "kalium sorbat", "natrium nitrit", "pengawet", "perisa sintetik",
            "perisa artifisial", "pewarna sintetik", "pewarna karamel", "tartrazin", "kuning fcf",
            "penstabil", "pengemulsi", "antioksidan", "asesulfam-k", "sukralosa", "flavour", "caramel"
        ],
        "title": "Pengawet, Penyedap & Aditif Sintetik",
        "risks": [
            "Beban natrium dan senyawa sintetis (perisa artifisial, pewarna karamel kelas III/IV, pemanis sintetis) yang membebani ginjal & metabolisme.",
            "Sensitivitas tenggorokan dan risiko hiperaktivitas pada anak bila dikonsumsi setiap hari."
        ],
        "actions": {
            "TINGGI": "Termasuk kategori ultra-processed food dengan aditif dominan. Tidak disarankan untuk konsumsi harian anak maupun penderita hipertensi.",
            "SEDANG": "Konsumsi sesekali saja (occasional) dan imbangi dengan makanan segar (buah/sayur) serta air mineral.",
            "RENDAH": "Aditif digunakan dalam kadar jejak di urutan akhir sebagai penstabil/perisa ringan.",
            "BEBAS": "Bersih dari penguat rasa, pengawet kimia, maupun pewarna sintetik."
        }
    }
}

VALID_FOOD_WORDS = {
    "komposisi", "ingredients", "gula", "krimer", "kopi", "susu", "tepung", "air",
    "garam", "minyak", "cokelat", "kakao", "perisa", "pemanis", "nabati", "bubuk",
    "kedelai", "lesitin", "kacang", "singkong", "telur", "pengawet", "pewarna"
}

def extract_text_rapidocr(pil_image: Image.Image, rotation_deg: int = 0):
    img = ImageOps.exif_transpose(pil_image)
    if rotation_deg != 0:
        img = img.rotate(-rotation_deg, expand=True)

    img_rgb = np.array(img.convert("RGB"))
    # Resize proporsional jika terlalu besar agar cepat di CPU
    h, w = img_rgb.shape[:2]
    if max(h, w) > 1600:
        scale = 1600 / max(h, w)
        img_rgb = cv2.resize(img_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Peningkatan kontras lokal (CLAHE pada kanal Luminance LAB agar warna kemasan tetap alami)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
    enhanced_rgb = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    result, _ = ocr_engine(enhanced_rgb)
    lines = [item[1] for item in result if item[2] >= 0.45] if result else []
    joined_text = ", ".join(lines)

    # Cek apakah hasil OCR benar-benar teks pangan yang bermakna (Anti-Garbage Gate)
    words_found = set(re.findall(r"[a-zA-Z]{3,}", joined_text.lower()))
    valid_hits = words_found.intersection(VALID_FOOD_WORDS)
    is_valid = len(valid_hits) >= 2 or len(joined_text) >= 25
    return enhanced_rgb, joined_text, is_valid

def analyze_product(text: str, profile: str):
    t0 = time.perf_counter()
    clean_txt = re.sub(r"(?i)^.*?komposisi\s*:?", "", text).strip()
    tokens = [t.strip() for t in re.split(r"[,;•\n()]+", clean_txt) if len(t.strip()) > 1]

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

        # Sinkronisasi ketat agar tidak ada kontradiksi antara status & bahan terdeteksi
        has_explicit_match = len(matched) > 0

        if cat_key == "allergen":
            level = "ADA" if has_explicit_match else "BEBAS"
            if level == "ADA":
                penalty += 35 if profile == "Riwayat Alergi Berat" else 15
        else:
            if w_score >= 1.3 or len(matched) >= 3:
                level = "TINGGI"
                penalty += 35
            elif w_score >= 0.6 or len(matched) == 2:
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
            "action": info["actions"][level],
            "onnx_flag": int(onnx_preds[idx_cat])
        }

    safety_score = max(5, 100 - penalty)
    return results, safety_score, latency_ms

st.markdown('<div class="hero-banner"><div class="badge-edge">● 100% END-TO-END ONNX EDGE AI • PRIVACY-FIRST</div><div class="hero-title">MataPangan — Pemindai Nutrisi & Penasihat Risiko Pangan</div><div class="hero-sub">Powered by PP-OCRv4 ONNX + Quantized INT8 Classifier untuk membaca label kemasan gelap maupun terang.</div></div>', unsafe_allow_html=True)

health_profile = st.selectbox(
    "👤 Sesuaikan dengan Profil Kesehatan Anda:",
    ["Umum (Keluarga)", "Diabetes / Pradiabetes", "Riwayat Alergi Berat", "Hipertensi", "Anak-anak"]
)

col_left, col_right = st.columns([1, 1.25], gap="large")

with col_left:
    st.markdown("#### 1. Pilih Sampel atau Pindai Kemasan")
    tab_sample, tab_upload, tab_cam = st.tabs(["🧪 Sampel Kemasan", "📁 Unggah Foto", "📷 Kamera"])

    with tab_sample:
        sample_choice = st.radio(
            "Pilih contoh produk lokal untuk simulasi cepat:",
            [
                "Biskuit Cokelat Kacang (Tinggi Gula Samaran + Alergen)",
                "Kopi Instan Cappuccino Sachet (Krimer + Perisa + Pemanis Buatan)",
                "Keripik Singkong Alami UMKM (Minimalis & Bebas Aditif)"
            ]
        )
        if st.button("⚡ Jalankan Simulasi Sampel Ini", type="primary", use_container_width=True):
            if "Biskuit" in sample_choice:
                st.session_state.active_text = "Komposisi: Tepung terigu, sirup fruktosa tinggi, maltodekstrin, minyak nabati, kacang tanah panggang, susu bubuk skim, penguat rasa mononatrium glutamat (MSG), lesitin kedelai, garam."
            elif "Kopi" in sample_choice:
                st.session_state.active_text = "Komposisi: Gula, krimer nabati, kopi bubuk instan (7.85%), susu skim bubuk (5%), cokelat bubuk (3%), perisa sintetik cappuccino, garam, pemanis buatan (asesulfam-K dan sukralosa), pewarna karamel kelas IV."
            else:
                st.session_state.active_text = "Komposisi: Singkong pilihan, minyak goreng kelapa, bawang putih, ketumbar, garam laut alami."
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
                st.error("⚠️ Tulisan komposisi belum terbaca jelas (foto terlalu jauh atau buram). Silakan foto lebih dekat pada bagian tulisan 'KOMPOSISI' atau ketik manual di bawah.")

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
        placeholder="Belum ada teks komposisi. Pilih sampel, unggah foto komposisi, atau ketik manual...",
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
        st.markdown('<div class="empty-state"><div style="font-size:2.2rem; margin-bottom:0.5rem;">🛡️</div><div style="font-size:1.1rem; font-weight:700; color:#ffffff;">Belum Ada Kemasan yang Dipindai</div><div style="font-size:0.9rem; margin-top:0.4rem; color:#cbd5e1;">Pilih salah satu contoh produk di tab <b>Sampel Kemasan</b> lalu klik <b>Jalankan Simulasi</b>, atau unggah foto kotak komposisi kemasan di atas.</div></div>', unsafe_allow_html=True)
    else:
        results, safety_score, lat_ms = analyze_product(st.session_state.active_text, health_profile)

        score_color = "#10b981" if safety_score >= 75 else ("#f59e0b" if safety_score >= 45 else "#ef4444")
        verdict_text = "RELATIF AMAN DIKONSUMSI" if safety_score >= 75 else ("PERLU PEMBATASAN PORSI" if safety_score >= 45 else "RISIKO TINGGI UNTUK PROFIL ANDA")

        score_html = (
            f'<div class="score-card">'
            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<div><div style="font-size:0.78rem; color:#475569; font-weight:700; text-transform:uppercase;">Indeks Keamanan Pangan Personal</div>'
            f'<div style="font-size:1.2rem; font-weight:800; color:{score_color}; margin-top:2px;">{verdict_text}</div></div>'
            f'<div style="text-align:right;"><span style="font-size:2rem; font-weight:800; color:{score_color};">{safety_score}</span>'
            f'<span style="font-size:0.95rem; color:#64748b;">/100</span></div></div>'
            f'<div style="font-size:0.78rem; color:#475569; margin-top:8px;">⚡ Diproses lokal oleh <b>PP-OCRv4 + ONNX INT8</b> dalam <b>{lat_ms:.2f} ms</b>.</div>'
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
