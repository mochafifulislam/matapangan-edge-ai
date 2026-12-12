import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, hamming_loss, classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

# Korpus sintetis-realistis komposisi produk pangan & UMKM Indonesia
SAMPLES = [
    ("Tepung terigu, gula pasir, minyak nabati, susu bubuk, lesitin kedelai, garam", [1, 1, 0]),
    ("Beras organik, air mineral, garam laut alami", [0, 0, 0]),
    ("Singkong pilihan, minyak kelapa sawit, bawang putih, garam, ketumbar", [0, 0, 0]),
    ("Air, sirup fruktosa tinggi, maltodekstrin, perisa sintetik jeruk, natrium benzoat", [1, 0, 1]),
    ("Kacang tanah panggang, gula aren, wijen, garam", [1, 1, 0]),
    ("Ikan tuna segar, air, garam, minyak nabati", [0, 1, 0]),
    ("Tepung tapioka, udang segar, telur ayam, bawang putih, penguat rasa MSG", [0, 1, 1]),
    ("Oat utuh, kacang almond, madu hutan, kayu manis", [1, 1, 0]),
    ("Air kelapa murni, ekstrak daun pandan alami", [0, 0, 0]),
    ("Susu sapi segar, gula tebu, dekstrosa, penstabil nabati, perisa vanila", [1, 1, 1]),
    ("Tepung terigu, margarin, keju cheddar, kuning telur, pengembang natrium bikarbonat", [0, 1, 1]),
    ("Kedelai hitam, gula merah, air, garam, rempah-rempah", [1, 1, 0]),
    ("Kopi robusta bubuk murni 100% tanpa campuran", [0, 0, 0]),
    ("Gula rafinasi, krimer nabati, sirup glukosa, kopi instan, pemanis buatan aspartam", [1, 0, 1]),
    ("Daging ayam giling, tepung sagu, isolat protein kedelai, nitrit pengawet, MSG", [0, 1, 1]),
    ("Pisang kepok, minyak goreng kelapa, garam", [0, 0, 0]),
]

LABEL_NAMES = ["Hidden_High_Sugar", "Major_Allergen", "Synthetic_Additive"]

def augment_corpus(samples, n_repeat=45):
    rng = np.random.default_rng(42)
    texts, labels = [], []
    noise_tokens = ["", " ekstrak alami", " komposisi:", " (mengandung sulfit)", " air", " bumbu rempah"]
    for _ in range(n_repeat):
        for txt, lbl in samples:
            words = txt.split(", ")
            rng.shuffle(words)
            noisy_txt = ", ".join(words) + rng.choice(noise_tokens)
            texts.append(noisy_txt.lower())
            labels.append(lbl)
    return texts, np.array(labels, dtype=np.int64)

def run_matapangan_pipeline():
    os.makedirs("outputs", exist_ok=True)
    texts, Y = augment_corpus(SAMPLES, n_repeat=50)
    X_train_txt, X_test_txt, Y_train, Y_test = train_test_split(
        texts, Y, test_size=0.25, random_state=42
    )

    # Character + Word N-gram TF-IDF (Tahan terhadap typo OCR pada kemasan)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=600)
    X_train = vectorizer.fit_transform(X_train_txt).toarray().astype(np.float32)
    X_test = vectorizer.transform(X_test_txt).toarray().astype(np.float32)

    # Compact Neural MLP Classifier (Cocok untuk ekspor ONNX & INT8 Quantization)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
    mlp.fit(X_train, Y_train)

    Y_pred_fp32 = mlp.predict(X_test)
    f1_fp32 = f1_score(Y_test, Y_pred_fp32, average="macro")
    h_loss = hamming_loss(Y_test, Y_pred_fp32)

    print("=== EVALUASI MULTI-LABEL KLASIFIKASI KOMPOSISI ===")
    print(f"Macro F1-Score (FP32): {f1_fp32:.4f} | Hamming Loss: {h_loss:.4f}")
    print(classification_report(Y_test, Y_pred_fp32, target_names=LABEL_NAMES, zero_division=0))

    # Ekspor ke ONNX FP32
    fp32_path = "outputs/matapangan_fp32.onnx"
    int8_path = "outputs/matapangan_int8.onnx"
    initial_type = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
    onnx_fp32 = convert_sklearn(mlp, initial_types=initial_type, target_opset=15)
    with open(fp32_path, "wb") as f:
        f.write(onnx_fp32.SerializeToString())

    # Dynamic Quantization FP32 -> INT8 (Apple CoreML / Edge Optimization)
    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        weight_type=QuantType.QUInt8
    )

    joblib.dump(vectorizer, "outputs/tfidf_vectorizer.pkl")

    # Benchmark Ukuran & Latensi FP32 vs INT8
    def benchmark_onnx(model_path, sample_arr, n_runs=1000):
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        for _ in range(50):
            sess.run(None, {"float_input": sample_arr})
        t0 = time.perf_counter()
        for _ in range(n_runs):
            out = sess.run(None, {"float_input": sample_arr})
        lat_ms = ((time.perf_counter() - t0) / n_runs) * 1000
        size_kb = os.path.getsize(model_path) / 1024
        return size_kb, lat_ms, out[0]

    size_fp32, lat_fp32, _ = benchmark_onnx(fp32_path, X_test[:1])
    size_int8, lat_int8, _ = benchmark_onnx(int8_path, X_test[:1])

    # Cek konsistensi prediksi FP32 vs INT8 di seluruh test set
    sess_int8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    pred_int8_all = sess_int8.run(None, {"float_input": X_test})[0]
    f1_int8 = f1_score(Y_test, pred_int8_all, average="macro")

    print("=== BENCHMARK EDGE QUANTIZATION (FP32 vs INT8) ===")
    print(f"ONNX FP32 -> Size: {size_fp32:.2f} KB | Latency: {lat_fp32:.4f} ms | Macro F1: {f1_fp32:.4f}")
    print(f"ONNX INT8 -> Size: {size_int8:.2f} KB (-{(1 - size_int8/size_fp32)*100:.1f}%) | Latency: {lat_int8:.4f} ms | Macro F1: {f1_int8:.4f}")

    # Visualisasi Perbandingan FP32 vs INT8 untuk PDF Portofolio
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(["ONNX FP32", "ONNX INT8 (Quantized)"], [size_fp32, size_int8], color=["#8e8e93", "#34c759"])
    ax[0].set_title("Model Footprint (KB) - Lower is Better", fontweight="bold")
    ax[0].set_ylabel("Size (KB)")

    ax[1].bar(["ONNX FP32", "ONNX INT8 (Quantized)"], [f1_fp32, f1_int8], color=["#8e8e93", "#007aff"])
    ax[1].set_ylim(0, 1.1)
    ax[1].set_title("Macro F1-Score Retention After INT8", fontweight="bold")
    ax[1].set_ylabel("Macro F1")

    plt.tight_layout()
    plt.savefig("outputs/quantization_benchmark.png", dpi=300)
    print("Grafik kuantisasi tersimpan di outputs/quantization_benchmark.png")

if __name__ == "__main__":
    run_matapangan_pipeline()
