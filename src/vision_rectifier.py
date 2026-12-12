import os
import cv2
import numpy as np

def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect

def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

def enhance_label_readability(warped: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced, None, h=10, templateWindowSize=7, searchWindowSize=21)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(denoised, -1, sharpen_kernel)

def generate_and_rectify_sample():
    os.makedirs("outputs", exist_ok=True)
    # 1. Buat label kemasan produk lokal realistis
    label = np.full((320, 620, 3), 235, dtype=np.uint8)
    cv2.rectangle(label, (12, 12), (608, 308), (40, 40, 40), 3)
    lines = [
        "KOMPOSISI / INGREDIENTS:",
        "Tepung Terigu (Gluten), Minyak Nabati,",
        "Maltodekstrin, Sirup Fruktosa Tinggi,",
        "Susu Bubuk Skim, Kacang Tanah Panggang,",
        "Penguat Rasa Mononatrium Glutamat (MSG),",
        "Lesitin Kedelai, Perisa Sintetik, Garam."
    ]
    y = 55
    for idx, text in enumerate(lines):
        font_scale = 0.72 if idx == 0 else 0.58
        thickness = 2 if idx == 0 else 1
        cv2.putText(label, text, (28, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (25, 25, 25), thickness)
        y += 42

    # 2. Simulasikan distorsi kamera smartphone (miring, redup, Gaussian noise)
    canvas = np.full((500, 800, 3), 65, dtype=np.uint8)
    src_pts = np.array([[0, 0], [620, 0], [620, 320], [0, 320]], dtype="float32")
    dst_pts = np.array([[130, 75], [690, 115], [645, 425], [85, 395]], dtype="float32")
    M_distort = cv2.getPerspectiveTransform(src_pts, dst_pts)
    skewed = cv2.warpPerspective(label, M_distort, (800, 500), borderValue=(65, 65, 65))
    
    # Redupkan pencahayaan & tambah noise sensor
    low_light = (skewed.astype(np.float32) * 0.55 + np.random.normal(0, 8, skewed.shape)).clip(0, 255).astype(np.uint8)

    # 3. Jalankan Pipeline Pemulihan (Perspective Rectification + CLAHE)
    rectified = four_point_transform(low_light, dst_pts)
    enhanced = enhance_label_readability(rectified)
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    # Hitung metrik ketajaman (Variance of Laplacian) sebelum vs sesudah
    sharp_before = cv2.Laplacian(cv2.cvtColor(low_light, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    sharp_after = cv2.Laplacian(enhanced, cv2.CV_64F).var()

    # Simpan visualisasi perbandingan berdampingan untuk PDF Portofolio
    before_resized = cv2.resize(low_light, (450, 280))
    after_resized = cv2.resize(enhanced_bgr, (450, 280))
    cv2.putText(before_resized, f"RAW CAPTURE (Sharpness: {sharp_before:.1f})", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 120, 255), 2)
    cv2.putText(after_resized, f"RECTIFIED + CLAHE (Sharpness: {sharp_after:.1f})", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 200, 80), 2)
    comparison = np.hstack([before_resized, after_resized])

    cv2.imwrite("outputs/vision_rectification_comparison.png", comparison)
    print(f"[Vision Rectifier] Sharpness meningkat dari {sharp_before:.2f} -> {sharp_after:.2f} (+{((sharp_after/sharp_before)-1)*100:.1f}%)")
    print("Gambar perbandingan tersimpan di outputs/vision_rectification_comparison.png")

if __name__ == "__main__":
    generate_and_rectify_sample()
