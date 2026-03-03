import cv2
import numpy as np
import time
import matplotlib.pyplot as plt

# ======================================================
# 1. LOAD IMAGE
# ======================================================
img_ref = cv2.imread("Lurus1.jpeg")     
img_target = cv2.imread("Miring1.jpeg") 
if img_ref is None or img_target is None:
    print("Gambar tidak ditemukan!")
    exit()

h, w = img_ref.shape[:2]

# Samakan ukuran awal
img_target = cv2.resize(img_target, (w, h))

# ======================================================
# 2. METRIK EVALUASI
# ======================================================
def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)

def psnr(img1, img2):
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 100
    return 20 * np.log10(255.0 / np.sqrt(mse_val))

# ======================================================
# 3. TRANSLASI, ROTASI, SCALING (HOMOGEN)
# ======================================================
def geometric_transform(image, tx, ty, angle, scale, interpolation):
    h, w = image.shape[:2]

    theta = np.radians(angle)

    T = np.array([
        [1, 0, tx],
        [0, 1, ty],
        [0, 0, 1]
    ])

    R = np.array([
        [scale*np.cos(theta), -scale*np.sin(theta), 0],
        [scale*np.sin(theta),  scale*np.cos(theta), 0],
        [0, 0, 1]
    ])

    M = T @ R
    M_affine = M[:2, :]

    start = time.time()
    result = cv2.warpAffine(image, M_affine, (w, h), None, None, interpolation)
    comp_time = time.time() - start

    return result, comp_time

# ======================================================
# 4. AFFINE TRANSFORM (3 TITIK)
# ======================================================
def affine_transform(img, interpolation):
    pts_src = np.float32([[50,50], [w-50,50], [50,h-50]])
    pts_dst = np.float32([[30,100], [w-80,50], [80,h-30]])

    M = cv2.getAffineTransform(pts_src, pts_dst)

    start = time.time()
    result = cv2.warpAffine(img, M, (w, h), None, None, interpolation)
    comp_time = time.time() - start

    return result, comp_time

# ======================================================
# 5. PERSPEKTIF TRANSFORM (4 TITIK - REGISTRASI)
# ======================================================
def perspective_transform(img, interpolation):
    # Titik sumber (misal sudut dokumen pada gambar miring)
    pts_src = np.float32([
        [-200, -10],
        [w-10, -300],
        [w-10, h-300],
        [200, h-1]
    ])

    # Titik tujuan (bentuk persegi lurus)
    pts_dst = np.float32([
        [0, 0],
        [w-1, 0],
        [w-1, h-1],
        [0, h-1]
    ])

    M = cv2.getPerspectiveTransform(pts_src, pts_dst)

    start = time.time()
    result = cv2.warpPerspective(img, M, (w, h), None, None, interpolation)
    comp_time = time.time() - start

    return result, comp_time

# ======================================================
# 6. INTERPOLASI
# ======================================================
interpolations = {
    "Nearest": cv2.INTER_NEAREST,
    "Bilinear": cv2.INTER_LINEAR,
    "Bicubic": cv2.INTER_CUBIC
}

results = {}

# ======================================================
# 7. EKSEKUSI SEMUA TRANSFORMASI
# ======================================================

# A. Geometric Transform (Homogen)
geo_img, geo_time = geometric_transform(
    img_target, tx=20, ty=30, angle=10, scale=1.05,
    interpolation=cv2.INTER_LINEAR
)

results["Geometric"] = {
    "image": geo_img,
    "mse": mse(img_ref, geo_img),
    "psnr": psnr(img_ref, geo_img),
    "time": geo_time
}

# B. Affine Transform
aff_img, aff_time = affine_transform(img_target, cv2.INTER_LINEAR)

results["Affine"] = {
    "image": aff_img,
    "mse": mse(img_ref, aff_img),
    "psnr": psnr(img_ref, aff_img),
    "time": aff_time
}

# C. Perspective Transform (3 Interpolasi)
for name, method in interpolations.items():
    persp_img, persp_time = perspective_transform(img_target, method)

    results[f"Perspective-{name}"] = {
        "image": persp_img,
        "mse": mse(img_ref, persp_img),
        "psnr": psnr(img_ref, persp_img),
        "time": persp_time
    }


# ======================================================
# 8. TAMPILKAN HASIL EVALUASI
# ======================================================
print("\n===== HASIL EVALUASI =====")
for key in results:
    print(f"\n{key}")
    print("MSE  :", results[key]["mse"])
    print("PSNR :", results[key]["psnr"])
    print("Time :", results[key]["time"])

# ======================================================
# 9. VISUALISASI
# ======================================================
plt.figure(figsize=(15,8))

plt.subplot(2,3,1)
plt.imshow(cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB))
plt.title("Reference")
plt.axis("off")

i = 2
for key in results:
    if i > 6:
        break
    plt.subplot(2,3,i)
    plt.imshow(cv2.cvtColor(results[key]["image"], cv2.COLOR_BGR2RGB))
    plt.title(key)
    plt.axis("off")
    i += 1

plt.tight_layout()
plt.show()