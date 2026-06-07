import cv2
import numpy as np
import os

# =========================
# PATH
# =========================
input_folder = "dataset_roi"
output_folder = "dataset_mask_edge_fix"

os.makedirs(output_folder, exist_ok=True)

# =========================
# PROSES
# =========================
for label in os.listdir(input_folder):

    input_path = os.path.join(input_folder, label)
    output_path = os.path.join(output_folder, label)

    os.makedirs(output_path, exist_ok=True)

    for file in os.listdir(input_path):

        img_path = os.path.join(input_path, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        # =========================
        # RESIZE
        # =========================
        img = cv2.resize(img, (224,224))

        # =========================
        # GRAYSCALE
        # =========================
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # =========================
        # CLAHE
        # =========================
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8,8)
        )

        gray = clahe.apply(gray)

        # =========================
        # MASKING (lebih rendah)
        # =========================
        mask = np.zeros_like(gray)

        # polygon baru
        points = np.array([
            [0, 0],
            [224, 0],
            [224, 185],
            [0, 210]
        ])

        cv2.fillPoly(mask, [points], 255)

        masked = cv2.bitwise_and(gray, gray, mask=mask)

        # =========================
        # BLUR
        # =========================
        blur = cv2.GaussianBlur(masked, (3,3), 0)

        # =========================
        # EDGE RINGAN
        # =========================
        edges = cv2.Canny(
            blur,
            30,
            80
        )

        # =========================
        # COMBINE
        # =========================
        combined = cv2.addWeighted(
            masked,
            0.85,
            edges,
            0.15,
            0
        )

        # =========================
        # SAVE
        # =========================
        save_path = os.path.join(output_path, file)

        cv2.imwrite(save_path, combined)

print("🔥 FIX selesai!")