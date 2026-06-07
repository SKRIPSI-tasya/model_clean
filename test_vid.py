import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import tensorflow as tf

from collections import Counter
from tensorflow.keras.models import load_model

# =========================================
# LOAD MODEL
# =========================================
model = load_model("resnet50_keausan_new.keras")

class_names = ["aus", "normal","bocor"]

img_size = 224

# =========================================
# VIDEO
# =========================================
video_path = "video_split/part_3.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Video gagal dibuka!")
    exit()

# =========================================
# PREPROCESS
# =========================================
def preprocess_image(frame):

    # resize
    img = cv2.resize(frame, (img_size, img_size))

    # grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )

    gray = clahe.apply(gray)

    # blur
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    # edge ringan
    edges = cv2.Canny(gray, 30, 80)

    # combine
    combined = cv2.addWeighted(
        gray,
        0.75,
        edges,
        0.25,
        0
    )

    # convert 3 channel
    combined = cv2.cvtColor(
        combined,
        cv2.COLOR_GRAY2BGR
    )

    # normalize
    combined = combined.astype(np.float32) / 255.0

    return combined

# =========================================
# SIMPAN HASIL FRAME
# =========================================
results = []

# =========================================
# LOOP VIDEO
# =========================================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    original = frame.copy()

    # =====================================
    # PREPROCESS
    # =====================================
    processed = preprocess_image(frame)

    img_input = np.expand_dims(
        processed,
        axis=0
    )

    # =====================================
    # PREDIKSI
    # =====================================
    prediction = model.predict(
        img_input,
        verbose=0
    )

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction)

    label = class_names[predicted_class]

    # =====================================
    # VOTING
    # hanya confidence tinggi
    # =====================================
    if confidence > 0.70:
        results.append(label)

    # =====================================
    # TAMPILKAN
    # =====================================
    text = f"{label} ({confidence:.2f})"

    cv2.putText(
        original,
        text,
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow(
        "Video Detection",
        original
    )

    # tekan q untuk keluar
    key = cv2.waitKey(1)

    if key == ord('q'):
        break

# =========================================
# RELEASE
# =========================================
cap.release()

cv2.destroyAllWindows()

# =========================================
# HASIL AKHIR VIDEO
# =========================================
print("\n🔥 HASIL FRAME TERPILIH")

print(results)

# =========================================
# VOTING FINAL
# =========================================
if len(results) > 0:

    counter = Counter(results)

    final_result = counter.most_common(1)[0]

    print("\n🔥 HASIL AKHIR VIDEO")
    print("Kelas :", final_result[0])
    print("Jumlah Frame :", final_result[1])

else:

    print("\n❌ Tidak ada frame confidence tinggi!")