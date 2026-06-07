import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from collections import Counter, deque
import matplotlib.pyplot as plt

# ==================================
# LOAD MODEL
# ==================================
model = load_model("resnet50_keausan.keras")

class_names = [
    "aus",
    "normal",
    "bocor"
]

IMG_SIZE = 224
CONF_THRESHOLD = 0.60

# ==================================
# VIDEO
# ==================================
video_path = "video_split/part_3.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video gagal dibuka")
    exit()

# ==================================
# OUTPUT VIDEO
# ==================================
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_video = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter(
    "hasil_deteksi.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps_video,
    (width, height)
)

# ==================================
# PREPROCESS
# ==================================
def preprocess_image(frame):

    img = cv2.resize(
        frame,
        (IMG_SIZE, IMG_SIZE)
    )

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )

    gray = clahe.apply(gray)

    gray = cv2.GaussianBlur(
        gray,
        (3,3),
        0
    )

    edges = cv2.Canny(
        gray,
        30,
        80
    )

    combined = cv2.addWeighted(
        gray,
        0.75,
        edges,
        0.25,
        0
    )

    combined = cv2.cvtColor(
        combined,
        cv2.COLOR_GRAY2BGR
    )

    combined = combined.astype(np.float32)/255.0

    return combined

# ==================================
# VARIABLE
# ==================================
frame_id = 0

results = []

confidence_list = []

timeline = []

uncertain_count = 0

history = deque(maxlen=5)

# ==================================
# FPS
# ==================================
tick = cv2.getTickCount()

# ==================================
# LOOP
# ==================================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_id += 1

    display = frame.copy()

    # ==================================
    # ANALISA TIAP 5 FRAME
    # ==================================
    if frame_id % 5 == 0:

        processed = preprocess_image(frame)

        img_input = np.expand_dims(
            processed,
            axis=0
        )

        pred = model.predict(
            img_input,
            verbose=0
        )[0]

        confidence = np.max(pred)

        class_id = np.argmax(pred)

        label = class_names[class_id]

        history.append(label)

        smooth_label = Counter(
            history
        ).most_common(1)[0][0]

        confidence_list.append(
            confidence
        )

        if confidence >= CONF_THRESHOLD:

            results.append(
                smooth_label
            )

            timeline.append(
                smooth_label[0].upper()
            )

        else:

            timeline.append("U")
            uncertain_count += 1

        # warna label
        if smooth_label == "normal":

            color = (0,255,0)

        elif smooth_label == "aus":

            color = (0,255,255)

        else:

            color = (0,0,255)

        text = (
            f"{smooth_label} "
            f"{confidence:.2f}"
        )

        cv2.putText(
            display,
            text,
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

    # ==================================
    # FPS
    # ==================================
    fps = cv2.getTickFrequency() / (
        cv2.getTickCount() - tick
    )

    tick = cv2.getTickCount()

    cv2.putText(
        display,
        f"FPS: {fps:.1f}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )

    out.write(display)

    cv2.imshow(
        "Real Case Detection",
        display
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==================================
# RELEASE
# ==================================
cap.release()
out.release()

cv2.destroyAllWindows()

# ==================================
# ANALISIS AKHIR
# ==================================
print("\n========== HASIL ==========")

counter = Counter(results)

normal = counter.get("normal",0)
aus = counter.get("aus",0)
bocor = counter.get("bocor",0)

total = normal + aus + bocor

if total == 0:

    print("Tidak ada frame valid")
    exit()

persen_normal = normal/total*100
persen_aus = aus/total*100
persen_bocor = bocor/total*100

avg_conf = np.mean(confidence_list)

if persen_bocor > 20:

    status = "KRITIS"

elif persen_aus > 30:

    status = "PERLU INSPEKSI"

elif persen_aus > 10:

    status = "MONITORING"

else:

    status = "NORMAL"

print(f"Frame Valid      : {total}")
print(f"Uncertain        : {uncertain_count}")

print(f"\nNormal           : {normal}")
print(f"Aus              : {aus}")
print(f"Bocor            : {bocor}")

print(f"\nNormal (%)       : {persen_normal:.2f}")
print(f"Aus (%)          : {persen_aus:.2f}")
print(f"Bocor (%)        : {persen_bocor:.2f}")

print(f"\nAvg Confidence   : {avg_conf:.3f}")

print(f"\nStatus Akhir     : {status}")

# ==================================
# GRAFIK
# ==================================
plt.figure(figsize=(8,5))

plt.bar(
    ["Normal","Aus","Bocor"],
    [normal,aus,bocor]
)

plt.title("Distribusi Frame")
plt.ylabel("Jumlah Frame")

plt.show()