import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import tensorflow as tf

from tf_keras.models import load_model, Model
from tf_keras.applications.resnet50 import preprocess_input

# =========================================
# LOAD MODEL
# =========================================
model = load_model("resnet50_keausan_new.keras")

class_names = ["aus", "normal","bocor"]

img_size = 224

# =========================================
# INPUT IMAGE
# =========================================
image_path = "data_test/roi_50_100IPLEX_00153_614.jpg" 


# =========================================
# LOAD IMAGE
# =========================================
img = cv2.imread(image_path)

if img is None:
    print("[ERROR] Gambar tidak ditemukan!")
    exit()

original = img.copy()

# =========================================
# PREPROCESS
# =========================================
img_resized = cv2.resize(img, (img_size, img_size))

img_blur = cv2.GaussianBlur(img_resized, (3,3), 0)

img_input = preprocess_input(img_blur)

img_input = np.expand_dims(img_input, axis=0)

# =========================================
# PREDIKSI
# =========================================
prediction = model.predict(img_input)

predicted_class = np.argmax(prediction)

confidence = np.max(prediction)

label = class_names[predicted_class]

print("\n HASIL DETEKSI")
print("Kelas      :", label)
print("Confidence :", round(float(confidence), 4))

# =========================================
# GRAD-CAM
# =========================================

# cari layer conv terakhir
last_conv_layer = None

for layer in reversed(model.layers):
    if len(layer.output_shape) == 4:
        last_conv_layer = layer.name
        break

print("Last Conv Layer:", last_conv_layer)

# model gradcam
grad_model = Model(
    [model.inputs],
    [model.get_layer(last_conv_layer).output, model.output]
)

# hitung gradient
with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(img_input)
    loss = predictions[:, predicted_class]

grads = tape.gradient(loss, conv_outputs)

# average gradient
pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

conv_outputs = conv_outputs[0]

# buat heatmap
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

heatmap = np.maximum(heatmap, 0)
heatmap /= np.max(heatmap)

# resize heatmap
heatmap = cv2.resize(heatmap, (original.shape[1], original.shape[0]))

heatmap = np.uint8(255 * heatmap)

# apply color
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# gabungkan
overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

# =========================================
# TULIS LABEL
# =========================================
text = f"{label} ({confidence:.2f})"

cv2.putText(
    overlay,
    text,
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0,255,0),
    2
)

# =========================================
# SHOW
# =========================================
cv2.imshow("Grad-CAM", overlay)

cv2.waitKey(0)
cv2.destroyAllWindows()