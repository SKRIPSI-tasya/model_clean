import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import shutil
import random
import numpy as np
import tensorflow as tf

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from tensorflow.keras.applications import ResNet50

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import Dropout

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

# =========================================
# CONFIG
# =========================================
input_folder = "dataset_mask_edge_fix"
split_folder = "dataset_split"

class_names = ["aus", "normal"]

img_size = 224
batch_size = 8
epochs = 20

train_ratio = 0.8

# =========================================
# HAPUS SPLIT LAMA
# =========================================
if os.path.exists(split_folder):
    shutil.rmtree(split_folder)

# =========================================
# BUAT FOLDER SPLIT
# =========================================
for split in ["train", "val"]:

    for label in class_names:

        os.makedirs(
            os.path.join(split_folder, split, label),
            exist_ok=True
        )

# =========================================
# SPLIT DATASET
# =========================================
print("🔥 Splitting dataset...\n")

for label in class_names:

    folder = os.path.join(input_folder, label)

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]

    random.shuffle(files)

    split_idx = int(len(files) * train_ratio)

    train_files = files[:split_idx]
    val_files   = files[split_idx:]

    # TRAIN
    for f in train_files:

        shutil.copy(
            os.path.join(folder, f),

            os.path.join(
                split_folder,
                "train",
                label,
                f
            )
        )

    # VAL
    for f in val_files:

        shutil.copy(
            os.path.join(folder, f),

            os.path.join(
                split_folder,
                "val",
                label,
                f
            )
        )

print("✅ Split selesai!\n")

# =========================================
# PREPROCESS FUNCTION
# =========================================
def preprocess_image(img):

    # resize
    img = cv2.resize(img, (img_size, img_size))

    # normalize
    img = img.astype(np.float32) / 255.0

    return img

# =========================================
# LOAD DATA
# =========================================
def load_dataset(folder_path):

    data = []
    labels = []

    for label, class_name in enumerate(class_names):

        class_folder = os.path.join(folder_path, class_name)

        for file in os.listdir(class_folder):

            img_path = os.path.join(class_folder, file)

            img = cv2.imread(img_path)

            if img is None:
                continue

            img = preprocess_image(img)

            data.append(img)
            labels.append(label)

    return np.array(data), np.array(labels)

# =========================================
# LOAD TRAIN & VAL
# =========================================
print("🔥 Loading dataset...\n")

X_train, y_train = load_dataset(
    os.path.join(split_folder, "train")
)

X_val, y_val = load_dataset(
    os.path.join(split_folder, "val")
)

print("Train :", len(X_train))
print("Val   :", len(X_val))

print("\nDistribusi Train :", np.bincount(y_train))
print("Distribusi Val   :", np.bincount(y_val))

# =========================================
# AUGMENTATION
# =========================================
datagen = ImageDataGenerator(

    zoom_range=0.05,

    brightness_range=[0.7, 1.3]

)

# =========================================
# RESNET50
# =========================================
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(img_size, img_size, 3)
)

# =========================================
# FREEZE SEBAGIAN
# =========================================
for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    layer.trainable = True

# =========================================
# HEAD
# =========================================
x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(128, activation='relu')(x)

x = Dropout(0.4)(x)

outputs = Dense(
    len(class_names),
    activation='softmax'
)(x)

model = Model(
    inputs=base_model.input,
    outputs=outputs
)

# =========================================
# COMPILE
# =========================================
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================================
# EARLY STOPPING
# =========================================
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)

# =========================================
# TRAINING
# =========================================
print("\n🔥 Training dimulai...\n")

history = model.fit(
    datagen.flow(
        X_train,
        y_train,
        batch_size=batch_size
    ),

    validation_data=(X_val, y_val),

    epochs=epochs,

    callbacks=[early_stop]
)

# =========================================
# EVALUATION
# =========================================
loss, accuracy = model.evaluate(X_val, y_val)

print(f"\n🔥 Accuracy: {accuracy:.4f}")

# =========================================
# PREDICTION
# =========================================
y_pred = model.predict(X_val)

y_pred_classes = np.argmax(y_pred, axis=1)

# =========================================
# CONFUSION MATRIX
# =========================================
cm = confusion_matrix(
    y_val,
    y_pred_classes
)

print("\nConfusion Matrix:")
print(cm)

# =========================================
# CLASSIFICATION REPORT
# =========================================
report = classification_report(
    y_val,
    y_pred_classes,
    target_names=class_names
)

print("\nClassification Report:")
print(report)

# =========================================
# SAVE MODEL
# =========================================
model.save("resnet50_keausan_fix.keras")

print("\n✅ Model berhasil disimpan!")