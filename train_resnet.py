import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models
from tensorflow.keras.applications.resnet50 import preprocess_input
import cv2
import numpy as np

# ================== PATH ==================
train_dir = "dataset_split/train"
val_dir = "dataset_split/val"
test_dir = "dataset_split/test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# ================== PREPROCESS (FIXED) ==================
def preprocess_with_edge(img):
    # resize (aman walau sudah di generator)
    img = cv2.resize(img, (224, 224))

    # 🔥 pastikan format untuk Canny
    img_uint8 = np.clip(img, 0, 255).astype(np.uint8)

    # convert ke grayscale (biar edge lebih jelas)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2GRAY)

    # edge detection
    edges = cv2.Canny(gray, 100, 200)

    # balik ke 3 channel
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # convert ke float
    img = img.astype(np.float32)
    edges = edges.astype(np.float32)

    # 🔥 gabungkan (lebih stabil)
    img = 0.8 * img + 0.2 * edges

    # preprocessing ResNet
    return preprocess_input(img)

# ================== DATA ==================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_with_edge,
    rotation_range=30,
    zoom_range=0.3,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_with_edge
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_with_edge
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# ================== MODEL ==================
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

# ================== FINE-TUNING ==================
for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    layer.trainable = True

# ================== HEAD ==================
x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)

outputs = layers.Dense(3, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=outputs)

# ================== COMPILE ==================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ================== CALLBACK ==================
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("best_model.keras", save_best_only=True)
]

# ================== TRAIN ==================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=callbacks
)

# ================== SAVE ==================
model.save("final_model.keras")

print("✅ Training selesai!")

# ================== TEST ==================
loss, acc = model.evaluate(test_data)
print("🔥 Test accuracy:", acc)  