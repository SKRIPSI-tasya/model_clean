import os
import base64
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from tf_keras.models import load_model, Model
from tf_keras.applications.resnet50 import preprocess_input

# Matikan log warning berlebih dari TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

app = Flask(__name__)

# Konfigurasi CORS manual agar API bisa diakses dari frontend mana saja
@app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Path Model
MODEL_PATH = "resnet50_keausan_new.keras"
model = None
grad_model = None
class_names = ["aus", "normal", "bocor"]
img_size = 224

def get_gradcam_model(model_inst):
    """Mencari layer conv terakhir dan membuat model Grad-CAM"""
    last_conv_layer = None
    for layer in reversed(model_inst.layers):
        if len(layer.output_shape) == 4:
            last_conv_layer = layer.name
            break
            
    if last_conv_layer is None:
        raise ValueError("Tidak ditemukan Convolutional Layer (4D output) pada model!")
        
    print(f"[+] Grad-CAM Last Conv Layer ditemukan: {last_conv_layer}")
    return Model(
        [model_inst.inputs],
        [model_inst.get_layer(last_conv_layer).output, model_inst.output]
    )

# Load Model secara Global pada saat inisialisasi API
try:
    print(f"[*] Memuat model dari {MODEL_PATH}...")
    model = load_model(MODEL_PATH)
    grad_model = get_gradcam_model(model)
    print("[+] Model & Grad-CAM berhasil dimuat!")
except Exception as e:
    print(f"[-] Gagal memuat model: {str(e)}")

def predict_and_gradcam(img_bytes):
    # Decode bytes menjadi OpenCV image
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File gambar tidak valid atau rusak.")

    original = img.copy()

    # Preprocessing gambar (sama seperti pada test.py)
    img_resized = cv2.resize(img, (img_size, img_size))
    img_blur = cv2.GaussianBlur(img_resized, (3, 3), 0)
    img_input = preprocess_input(img_blur)
    img_input = np.expand_dims(img_input, axis=0)

    # Jalankan prediksi dan dapatkan output convolutional layer untuk Grad-CAM
    with tf.GradientTape() as tape:
        inputs = tf.convert_to_tensor(img_input)
        tape.watch(inputs)
        conv_outputs, predictions = grad_model(inputs)
        
        predicted_class = np.argmax(predictions[0])
        loss = predictions[:, predicted_class]

    # Hitung gradient dari target class terhadap output conv layer
    grads = tape.gradient(loss, conv_outputs)
    
    # Hitung bobot rata-rata gradient (pooled gradients)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    
    # Hitung weighted sum dari conv outputs untuk heatmap
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalisasi heatmap
    heatmap = np.maximum(heatmap, 0)
    max_val = np.max(heatmap)
    if max_val > 0:
        heatmap /= max_val
        
    # Konversi ke numpy array jika masih tensor
    if hasattr(heatmap, 'numpy'):
        heatmap = heatmap.numpy()
    heatmap = np.array(heatmap, dtype=np.float32)
    
    # Resize heatmap agar sesuai dengan dimensi gambar original
    heatmap = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    
    # Terapkan colormap JET (biru ke merah)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Gabungkan gambar asli dengan heatmap
    overlay = cv2.addWeighted(original, 0.6, heatmap_colored, 0.4, 0)

    # Tambahkan label hasil prediksi pada gambar Grad-CAM
    label = class_names[predicted_class]
    confidence = float(predictions[0][predicted_class])
    text = f"{label} ({confidence:.2f})"
    cv2.putText(
        overlay,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Encode gambar hasil Grad-CAM ke format base64
    _, buffer = cv2.imencode('.jpg', overlay)
    gradcam_base64 = base64.b64encode(buffer).decode('utf-8')

    # Struktur persentase prediksi untuk setiap kelas
    predictions_pct = {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))}

    return label, confidence, predictions_pct, gradcam_base64

@app.route('/', methods=['GET'])
def index():
    """Health check endpoint"""
    return jsonify({
        'status': 'active',
        'message': 'API Klasifikasi Keausan ResNet50 & Grad-CAM',
        'classes': class_names,
        'model_loaded': model is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint untuk menerima file gambar dan mengembalikan hasil klasifikasi + Grad-CAM"""
    if model is None or grad_model is None:
        return jsonify({
            'success': False,
            'message': 'Model belum termuat dengan benar di server.'
        }), 500

    img_bytes = None

    # Mendukung input berupa JSON (Base64) maupun multipart/form-data (File Upload)
    if request.is_json:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'message': 'Payload JSON harus memiliki key "image" berisi string base64.'
            }), 400
        
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]
            
        try:
            img_bytes = base64.b64decode(image_data)
        except Exception:
            return jsonify({
                'success': False,
                'message': 'Format string base64 tidak valid.'
            }), 400
    else:
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'message': 'File gambar harus diunggah dengan key "image".'
            }), 400
        file = request.files['image']
        if file.filename == '':
            return jsonify({
                'success': False,
                'message': 'Nama file kosong atau tidak valid.'
            }), 400
        img_bytes = file.read()

    try:
        label, confidence, predictions_pct, gradcam_base64 = predict_and_gradcam(img_bytes)
        
        return jsonify({
            'success': True,
            'class': label,
            'confidence': confidence,
            'predictions': predictions_pct,
            'gradcam_img': f"data:image/jpeg;base64,{gradcam_base64}"
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Terjadi kesalahan saat memproses gambar: {str(e)}'
        }), 500

if __name__ == '__main__':
    # Jalankan server API pada port 5000
    app.run(host='0.0.0.0', port=5000, debug=False)
