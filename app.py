from flask import Flask, render_template, request, jsonify, url_for
import os
import uuid
from werkzeug.utils import secure_filename
from datetime import datetime
import json
import random

app = Flask(__name__)
app.config['SECRET_KEY'] = 'combustion-classifier-secret-key'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'webp'}

# Buat folder upload jika belum ada
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# File untuk menyimpan history
HISTORY_FILE = 'classification_history.json'

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f)

def get_statistics():
    history = load_history()
    total = len(history)
    bagus = sum(1 for item in history if item['label'] == 'Bagus')
    tidak_bagus = total - bagus
    
    return {
        'total': total,
        'bagus': bagus,
        'tidak_bagus': tidak_bagus
    }

def simulate_classification(image_path):
    """
    Simulasi klasifikasi untuk demo
    Di production, ganti dengan model AI sesungguhnya
    """
    # Simulasi confidence score antara 0.3 - 0.95
    confidence = random.uniform(0.3, 0.95)
    label = "Bagus" if confidence >= 0.5 else "Tidak Bagus"
    
    return {
        'label': label,
        'confidence': confidence,
        'confidence_percent': round(confidence * 100, 1)
    }

@app.route('/')
def index():
    stats = get_statistics()
    return render_template('index.html', stats=stats)

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and classification"""
    
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diupload'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'File tidak valid'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Format file tidak didukung. Gunakan JPG, PNG, atau WEBP'}), 400
    
    try:
        # Generate unique filename
        original_filename = secure_filename(file.filename)
        ext = original_filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save file
        file.save(filepath)
        
        # Klasifikasi gambar
        result = simulate_classification(filepath)
        
        # Simpan ke history
        history = load_history()
        history.append({
            'filename': unique_filename,
            'original_filename': original_filename,
            'label': result['label'],
            'confidence': result['confidence'],
            'timestamp': datetime.now().isoformat()
        })
        save_history(history)
        
        # Update statistik
        stats = get_statistics()
        
        return jsonify({
            'success': True,
            'image_url': url_for('static', filename=f'uploads/{unique_filename}'),
            'prediction': result,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({'error': f'Terjadi kesalahan: {str(e)}'}), 500

@app.route('/clear-history', methods=['POST'])
def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    
    # Hapus juga file gambar (opsional)
    # for file in os.listdir(app.config['UPLOAD_FOLDER']):
    #     os.remove(os.path.join(app.config['UPLOAD_FOLDER'], file))
    
    return jsonify({'success': True, 'stats': get_statistics()})

if __name__ == '__main__':
    app.run(debug=True, port=5000)