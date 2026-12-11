
import os
import json
import re
import numpy as np
from flask import Flask, request, render_template, jsonify
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

# Model configuration
MODEL_PATH = 'models/plant_disease_model.keras'
CLASS_INDICES_PATH = 'models/class_indices.json'

IMG_HEIGHT = 224
IMG_WIDTH = 224

# Load trained model
model = None

if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print("Model file not found.")

# Load class names
class_names = {}

if os.path.exists(CLASS_INDICES_PATH):
    try:
        with open(CLASS_INDICES_PATH, 'r') as f:
            indices = json.load(f)

        class_names = {int(v): k for k, v in indices.items()}
        print("Class indices loaded successfully.")

    except Exception as e:
        print(f"Error loading class indices: {e}")
else:
    print("Class indices file not found.")


# Normalize disease names for matching
def normalize_name(name):
    name = name.lower()
    name = name.replace('___', ' ')
    name = name.replace('_', ' ')
    name = name.replace(',', '')
    name = re.sub(r'\s+', ' ', name)
    return name.strip()


# Disease symptoms and prevention information
def get_disease_info(disease):

    disease_key = normalize_name(disease)

    disease_info = {

        "apple cedar apple rust": {
            "symptoms": "Orange or yellow spots may appear on apple leaves. Severe infections can cause leaf damage and early leaf drop.",
            "prevention": "Remove nearby infected juniper plants where appropriate, improve air circulation, and use recommended fungicides when necessary."
        },

        "tomato early blight": {
            "symptoms": "Dark brown spots with circular rings appear on older leaves. Infected leaves may turn yellow and fall.",
            "prevention": "Remove infected leaves, avoid overhead watering, rotate crops, and maintain proper spacing between plants."
        },

        "potato late blight": {
            "symptoms": "Dark, water-soaked patches appear on leaves. White fungal growth may develop in humid conditions.",
            "prevention": "Use certified disease-free seed potatoes, remove infected plants, avoid wet foliage, and use recommended fungicides."
        },

        "grape black rot": {
            "symptoms": "Brown circular spots appear on leaves. Grapes may develop dark lesions and become shriveled.",
            "prevention": "Remove infected berries and leaves, prune plants to improve air circulation, and use recommended fungicides."
        },

        "pepper bell bacterial spot": {
            "symptoms": "Small dark, water-soaked spots appear on leaves and fruits. Leaves may turn yellow and fall.",
            "prevention": "Use disease-free seeds, avoid overhead irrigation, remove infected plant material, and rotate crops."
        }
    }

    return disease_info.get(disease_key, {
        "symptoms": "Specific symptom information is not available for this detected disease.",
        "prevention": "Remove severely infected plant material, maintain good air circulation, avoid excessive moisture, and consult a local agricultural expert."
    })


# Prepare uploaded image
def prepare_image(img_file):

    img = Image.open(img_file)

    if img.mode != 'RGB':
        img = img.convert('RGB')

    img = img.resize((IMG_WIDTH, IMG_HEIGHT))

    img_array = np.array(img)
    img_array = img_array / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# Home page
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


# Disease prediction
@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:

        # Prepare image
        img_array = prepare_image(file)

        # Check model availability
        if model is None:

            return jsonify({
                'error': 'Trained model is not loaded. Please check the model file and Python environment.',
                'mock_mode': True
            }), 500

        # Model prediction
        predictions = model.predict(img_array, verbose=0)

        predicted_class_index = int(np.argmax(predictions, axis=1)[0])
        confidence = float(np.max(predictions))

        # Get predicted disease
        predicted_disease_name = class_names.get(
            predicted_class_index,
            "Unknown Disease"
        )

        # Format disease name
        display_disease = predicted_disease_name.replace(
            '___', ' - '
        ).replace('_', ' ').replace(',', '')

        # Check confidence
        if confidence < 0.50:

            return jsonify({
                'disease': 'Not Recognized or Low Confidence',
                'confidence': f"{confidence * 100:.2f}%",
                'symptoms': 'The image could not be classified confidently.',
                'prevention': 'Upload a clear image of a single plant leaf with good lighting.'
            })

        # Get disease information
        info = get_disease_info(predicted_disease_name)

        # Return prediction and information
        return jsonify({
            'disease': display_disease,
            'confidence': f"{confidence * 100:.2f}%",
            'symptoms': info['symptoms'],
            'prevention': info['prevention'],
            'mock_mode': False
        })

    except Exception as e:

        return jsonify({
            'error': str(e)
        }), 500


if __name__ == '__main__':
    app.run(debug=True)
