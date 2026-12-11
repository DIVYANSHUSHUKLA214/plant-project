# 🌱 Plant Disease Detection System

An AI-powered web application that detects plant diseases from leaf images using Deep Learning and TensorFlow. Built with Flask, this system provides disease predictions along with confidence scores to help users understand plant health.

## 🚀 Features

- Upload plant leaf images for disease detection.
- AI-based plant disease classification.
- Prediction confidence score.
- Detected plant and disease information.
- Disease symptoms and analysis.
- Simple and user-friendly web interface.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Model Architecture:** MobileNetV2 (Transfer Learning)
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Image Processing:** Pillow

## 📂 Project Structure

```text
plant_project/
│
├── models/
│   ├── plant_disease_model.keras
│   └── class_indices.json
│
├── static/
├── templates/
│
├── app.py
├── train_model.py
├── train_model.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.8–3.11
- pip (Python package manager)

### 1. Clone the Repository

```bash
git clone https://github.com/DIVYANSHUSHUKLA214/plant_project.git
```

### 2. Navigate to the Project Directory

```bash
cd plant_project
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Flask application:

```bash
python app.py
```

Open your browser and visit:

http://127.0.0.1:5000/

## 🧠 Model Training

This project uses Transfer Learning with MobileNetV2 for plant disease classification.

### 1. Prepare the Dataset

Create a dataset folder with training and validation images organized by disease class.

```text
dataset/
├── train/
│   ├── Tomato___Healthy/
│   └── Tomato___Late_blight/
│
└── valid/
    ├── Tomato___Healthy/
    └── Tomato___Late_blight/
```

### 2. Train the Model

Run:

```bash
python train_model.py
```

The training script generates the trained model and class mapping files in the models directory.

- `plant_disease_model.keras` – Trained TensorFlow model.
- `class_indices.json` – Mapping between output classes and disease names.

### 3. Run the Application Again

After training, start the Flask application using:

```bash
python app.py
```

**Note:** The application requires the trained model and class mapping file to perform actual predictions. Any fallback or mock prediction behavior depends on the implementation in `app.py`.

## 🎯 Project Objective

The objective of this project is to demonstrate the application of Artificial Intelligence and Deep Learning in agriculture by identifying plant diseases through leaf image classification.

## 👨‍💻 Author

**Divyanshu Shukla**

B.Tech Computer Science and Engineering

