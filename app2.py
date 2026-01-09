from flask import Flask, render_template, request
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from torchvision import models

# Inisialisasi Flask App
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

# Buat uploads folder jika belum ada
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = models.resnet50(weights=None)

try:
    model.fc = torch.nn.Sequential(
        torch.nn.Linear(model.fc.in_features, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 4)
    )
    model.load_state_dict(torch.load('model/best_resnet50.pth', map_location=device), strict=False)
    print("Model loaded successfully with Sequential(Linear-ReLU-Linear)")
except Exception as e1:
    print(f"Opsi 1 gagal: {e1}")
    try:
        model.fc = torch.nn.Sequential(
            torch.nn.Linear(model.fc.in_features, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(512, 4)
        )
        model.load_state_dict(torch.load('model/best_resnet50.pth', map_location=device), strict=False)
        print("Model loaded successfully with Sequential(Linear-ReLU-Dropout-Linear)")
    except Exception as e2:
        print(f"Opsi 2 gagal: {e2}")
        try:
            model.fc = torch.nn.Sequential(
                torch.nn.Linear(model.fc.in_features, 256),
                torch.nn.Linear(256, 4)
            )
            model.load_state_dict(torch.load('model/best_resnet50.pth', map_location=device), strict=False)
            print("Model loaded successfully with Sequential(Linear-Linear)")
        except Exception as e3:
            print(f"Opsi 3 gagal: {e3}")
            print("Semua opsi gagal. Cek struktur model di best_resnet50.pth")

model = model.to(device)
model.eval()

labels = ['Ischaemia', 'Infection', 'None', 'Both']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/index.html')
def index_html():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return {"error": "No file provided"}, 400

    file = request.files['file']
    if file.filename == '':
        return {"error": "No file selected"}, 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    try:
        img = Image.open(filepath).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            predicted_class = labels[predicted_idx.item()]
            confidence = float(confidence.item()) * 100

        return {
            "label": predicted_class,
            "confidence": f'{confidence:.2f}%'
        }
    except Exception as e:
        return {"error": f'Error prediksi: {str(e)}'}, 500

if __name__ == '__main__':
    app.run(debug=True)
