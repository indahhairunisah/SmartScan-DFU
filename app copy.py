from flask import Flask, render_template, request
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from torchvision import models
import cv2
import base64
from io import BytesIO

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

def generate_gradcam(model, input_tensor, target_layer, device):
    """Generate Grad-CAM heatmap dari model"""
    try:
        # Register hook untuk mengambil aktivasi dan gradien
        activations = []
        gradients = []
        
        def forward_hook(module, input, output):
            activations.append(output.detach())
        
        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0].detach())
        
        # Attach hooks ke target layer
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)
        
        # Forward pass
        output = model(input_tensor)
        target_class = output.argmax(dim=1)
        
        # Backward pass
        model.zero_grad()
        loss = output[0, target_class[0]]
        loss.backward()
        
        # Compute Grad-CAM
        if len(activations) > 0 and len(gradients) > 0:
            activation = activations[0]
            gradient = gradients[0]
            
            # Average gradien across spatial dimensions
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            
            # Weighted sum of activations
            heatmap = (weights * activation).sum(dim=1, keepdim=True)
            heatmap = torch.relu(heatmap)
            
            # Normalize
            heatmap = heatmap.squeeze(0).squeeze(0)
            heatmap = heatmap / (heatmap.max() + 1e-8)
            heatmap = heatmap.cpu().numpy()
            
            # Resize ke 224x224
            heatmap = cv2.resize(heatmap, (224, 224))
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            
            return heatmap, int(target_class[0])
        else:
            return None, int(target_class[0])
    except Exception as e:
        print(f"Error generating Grad-CAM: {e}")
        return None, None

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

        gradcam_img = None
        try:
            # Gunakan layer 4 dari resnet sebagai target layer
            # target_layer = model.layer4[-1].conv3
            target_layer = model.layer4[-1].relu
            gradcam_img, target_idx = generate_gradcam(model, img_tensor, target_layer, device)
            
            if gradcam_img is not None:
                # Convert ke base64
                _, buffer = cv2.imencode('.png', gradcam_img)
                img_base64 = base64.b64encode(buffer).decode()
            else:
                img_base64 = None
        except Exception as e:
            print(f"Grad-CAM generation failed: {e}")
            img_base64 = None

        response = {
            "label": predicted_class,
            "confidence": f'{confidence:.2f}',
            "type": predicted_class.lower(),
            "message": get_message(predicted_class)
        }
        
        if img_base64:
            response["gradcam"] = img_base64

        return response
    except Exception as e:
        return {"error": f'Error prediksi: {str(e)}'}, 500

def get_message(predicted_class):
    messages = {
        'None': '✅ Pasien teridentifikasi None',
        'Infection': '⚠️ Pasien teridentifikasi Infection',
        'Ischaemia': '⚠️ Pasien teridentifikasi Ischaemia',
        'Both': '⚠️ Pasien teridentifikasi Both (Infection and Ischaemia)'
    }
    return messages.get(predicted_class, 'Hasil deteksi tidak diketahui')

if __name__ == '__main__':
    app.run(debug=True)
