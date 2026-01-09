from flask import Flask, render_template, request, jsonify
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from torchvision import models
import cv2
import base64

# --- Inisialisasi Flask App ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Setup device dan model ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = models.resnet50(weights=None)

# Coba beberapa struktur fc agar sesuai model kamu
try:
    # Struktur yang sama persis dengan model training
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.5),
        torch.nn.Linear(model.fc.in_features, 4)  # 4 = len(class_names)
    )

    state_dict = torch.load('model/best_resnet50.pth', map_location=device)
    model.load_state_dict(state_dict, strict=True)
    print("✅ Model loaded successfully (Dropout + Linear, matched training structure)")

except Exception as e1:
    print(f"❌ Load error: {e1}")


model = model.to(device)
missing, unexpected = model.load_state_dict(
    torch.load('model/best_resnet50.pth', map_location=device),
    strict=False
)
print("⚠️ Missing keys:", missing)
print("⚠️ Unexpected keys:", unexpected)

model.eval()

# --- Label urutan output ---
# labels = ['Ischaemia', 'Infection', 'None', 'Both']
labels = ['Both', 'Infection', 'Ischaemia', 'None']

# --- Transformasi gambar sesuai input model ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- Fungsi Grad-CAM ---
def generate_gradcam(model, input_tensor, target_layer, device):
    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_backward_hook(backward_hook)

    # Forward
    output = model(input_tensor)
    pred_class = output.argmax(dim=1)

    # Backward
    model.zero_grad()
    output[0, pred_class].backward()

    # Ambil data grad dan activation
    grads_val = gradients[0]
    activations_val = activations[0]

    weights = grads_val.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations_val).sum(dim=1, keepdim=True))

    # Resize ke ukuran input
    cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)

    # Gabungkan heatmap dengan gambar asli
    img = input_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min())
    img = np.uint8(255 * img)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)

    # Lepas hook
    handle_forward.remove()
    handle_backward.remove()

    return overlay, int(pred_class.item())

# --- Halaman utama ---
@app.route('/')
@app.route('/index.html')
def index():
    return render_template('index.html')

# --- Endpoint prediksi utama ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    try:
        # Baca gambar dan ubah ke tensor
        img = Image.open(filepath).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Prediksi model
        with torch.no_grad():
            output = model(img_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            predicted_class = labels[predicted_idx.item()]
            confidence = round(float(confidence.item()) * 100, 2)

        # Grad-CAM asli dari model
        try:
            target_layer = model.layer4[-1]
            gradcam_img, _ = generate_gradcam(model, img_tensor, target_layer, device)

            if gradcam_img is not None:
                _, buffer = cv2.imencode('.png', gradcam_img)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
            else:
                img_base64 = None
        except Exception as e:
            print(f"Grad-CAM generation failed: {e}")
            img_base64 = None

        # Buat respons JSON
        response = {
            "label": predicted_class,
            "type": predicted_class.lower(),
            "confidence": confidence,
            "message": get_message(predicted_class),
            "gradcam": img_base64
        }
        return jsonify(response)

    except Exception as e:
        print(f"Error prediksi: {e}")
        # return jsonify({"error": f"Prediction error: {str(e)}"}), 500
        # Buat respons JSON
        response = {
            "label": predicted_class,
            "type": predicted_class.lower(),
            "confidence": confidence,
            "message": get_message(predicted_class),
            "gradcam": img_base64
        }
        return jsonify(response)
    

    
    

# --- Pesan hasil ---
def get_message(predicted_class):
    messages = {
        'None': '✅ Pasien teridentifikasi None',
        'Infection': '⚠️ Pasien teridentifikasi Infection',
        'Ischaemia': '⚠️ Pasien teridentifikasi Ischaemia',
        'Both': '⚠️ Pasien teridentifikasi Both (Infection and Ischaemia)'
    }
    return messages.get(predicted_class, 'Hasil deteksi tidak diketahui')

# --- Jalankan Flask ---
if __name__ == '__main__':
    app.run(debug=True)
