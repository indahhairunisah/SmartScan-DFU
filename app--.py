from flask import Flask, render_template, request
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
import cv2
import base64

# ============================================================
# 🚀 Inisialisasi Flask App
# ============================================================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Buat folder upload jika belum ada
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# ============================================================
# ⚙️ Setup Device & Model
# ============================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = models.resnet50(weights=None)

# Coba load model dengan berbagai struktur fc agar kompatibel
try:
    model.fc = torch.nn.Sequential(
        torch.nn.Linear(model.fc.in_features, 512),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.5),
        torch.nn.Linear(512, 4)
    )
    model.load_state_dict(torch.load('model/best_resnet50.pth', map_location=device), strict=False)
    print("✅ Model loaded successfully with Sequential(Linear-ReLU-Dropout-Linear)")
except Exception as e:
    print(f"❌ Model loading failed: {e}")

model = model.to(device)
model.eval()

# Label kelas
labels = ['Ischaemia', 'Infection', 'Both', 'None']

# Transformasi gambar input
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ============================================================
# 🔥 Fungsi Grad-CAM
# ============================================================
def generate_gradcam(model, input_tensor, target_layer, device, original_image):
    """Generate Grad-CAM heatmap dengan ukuran sesuai gambar asli."""
    try:
        activations, gradients = [], []

        def forward_hook(module, input, output):
            activations.append(output.detach())

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0].detach())

        # Pasang hook
        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_backward_hook(backward_hook)

        # Forward pass
        output = model(input_tensor)
        target_class = output.argmax(dim=1)

        # Backward pass
        model.zero_grad()
        loss = output[0, target_class[0]]
        loss.backward()

        # Lepas hook
        fwd_handle.remove()
        bwd_handle.remove()

        # Jika hook berhasil
        if activations and gradients:
            activation = activations[0]
            gradient = gradients[0]
            weights = gradient.mean(dim=(2, 3), keepdim=True)

            # Gabungkan bobot & aktivasi
            heatmap = (weights * activation).sum(dim=1, keepdim=True)
            heatmap = torch.relu(heatmap)

            # Normalisasi
            heatmap = heatmap.squeeze().cpu().numpy()
            heatmap = heatmap / (heatmap.max() + 1e-8)

            # Resize ke ukuran asli
            if max(original_image.size) > 1000:
                original_image = original_image.resize((512, 512))
            original_size = original_image.size

            heatmap_resized = cv2.resize(heatmap, original_size)
            heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            # Overlay dengan gambar asli
            original_np = np.array(original_image.convert("RGB"))
            overlay = cv2.addWeighted(original_np, 0.6, heatmap_color, 0.4, 0)

            return overlay, int(target_class[0])
        else:
            print("⚠️ Grad-CAM gagal: tidak ada aktivasi/gradien.")
            return None, int(target_class[0])
    except Exception as e:
        print(f"Error generating Grad-CAM: {e}")
        return None, None

# ============================================================
# 🌐 ROUTES
# ============================================================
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
        # Baca gambar dan buat tensor
        image = Image.open(filepath).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)

        # Prediksi model
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            predicted_class = labels[predicted_idx.item()]
            confidence = float(confidence.item()) * 100

        # Buat Grad-CAM
        try:
            target_layer = list(model.layer4[-1].children())[-1]  # layer terakhir ResNet-50
            gradcam_img, target_idx = generate_gradcam(model, input_tensor, target_layer, device, image)

            if gradcam_img is not None:
                _, buffer = cv2.imencode('.png', cv2.cvtColor(gradcam_img, cv2.COLOR_RGB2BGR))
                img_base64 = base64.b64encode(buffer).decode()
            else:
                img_base64 = None
        except Exception as e:
            print(f"Grad-CAM generation failed: {e}")
            img_base64 = None

        # Buat response JSON
        response = {
            "label": predicted_class,
            "confidence": f"{confidence:.2f}",
            "type": predicted_class.lower(),
            "message": get_message(predicted_class)
        }

        if img_base64:
            response["gradcam"] = img_base64

        return response

    except Exception as e:
        return {"error": f"Error prediksi: {str(e)}"}, 500

# ============================================================
# 🧠 Pesan hasil deteksi
# ============================================================
def get_message(predicted_class):
    messages = {
        'None': '✅ Pasien teridentifikasi None',
        'Infection': '⚠️ Pasien teridentifikasi Infection',
        'Ischaemia': '⚠️ Pasien teridentifikasi Ischaemia',
        'Both': '⚠️ Pasien teridentifikasi Both (Infection and Ischaemia)'
    }
    return messages.get(predicted_class, 'Hasil deteksi tidak diketahui')

# ============================================================
# ▶️ Jalankan Flask
# ============================================================
if __name__ == '__main__':
    app.run(debug=True)
