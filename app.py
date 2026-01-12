from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import cv2
import numpy as np
from PIL import Image
import base64
import io
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)


class KidneyStoneCNN(nn.Module):
    
    
    def __init__(self, num_classes=4, dropout_rate=0.5):
        super(KidneyStoneCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.6),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = None
device = torch.device('cpu')
class_names = ['Normal', 'Cyst', 'Stone', 'Tumor']
treatment_suggestions = {
    'Normal': 'No treatment needed. Maintain healthy lifestyle with proper hydration and diet.',
    'Cyst': 'Consult doctor. Many simple cysts need no treatment; complex or symptomatic cysts may need follow-up or surgery.',
    'Stone': 'Increase hydration, dietary adjustments, pain management. For larger stones, consider lithotripsy or surgery. Consult a urologist.',
    'Tumor': 'Consult oncologist or urologist immediately. Further testing, surgery or oncology care may be needed.'
}

def load_model():
   
    global model
    
    model_path = 'models/best_model.pth'
    if not os.path.exists(model_path):
        print("❌ Model not found! Please ensure best_model.pth is in models/ folder")
        return False
    
    try:
        
        model = KidneyStoneCNN(num_classes=4)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print("✅ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def preprocess_image(image):
   
    try:
        
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        
        if len(image.shape) == 3 and image.shape[2] == 4:  
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 3:  
            pass
        else:  
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        
        image = cv2.resize(image, (224, 224))
        
        
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0)
        return image_tensor
        
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

@app.route('/')
def index():
    
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
   
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        if not model:
            return jsonify({'error': 'Model not loaded'}), 500
        
       
        image = Image.open(file.stream)
        image_tensor = preprocess_image(image)
        
        if image_tensor is None:
            return jsonify({'error': 'Failed to preprocess image'}), 400
        
       
        with torch.no_grad():
            output = model(image_tensor)
            probabilities = F.softmax(output, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
      
        result = {
            'prediction': class_names[predicted_class],
            'confidence': float(confidence),
            'confidence_percent': f"{confidence*100:.1f}%",
            'treatment': treatment_suggestions[class_names[predicted_class]],
            'probabilities': {
                class_names[i]: float(probabilities[0][i].item())
                for i in range(len(class_names))
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/model-info')
def model_info():
    """Return model information"""
    return jsonify({
        'classes': class_names,
        'model_loaded': model is not None,
        'test_accuracy': '100.0%',  
        'total_parameters': '27,788,548',
        'training_epochs': 21,
        'dataset_size': '24,892 images'
    })

if __name__ == '__main__':
    print("="*60)
    print("🏥 KIDNEY STONE CLASSIFICATION WEB APP")
    print("="*60)
    
    # Load the trained model
    if load_model():
        print("🚀 Starting Flask server...")
        print("📱 Open: http://localhost:5000")
        print("="*60)
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Cannot start server without model!")
