

import torch
import torch.nn as nn
from pathlib import Path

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

def test_model_loading():
    
    print("🧪 Testing model loading...")
    
    model_path = Path("models/best_model.pth")
    
    if not model_path.exists():
        print("❌ Model file not found!")
        print("Expected location: models/best_model.pth")
        return False
    
    try:
        
        model = KidneyStoneCNN(num_classes=4)
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        
        test_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(test_input)
        
        print("✅ Model loaded and tested successfully!")
        print(f"✅ Model output shape: {output.shape}")
        print(f"✅ Best validation accuracy: {checkpoint.get('best_val_acc', 'Unknown')}%")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("🏥 KIDNEY STONE MODEL TEST")
    print("=" * 50)
    
    if test_model_loading():
        print("\n🚀 Your model is ready for the web application!")
    else:
        print("\n❌ Please ensure your model is trained and saved correctly.")
