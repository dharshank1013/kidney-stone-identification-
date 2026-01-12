

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import cv2
import os
from pathlib import Path
import warnings
import time
from tqdm import tqdm
import json

warnings.filterwarnings('ignore')


torch.manual_seed(42)
np.random.seed(42)

class KidneyStoneDataset(Dataset):
    
    
    def __init__(self, data_dir, transform=None, class_names=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.class_names = class_names or ['normal', 'cyst', 'stone', 'tumor']
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(self.class_names)}
        
        self.images = []
        self.labels = []
        self.class_counts = {name: 0 for name in self.class_names}
        
        self._load_data()
    
    def _load_data(self):
        
        print("Loading CT kidney stone dataset...")
        
        total_loaded = 0
        for class_name in self.class_names:
            class_path = self.data_dir / class_name
            if not class_path.exists():
                print(f"Warning: {class_path} not found")
                continue
            
            print(f"Loading {class_name} images...")
            class_idx = self.class_to_idx[class_name]
            
            # Load all image files
            image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
            image_files = [f for f in class_path.iterdir() 
                          if f.suffix.lower() in image_extensions]
            
            for img_file in tqdm(image_files, desc=f"Loading {class_name}"):
                self.images.append(str(img_file))
                self.labels.append(class_idx)
                self.class_counts[class_name] += 1
                total_loaded += 1
        
        print(f"\nDataset loaded successfully!")
        print(f"Total images: {total_loaded}")
        for class_name, count in self.class_counts.items():
            print(f"  {class_name.capitalize()}: {count} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Could not load image: {img_path}")
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (224, 224))
            
            
            if self.transform:
                
                from PIL import Image
                image = Image.fromarray(image)
                image = self.transform(image)
            else:
                
                image = torch.FloatTensor(image).permute(2, 0, 1) / 255.0
            
            return image, label
            
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            
            blank_image = torch.zeros(3, 224, 224)
            return blank_image, label

class KidneyStoneCNN(nn.Module):
    """CNN Model for Kidney Stone Classification"""
    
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
        
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class KidneyStoneClassifier:
    
    
    def __init__(self, num_classes=4, device=None):
        self.num_classes = num_classes
        self.class_names = ['Normal', 'Cyst', 'Stone', 'Tumor']
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'learning_rates': []
        }
        
        print(f"Initialized Kidney Stone Classifier")
        print(f"Device: {self.device}")
        print(f"Classes: {self.class_names}")
    
    def create_data_transforms(self):
        
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def prepare_data(self, data_dir, batch_size=32, val_split=0.2, test_split=0.1, num_workers=2):
        
        print(f"\nPreparing data from: {data_dir}")
        
        
        train_transform, val_transform = self.create_data_transforms()
        
        
        full_dataset = KidneyStoneDataset(data_dir, transform=None)
        
        if len(full_dataset) == 0:
            raise ValueError("No images found in dataset!")
        
        
        total_size = len(full_dataset)
        test_size = int(total_size * test_split)
        val_size = int(total_size * val_split)
        train_size = total_size - test_size - val_size
        
        print(f"Dataset splits:")
        print(f"  Training: {train_size} samples")
        print(f"  Validation: {val_size} samples")
        print(f"  Testing: {test_size} samples")
        
       
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        
        train_dataset.dataset.transform = train_transform
        val_dataset.dataset.transform = val_transform
        test_dataset.dataset.transform = val_transform
        
        
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, 
            num_workers=num_workers, pin_memory=True if self.device.type == 'cuda' else False
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, 
            num_workers=num_workers, pin_memory=True if self.device.type == 'cuda' else False
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, 
            num_workers=num_workers, pin_memory=True if self.device.type == 'cuda' else False
        )
        
        return train_loader, val_loader, test_loader
    
    def create_model(self, dropout_rate=0.5):
        
        print(f"\nCreating CNN model...")
        
        self.model = KidneyStoneCNN(self.num_classes, dropout_rate).to(self.device)
        
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Model created successfully!")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        return self.model
    
    def train_model(self, train_loader, val_loader, epochs=50, lr=0.001, 
                   weight_decay=1e-4, patience=15, save_path='models/best_model.pth'):
        
        if self.model is None:
            self.create_model()
        
        print(f"\nStarting training for {epochs} epochs...")
        
       
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=7, factor=0.5, min_lr=1e-7
        )
        
        
        best_val_acc = 0.0
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
            for batch_idx, (data, target) in enumerate(train_pbar):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                
                
                current_acc = 100 * train_correct / train_total
                train_pbar.set_postfix({
                    'Loss': f'{train_loss/(batch_idx+1):.4f}',
                    'Acc': f'{current_acc:.2f}%'
                })
            
            
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]  ')
                for data, target in val_pbar:
                    data, target = data.to(self.device), target.to(self.device)
                    output = self.model(data)
                    loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(output.data, 1)
                    val_total += target.size(0)
                    val_correct += (predicted == target).sum().item()
                    
                   
                    current_acc = 100 * val_correct / val_total
                    val_pbar.set_postfix({
                        'Loss': f'{val_loss/(len(val_loader)):.4f}',
                        'Acc': f'{current_acc:.2f}%'
                    })
            
            
            train_loss = train_loss / len(train_loader)
            val_loss = val_loss / len(val_loader)
            train_acc = 100 * train_correct / train_total
            val_acc = 100 * val_correct / val_total
            epoch_time = time.time() - epoch_start
            
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            
            
            print(f'\nEpoch {epoch+1}/{epochs} Summary:')
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Time: {epoch_time:.2f}s, LR: {optimizer.param_groups[0]["lr"]:.2e}')
            
            
            scheduler.step(val_loss)
            
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'class_names': self.class_names
                }, save_path)
                print(f'✓ New best model saved! Val Acc: {best_val_acc:.2f}%')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'\nEarly stopping triggered after {epoch+1} epochs')
                    break
            
            print('-' * 80)
        
        total_time = time.time() - start_time
        print(f'\nTraining completed!')
        print(f'Total training time: {total_time/3600:.2f} hours')
        print(f'Best validation accuracy: {best_val_acc:.2f}%')
        
        
        checkpoint = torch.load(save_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        return self.history
    
    def evaluate_model(self, test_loader, model_path='models/best_model.pth'):
        """Evaluate model on test data"""
        print(f"\nEvaluating model on test data...")
        
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from {model_path}")
        
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Testing'):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                probabilities = F.softmax(output, dim=1)
                _, predicted = torch.max(output, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        
        accuracy = np.mean(np.array(all_predictions) == np.array(all_targets))
        
        print(f"\n{'='*60}")
        print(f"TEST RESULTS")
        print(f"{'='*60}")
        print(f"Test Accuracy: {accuracy*100:.2f}%")
        
        
        print(f"\nDetailed Classification Report:")
        print(classification_report(all_targets, all_predictions, 
                                  target_names=self.class_names, digits=4))
        
        return all_predictions, all_targets, all_probabilities
    
    def plot_training_history(self, save_dir='results/training_plots'):
        """Plot and save training history"""
        os.makedirs(save_dir, exist_ok=True)
        
        if not self.history['train_loss']:
            print("No training history available")
            return
        
        plt.style.use('default')
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        
        ax1.plot(epochs, self.history['train_loss'], 'b-o', label='Training Loss', linewidth=2)
        ax1.plot(epochs, self.history['val_loss'], 'r-o', label='Validation Loss', linewidth=2)
        ax1.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        
        ax2.plot(epochs, self.history['train_acc'], 'b-o', label='Training Accuracy', linewidth=2)
        ax2.plot(epochs, self.history['val_acc'], 'r-o', label='Validation Accuracy', linewidth=2)
        ax2.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        
        ax3.plot(epochs, self.history['learning_rates'], 'g-o', linewidth=2)
        ax3.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        
        gap = [t - v for t, v in zip(self.history['train_acc'], self.history['val_acc'])]
        ax4.plot(epochs, gap, 'm-o', linewidth=2)
        ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax4.set_title('Overfitting Analysis (Train - Val Accuracy)', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Accuracy Gap (%)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Training plots saved to {save_dir}/training_history.png")
    
    def plot_confusion_matrix(self, y_true, y_pred, save_dir='results/confusion_matrices'):
        
        os.makedirs(save_dir, exist_ok=True)
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        
        plt.title('Confusion Matrix - Kidney Stone Classification', 
                 fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Class', fontsize=14)
        plt.ylabel('True Class', fontsize=14)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        
        accuracy = np.trace(cm) / np.sum(cm)
        plt.figtext(0.02, 0.02, f'Overall Accuracy: {accuracy:.4f}', 
                   fontsize=12, bbox=dict(boxstyle="round", facecolor='wheat'))
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Confusion matrix saved to {save_dir}/confusion_matrix.png")
    
    def predict_single_image(self, image_path, model_path='models/best_model.pth'):
        
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return None, None
        
        
        if self.model is None:
            self.create_model()
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        
        _, val_transform = self.create_data_transforms()
        
        try:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (224, 224))
            
            
            from PIL import Image
            pil_image = Image.fromarray(image)
            image_tensor = val_transform(pil_image).unsqueeze(0).to(self.device)
            
            
            self.model.eval()
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = F.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            print(f"\nPrediction Results:")
            print(f"Image: {image_path}")
            print(f"Predicted Class: {self.class_names[predicted_class]}")
            print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
            
           
            probs = probabilities[0].cpu().numpy()
            sorted_indices = np.argsort(probs)[::-1]
            
            print(f"\nTop Predictions:")
            for i, idx in enumerate(sorted_indices):
                print(f"{i+1}. {self.class_names[idx]}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)")
            
            return predicted_class, confidence
            
        except Exception as e:
            print(f"Error predicting image: {e}")
            return None, None
    
    def save_training_history(self, filepath='results/training_history.json'):
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"Training history saved to {filepath}")

def main():
   
    print("="*80)
    print("KIDNEY STONE CLASSIFICATION USING PYTORCH CNN")
    print("="*80)
    print("Hardware: Lenovo IdeaPad Slim 5 16IMH9")
    print("Framework: PyTorch")
    print("Dataset: CT Kidney Dataset (Kaggle)")
    print("Classes: Normal, Cyst, Stone, Tumor")
    print("="*80)
    
    
    DATA_DIR = "dataset/organized"  
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.001
    
    
    if not os.path.exists(DATA_DIR):
        print(f"\n❌ Dataset directory not found: {DATA_DIR}")
        print("Please organize your dataset using the setup script first!")
        return
    
    
    classifier = KidneyStoneClassifier()
    
   
    try:
        train_loader, val_loader, test_loader = classifier.prepare_data(
            DATA_DIR, batch_size=BATCH_SIZE
        )
    except Exception as e:
        print(f"Error preparing data: {e}")
        return
    
   
    model = classifier.create_model()
    
    
    print(f"\n🚀 Starting training...")
    history = classifier.train_model(
        train_loader, val_loader, 
        epochs=EPOCHS, lr=LEARNING_RATE
    )
    
    
    classifier.plot_training_history()
    
   
    predictions, targets, probabilities = classifier.evaluate_model(test_loader)
    
    
    classifier.plot_confusion_matrix(targets, predictions)
    
   
    classifier.save_training_history()
    
    print(f"\n✅ Training completed successfully!")
    print(f"✅ Model saved to: models/best_model.pth")
    print(f"✅ Results saved to: results/")
    print(f"\n🎉 Your kidney stone classifier is ready!")

if __name__ == "__main__":
    main()
