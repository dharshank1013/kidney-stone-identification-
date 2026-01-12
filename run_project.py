

import os
import sys
import argparse
from pathlib import Path
import subprocess

def check_requirements():
    
    print("🔍 Checking requirements...")
    
    required_packages = [
        'torch', 'torchvision', 'cv2', 'numpy', 
        'pandas', 'matplotlib', 'sklearn'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'sklearn':
                import sklearn
            else:
                __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("Please run: python setup.py")
        return False
    
    print("✅ All requirements satisfied")
    return True

def setup_project():
    
    print("🔧 Setting up project...")
    try:
        subprocess.run([sys.executable, "setup.py"], check=True)
        return True
    except subprocess.CalledProcessError:
        print("❌ Setup failed")
        return False

def prepare_data():
    
    print("📊 Preparing dataset...")
    
    if not Path("dataset/organized").exists():
        try:
            subprocess.run([sys.executable, "data_preprocessing.py"], check=True)
            return True
        except subprocess.CalledProcessError:
            print("❌ Data preparation failed")
            return False
    else:
        print("✅ Dataset already organized")
        return True

def train_model():
    
    print("🚀 Starting model training...")
    
    try:
        subprocess.run([sys.executable, "kidney_stone_classifier.py"], check=True)
        return True
    except subprocess.CalledProcessError:
        print("❌ Training failed")
        return False

def show_results():
    
    print("\n" + "="*60)
    print("📊 TRAINING RESULTS")
    print("="*60)
    
    results_dir = Path("results")
    models_dir = Path("models")
    
    if (models_dir / "best_model.pth").exists():
        print("✅ Model saved: models/best_model.pth")
    else:
        print("❌ Model file not found")
    
    if (results_dir / "training_plots").exists():
        plots = list((results_dir / "training_plots").glob("*.png"))
        print(f"✅ Training plots: {len(plots)} files")
    
    if (results_dir / "confusion_matrices").exists():
        matrices = list((results_dir / "confusion_matrices").glob("*.png"))
        print(f"✅ Confusion matrices: {len(matrices)} files")
    
    print("\n🎉 Training completed! Check the results/ folder for detailed analysis.")

def main():
    
    parser = argparse.ArgumentParser(description="Kidney Stone Classification Project")
    parser.add_argument("--setup-only", action="store_true", 
                       help="Only run setup, don't train")
    parser.add_argument("--data-only", action="store_true",
                       help="Only prepare data, don't train")
    parser.add_argument("--train-only", action="store_true",
                       help="Only run training (skip setup and data prep)")
    parser.add_argument("--skip-checks", action="store_true",
                       help="Skip requirement checks")
    
    args = parser.parse_args()
    
    print("="*80)
    print("🏥 KIDNEY STONE CLASSIFICATION PROJECT")
    print("💻 Lenovo IdeaPad Slim 5 16IMH9 - PyTorch Implementation")
    print("="*80)
    
    
    if not args.skip_checks and not check_requirements():
        print("\n🔧 Running setup first...")
        if not setup_project():
            return
    
    if args.setup_only:
        setup_project()
        return
    
   
    if not args.train_only:
        if not prepare_data():
            print("❌ Cannot proceed without properly organized data")
            return
    
    if args.data_only:
        return
    
    
    if train_model():
        show_results()
    else:
        print("❌ Training failed. Check error messages above.")

if __name__ == "__main__":
    main()
