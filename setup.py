
import subprocess
import sys
import os
from pathlib import Path
import platform

def print_header():
    
    print("="*80)
    print("KIDNEY STONE CLASSIFICATION PROJECT SETUP")
    print("="*80)
    print("🏥 Medical AI Project using PyTorch CNN")
    print("💻 Optimized for Lenovo IdeaPad Slim 5 16IMH9")
    print("🧠 Framework: PyTorch")
    print("📊 Dataset: CT Kidney Dataset (Kaggle)")
    print("="*80)

def check_python_version():
    
    print("\n🔍 Checking Python version...")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Requires Python 3.8+")
        return False

def check_system_info():
    
    print("\n💻 System Information:")
    print(f"  OS: {platform.system()} {platform.release()}")
    print(f"  Architecture: {platform.machine()}")
    print(f"  Processor: {platform.processor()}")
    
    
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"  Total RAM: {memory.total / (1024**3):.1f} GB")
        print(f"  Available RAM: {memory.available / (1024**3):.1f} GB")
    except ImportError:
        print("  RAM: Unable to detect (psutil not installed)")

def install_dependencies():
    
    print("\n📦 Installing dependencies...")
    
    try:
        
        print("Upgrading pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        
       
        print("Installing project requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        
        print("✅ Dependencies installed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        print("\nTrying individual package installation...")
        
        
        packages = [
            "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu",
            "torchmetrics",
            "opencv-python",
            "numpy pandas scikit-learn",
            "matplotlib seaborn",
            "tqdm jupyter psutil requests"
        ]
        
        for package in packages:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install"] + package.split())
                print(f"✅ Installed: {package}")
            except subprocess.CalledProcessError:
                print(f"❌ Failed: {package}")
        
        return False

def create_project_structure():
    
    print("\n📁 Creating project structure...")
    
    folders = [
        "dataset/raw",
        "dataset/organized/normal",
        "dataset/organized/cyst",
        "dataset/organized/stone", 
        "dataset/organized/tumor",
        "models/checkpoints",
        "results/training_plots",
        "results/confusion_matrices",
        "results/sample_predictions",
        "notebooks",
        "src",
        "logs"
    ]
    
    created_count = 0
    for folder in folders:
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
            created_count += 1
        except Exception as e:
            print(f"Warning: Could not create {folder}: {e}")
    
    print(f"✅ Created {created_count}/{len(folders)} directories")

def test_installation():
    
    print("\n🧪 Testing installation...")
    
    tests = [
        ("PyTorch", "import torch; print(f'PyTorch: {torch.__version__}')"),
        ("TorchVision", "import torchvision; print(f'TorchVision: {torchvision.__version__}')"),
        ("OpenCV", "import cv2; print(f'OpenCV: {cv2.__version__}')"),
        ("NumPy", "import numpy; print(f'NumPy: {numpy.__version__}')"),
        ("Pandas", "import pandas; print(f'Pandas: {pandas.__version__}')"),
        ("Matplotlib", "import matplotlib; print(f'Matplotlib: {matplotlib.__version__}')"),
        ("Scikit-learn", "import sklearn; print(f'Scikit-learn: {sklearn.__version__}')"),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_code in tests:
        try:
            exec(test_code)
            passed += 1
        except ImportError as e:
            print(f"❌ {test_name}: Not installed ({e})")
            failed += 1
        except Exception as e:
            print(f"⚠️  {test_name}: Error ({e})")
            failed += 1
    
    print(f"\nTest Results: {passed} passed, {failed} failed")
    
    
    try:
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n🖥️  PyTorch Device: {device}")
        

        x = torch.randn(10, 10)
        y = torch.mm(x, x.t())
        print(f"✅ PyTorch tensor operations working")
        
        return passed > failed
        
    except Exception as e:
        print(f"❌ PyTorch functionality test failed: {e}")
        return False

def show_next_steps():
    
    print("\n" + "="*80)
    print("🎉 SETUP COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    print("\n📋 NEXT STEPS:")
    print("\n1. 📥 DOWNLOAD DATASET:")
    print("   • Go to: https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone")
    print("   • Download the dataset (requires Kaggle account)")
    print("   • Extract to: dataset/raw/")
    
    print("\n2. 🗂️  ORGANIZE DATASET:")
    print("   python data_preprocessing.py")
    
    print("\n3. 🚀 START TRAINING:")
    print("   python kidney_stone_classifier.py")
    
    print("\n4. 📊 ALTERNATIVE - JUPYTER NOTEBOOK:")
    print("   jupyter notebook notebooks/kidney_stone_analysis.ipynb")
    
    print("\n" + "="*80)
    print("💡 TIPS:")
    print("• Training will take 2-4 hours on your Intel Core Ultra 5")
    print("• Monitor GPU/CPU usage during training")
    print("• Results will be saved in results/ folder")
    print("• Model will be saved as models/best_model.pth")
    print("="*80)

def main():
    
    print_header()
    

    if not check_python_version():
        print("\n❌ Please upgrade to Python 3.8 or higher")
        return
    
    check_system_info()
    
    
    create_project_structure()
    
    
    if not install_dependencies():
        print("\n⚠️  Some dependencies failed to install")
        print("Please install them manually using:")
        print("pip install torch torchvision torchaudio opencv-python numpy pandas matplotlib scikit-learn")
    
    
    if test_installation():
        show_next_steps()
    else:
        print("\n❌ Installation test failed")
        print("Please check error messages and install missing packages manually")

if __name__ == "__main__":
    main()
