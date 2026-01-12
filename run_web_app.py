
import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    
    print("📦 Installing web application requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "web_requirements.txt"])
        print("✅ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def check_model():
   
    model_path = Path("models/best_model.pth")
    if model_path.exists():
        print("✅ Trained model found!")
        return True
    else:
        print("❌ Trained model not found!")
        print("Please ensure 'models/best_model.pth' exists in your project folder.")
        print("Run the training script first: python kidney_stone_classifier.py")
        return False

def run_app():
    
    print("🚀 Starting Kidney Stone Web Application...")
    print("📱 Open your browser to: http://localhost:5000")
    print("=" * 60)
    
    try:
        subprocess.run([sys.executable, "app.py"])
    except KeyboardInterrupt:
        print("\n👋 Application stopped!")

def main():
    print("=" * 60)
    print("🏥 KIDNEY STONE WEB APPLICATION SETUP")
    print("=" * 60)
    
    
    if not check_model():
        return
    
    
    if not install_requirements():
        return
    
    
    run_app()

if __name__ == "__main__":
    main()
