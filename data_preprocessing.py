
import os
import shutil
import zipfile
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import requests
from urllib.parse import urlparse

def download_kaggle_dataset():
    
    print("="*60)
    print("DATASET DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print("1. Go to: https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone")
    print("2. Click 'Download' button (requires Kaggle account)")
    print("3. Extract the ZIP file to 'dataset/raw/' folder")
    print("4. Run this script again to organize the dataset")
    print("="*60)
    
    return False

def organize_dataset(raw_dir="dataset/raw", organized_dir="dataset/organized"):
   
    print(f"\nOrganizing dataset from {raw_dir} to {organized_dir}...")
    
    raw_path = Path(raw_dir)
    organized_path = Path(organized_dir)
    
   
    class_names = ['normal', 'cyst', 'stone', 'tumor']
    for class_name in class_names:
        (organized_path / class_name).mkdir(parents=True, exist_ok=True)
    
    if not raw_path.exists():
        print(f"Raw dataset directory not found: {raw_path}")
        return download_kaggle_dataset()
    
    
    dataset_folders = []
    for item in raw_path.rglob("*"):
        if item.is_dir() and any(class_name.lower() in item.name.lower() for class_name in ['normal', 'cyst', 'stone', 'tumor']):
            dataset_folders.append(item.parent)
            break
    
    if not dataset_folders:
        
        possible_paths = [
            raw_path / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-and-Stone",
            raw_path / "ct-kidney-dataset-normal-cyst-tumor-and-stone",
            raw_path / "dataset",
            raw_path
        ]
        
        for path in possible_paths:
            if path.exists():
                dataset_folders = [path]
                break
    
    if not dataset_folders:
        print("Could not find dataset structure. Please check the extracted files.")
        print("Expected structure:")
        print("dataset/raw/")
        print("├── Normal/ (or similar)")
        print("├── Cyst/")
        print("├── Stone/")
        print("└── Tumor/")
        return False
    
    source_dir = dataset_folders[0]
    print(f"Found dataset in: {source_dir}")
    
    
    folder_mapping = {
        'normal': ['normal', 'Normal', 'NORMAL'],
        'cyst': ['cyst', 'Cyst', 'CYST'],
        'stone': ['stone', 'Stone', 'STONE'],
        'tumor': ['tumor', 'Tumor', 'TUMOR']
    }
    
    total_copied = 0
    class_counts = {}
    
    for target_class, possible_names in folder_mapping.items():
        class_counts[target_class] = 0
        target_dir = organized_path / target_class
        
        for possible_name in possible_names:
            source_class_dir = source_dir / possible_name
            
            if source_class_dir.exists():
                print(f"\nCopying {possible_name} images to {target_class}/")
                
              
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
                image_files = []
                
                for ext in image_extensions:
                    image_files.extend(source_class_dir.glob(f"*{ext}"))
                    image_files.extend(source_class_dir.glob(f"*{ext.upper()}"))
                
               
                for img_file in tqdm(image_files, desc=f"Copying {target_class}"):
                    try:
                       
                        counter = 1
                        new_name = f"{target_class}_{counter:04d}{img_file.suffix}"
                        destination = target_dir / new_name
                        
                        while destination.exists():
                            counter += 1
                            new_name = f"{target_class}_{counter:04d}{img_file.suffix}"
                            destination = target_dir / new_name
                        
                        shutil.copy2(img_file, destination)
                        class_counts[target_class] += 1
                        total_copied += 1
                        
                    except Exception as e:
                        print(f"Error copying {img_file}: {e}")
                
                break  
    
    print(f"\n✅ Dataset organization completed!")
    print(f"Total images copied: {total_copied}")
    print("\nClass distribution:")
    for class_name, count in class_counts.items():
        print(f"  {class_name.capitalize()}: {count} images")
    
    return True

def verify_dataset(data_dir="dataset/organized"):
    """Verify the organized dataset"""
    print(f"\nVerifying dataset in {data_dir}...")
    
    data_path = Path(data_dir)
    class_names = ['normal', 'cyst', 'stone', 'tumor']
    
    if not data_path.exists():
        print(f"❌ Dataset directory not found: {data_path}")
        return False
    
    total_images = 0
    valid_dataset = True
    
    print("\nDataset verification:")
    print("-" * 40)
    
    for class_name in class_names:
        class_path = data_path / class_name
        
        if not class_path.exists():
            print(f"❌ {class_name}: Folder not found")
            valid_dataset = False
            continue
        
       
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = [f for f in class_path.iterdir() 
                      if f.suffix.lower() in image_extensions]
        
        count = len(image_files)
        total_images += count
        
        status = "✅" if count > 0 else "❌"
        print(f"{status} {class_name.capitalize()}: {count} images")
        
        if count == 0:
            valid_dataset = False
    
    print("-" * 40)
    print(f"Total images: {total_images}")
    
    if valid_dataset and total_images > 0:
        print("\n🎉 Dataset is ready for training!")
        return True
    else:
        print("\n❌ Dataset verification failed!")
        return False

def visualize_dataset(data_dir="dataset/organized", samples_per_class=4):
    """Visualize sample images from each class"""
    print(f"\nVisualizing dataset samples...")
    
    data_path = Path(data_dir)
    class_names = ['normal', 'cyst', 'stone', 'tumor']
    
    if not data_path.exists():
        print(f"Dataset directory not found: {data_path}")
        return
    
    plt.figure(figsize=(16, 12))
    
    for class_idx, class_name in enumerate(class_names):
        class_path = data_path / class_name
        
        if not class_path.exists():
            continue
        
        
        image_files = [f for f in class_path.iterdir() 
                      if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}]
        
      
        if len(image_files) >= samples_per_class:
            samples = np.random.choice(image_files, samples_per_class, replace=False)
        else:
            samples = image_files
        
      
        for sample_idx, img_file in enumerate(samples):
            plt_idx = class_idx * samples_per_class + sample_idx + 1
            
            if plt_idx <= len(class_names) * samples_per_class:
                plt.subplot(len(class_names), samples_per_class, plt_idx)
                
                try:
                    
                    img = cv2.imread(str(img_file))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (224, 224))
                    
                    plt.imshow(img)
                    plt.title(f"{class_name.capitalize()} - {img_file.name}", fontsize=10)
                    plt.axis('off')
                    
                except Exception as e:
                    print(f"Error loading {img_file}: {e}")
    
    plt.tight_layout()
    plt.savefig("results/dataset_samples.png", dpi=300, bbox_inches='tight')
    os.makedirs("results", exist_ok=True)
    plt.show()
    
    print("Dataset visualization saved to: results/dataset_samples.png")

def check_image_properties(data_dir="dataset/organized"):
    """Analyze image properties in the dataset"""
    print(f"\nAnalyzing image properties...")
    
    data_path = Path(data_dir)
    class_names = ['normal', 'cyst', 'stone', 'tumor']
    
    image_stats = {
        'dimensions': [],
        'sizes': [],
        'formats': [],
        'class_distribution': {}
    }
    
    for class_name in class_names:
        class_path = data_path / class_name
        image_stats['class_distribution'][class_name] = 0
        
        if not class_path.exists():
            continue
        
        image_files = [f for f in class_path.iterdir() 
                      if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}]
        
        for img_file in tqdm(image_files[:100], desc=f"Analyzing {class_name}"): 
            try:
                img = cv2.imread(str(img_file))
                if img is not None:
                    h, w = img.shape[:2]
                    image_stats['dimensions'].append((w, h))
                    image_stats['sizes'].append(img_file.stat().st_size)
                    image_stats['formats'].append(img_file.suffix.lower())
                    image_stats['class_distribution'][class_name] += 1
                    
            except Exception as e:
                print(f"Error analyzing {img_file}: {e}")
    
    
    if image_stats['dimensions']:
        dimensions = np.array(image_stats['dimensions'])
        sizes = np.array(image_stats['sizes'])
        
        print(f"\nImage Statistics:")
        print(f"  Total analyzed: {len(dimensions)} images")
        print(f"  Average dimensions: {dimensions.mean(axis=0).astype(int)}")
        print(f"  Dimension range: {dimensions.min(axis=0)} to {dimensions.max(axis=0)}")
        print(f"  Average file size: {sizes.mean()/1024:.1f} KB")
        print(f"  Size range: {sizes.min()/1024:.1f} KB to {sizes.max()/1024:.1f} KB")
        
        
        from collections import Counter
        format_counts = Counter(image_stats['formats'])
        print(f"\nFile formats:")
        for fmt, count in format_counts.items():
            print(f"  {fmt}: {count} images")

def create_project_structure():
    """Create the complete project folder structure"""
    print("Creating project folder structure...")
    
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
        "src"
    ]
    
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
    
    print("✅ Project structure created successfully!")

def main():
    """Main preprocessing function"""
    print("="*60)
    print("KIDNEY STONE DATASET PREPROCESSING")
    print("="*60)
    
   
    create_project_structure()
    
 
    raw_dir = "dataset/raw"
    organized_dir = "dataset/organized"
    
    if not Path(raw_dir).exists() or not any(Path(raw_dir).iterdir()):
        print(f"\nRaw dataset not found in {raw_dir}")
        download_kaggle_dataset()
        return
    
   
    if organize_dataset(raw_dir, organized_dir):
        
        if verify_dataset(organized_dir):
            
            visualize_dataset(organized_dir)
            
           
            check_image_properties(organized_dir)
            
            print("\n🎉 Dataset preprocessing completed successfully!")
            print("\nNext step: Run 'python kidney_stone_classifier.py' to start training")
        
        else:
            print("\n❌ Dataset verification failed. Please check the data organization.")
    
    else:
        print("\n❌ Dataset organization failed. Please check the raw data.")

if __name__ == "__main__":
    main()
