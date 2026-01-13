import os
from ultralytics import YOLO
from pathlib import Path
import torch

# Hindari konflik OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    print("="*60)
    print("TRAINING YOLOV8 - FRUITS OBJECT DETECTION")
    print("="*60)
    
    # Path ke dataset
    project_root = Path(__file__).parent
    data_yaml = project_root / "Fruits" / "data.yaml"
    
    model_size = "yolov8s.pt"
    model = YOLO(model_size)
    
    # Mulai training
    print("\n Memulai training...\n")
    
    results = model.train(
        data=str(data_yaml),
        epochs=50,               # Jumlah epoch
        batch=16,                # Batch size (sesuai VRAM 6GB)
        imgsz=640,               # Ukuran gambar input
        device=0,                # GPU/CPU
        workers=4,               # Jumlah worker untuk data loading
        patience=20,             # Early stopping jika tidak improve
        save=True,               # Simpan checkpoint
        save_period=10,          # Simpan setiap 10 epoch
        project="runs/detect",   # Folder output
        name="fruits_train",     # Nama eksperimen
        exist_ok=True,           # Overwrite jika folder sudah ada
        pretrained=True,         # Gunakan pretrained weights
        optimizer="AdamW",       # Optimizer (AdamW/SGD/Adam)
        lr0=0.01,                # Learning rate awal
        lrf=0.01,                # Learning rate akhir (lr0 * lrf)
        momentum=0.937,          # Momentum untuk SGD
        weight_decay=0.0005,     # Weight decay
        warmup_epochs=3,         # Warmup epochs
        warmup_momentum=0.8,     # Warmup momentum
        cos_lr=True,             # Cosine learning rate scheduler
        label_smoothing=0.0,     # Label smoothing
        hsv_h=0.015,             # Augmentasi Hue
        hsv_s=0.7,               # Augmentasi Saturation
        hsv_v=0.4,               # Augmentasi Value
        degrees=0.0,             # Augmentasi rotasi
        translate=0.1,           # Augmentasi translasi
        scale=0.5,               # Augmentasi scale
        shear=0.0,               # Augmentasi shear
        perspective=0.0,         # Augmentasi perspective
        flipud=0.0,              # Flip vertical
        fliplr=0.5,              # Flip horizontal (50% chance)
        mosaic=1.0,              # Mosaic augmentation
        mixup=0.0,               # Mixup augmentation
        copy_paste=0.0,          # Copy-paste augmentation
        conf=0.25,               # Confidence threshold untuk validation
        iou=0.7,                 # IoU threshold untuk NMS
        verbose=True,            # Tampilkan detail training
        plots=True,              # Generate training plots
    )
    
    print("Training selesai.")
if __name__ == "__main__":
    main()