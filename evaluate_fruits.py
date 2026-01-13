import os
from ultralytics import YOLO
from pathlib import Path
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np

# Hindari konflik OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    print("="*60)
    print("EVALUASI MODEL YOLOV8 - FRUITS DETECTION")
    print("="*60)
    
    # Path ke model terbaik hasil training
    project_root = Path(__file__).parent
    model_path = project_root / "runs" / "detect" / "fruits_train" / "weights" / "best.pt"
    
    
    # Cek GPU
    if torch.cuda.is_available():
        print(f"Evaluasi menggunakan GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("Evaluasi menggunakan CPU")
        device = "cpu"
    
    # Load model
    print("\n🤖 Memuat model...")
    model = YOLO(str(model_path))
    
    # Path ke data.yaml
    data_yaml = project_root / "Fruits" / "data.yaml"
    
    print("\Menjalankan evaluasi pada test dataset...")
    print("-" * 60)
    
    # Validasi model pada test set
    metrics = model.val(
        data=str(data_yaml),
        split="test",           # Gunakan test set
        batch=16,
        imgsz=640,
        device=device,
        save_json=True,         # Simpan hasil dalam format JSON
        save_hybrid=False,
        conf=0.25,              # Confidence threshold
        iou=0.7,                # IoU threshold untuk NMS
        max_det=300,            # Maksimal deteksi per gambar
        plots=True,             # Generate plots
        verbose=True,
    )
    
    # Tampilkan hasil metrics
    print("\n" + "="*60)
    print("HASIL EVALUASI")
    print("="*60)
    
    # Box metrics
    print("\Object Detection Metrics:")
    print(f"   Precision:    {metrics.box.p[0]:.4f}")  # Precision rata-rata
    print(f"   Recall:       {metrics.box.r[0]:.4f}")  # Recall rata-rata
    print(f"   mAP@50:       {metrics.box.map50:.4f}")  # mAP at IoU=0.5
    print(f"   mAP@50-95:    {metrics.box.map:.4f}")    # mAP at IoU=0.5:0.95
    
    # Per-class metrics
    print("\Metrics per Class:")
    class_names = ['apple', 'banana', 'orange']
    for i, name in enumerate(class_names):
        if i < len(metrics.box.ap_class_index):
            print(f"   {name:10s} - Precision: {metrics.box.p[i]:.4f}, "
                  f"Recall: {metrics.box.r[i]:.4f}, "
                  f"mAP50: {metrics.box.ap50[i]:.4f}")
    
    # Confusion matrix info
    print(f"\n🔢 Confusion Matrix: runs/detect/val/confusion_matrix.png")
    
    # Test pada beberapa gambar sample
    print("\n🖼️ Membuat sample detections...")
    test_images_dir = project_root / "Fruits" / "test" / "images"
    
    if test_images_dir.exists():
        # Ambil 5 gambar pertama dari test set
        test_images = list(test_images_dir.glob("*.jpg"))[:5]
        
        if len(test_images) > 0:
            # Buat folder untuk menyimpan hasil
            output_dir = project_root / "evaluation_samples"
            output_dir.mkdir(exist_ok=True)
            
            print(f"   Memproses {len(test_images)} gambar test...")
            
            for img_path in test_images:
                # Prediksi
                results = model.predict(
                    source=str(img_path),
                    conf=0.25,
                    iou=0.5,
                    device=device,
                    verbose=False
                )
                
                # Simpan hasil
                annotated = results[0].plot()
                output_path = output_dir / f"detection_{img_path.name}"
                cv2.imwrite(str(output_path), annotated)
            
            print(f"Sample detections tersimpan di: {output_dir}/")
        else:
            print("Tidak ada gambar .jpg di folder test/images")
    
    print("Evaluasi selesai.")


if __name__ == "__main__":
    main()