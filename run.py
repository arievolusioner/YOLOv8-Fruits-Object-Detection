import os
import cv2
from ultralytics import YOLO
from pathlib import Path
import torch
from datetime import datetime

# Hindari konflik OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    print("="*70)
    print("REAL-TIME FRUITS DETECTION - WEBCAM DEPLOYMENT")
    print("UAS Computer Vision 2025")
    print("="*70)
    
    # Path ke model terbaik hasil training
    project_root = Path(__file__).parent
    model_path = project_root / "runs" / "detect" / "fruits_train" / "weights" / "best.pt"
    
    # Validasi model exists
    if not model_path.exists():
        raise FileNotFoundError(
            f"\n❌ Model tidak ditemukan: {model_path}\n\n"
            f"Pastikan Anda sudah menjalankan langkah berikut:\n"
            f"1. Jalankan 'train_fruits.py' untuk training model\n"
            f"2. Tunggu hingga training selesai (±30-60 menit)\n"
            f"3. Baru jalankan script ini untuk deployment\n"
        )
    
    print(f"✅ Model ditemukan: {model_path.name}")
    
    # Cek GPU/CPU
    if torch.cuda.is_available():
        print(f"✅ Menggunakan GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("⚠️ Menggunakan CPU (deteksi akan lebih lambat)")
        device = "cpu"
    
    # Load model
    print("🤖 Memuat model YOLOv8...")
    model = YOLO(str(model_path))
    
    # Set device untuk inference
    model.to(device)
    
    # Buka webcam (0 = default laptop webcam)
    print("📷 Membuka webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        raise RuntimeError(
            "❌ Kamera tidak dapat dibuka!\n"
            "Pastikan:\n"
            "1. Webcam terhubung dengan benar\n"
            "2. Tidak ada aplikasi lain yang menggunakan webcam\n"
            "3. Driver webcam terinstall dengan baik"
        )
    
    # Set resolusi webcam (opsional, sesuaikan dengan webcam Anda)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Konfigurasi deteksi
    conf_threshold = 0.25  # Confidence threshold (0-1)
    iou_threshold = 0.5    # IoU threshold untuk NMS
    show_conf = True       # Toggle untuk menampilkan confidence
    
    # Buat folder untuk menyimpan screenshot
    screenshot_dir = project_root / "webcam_screenshots"
    screenshot_dir.mkdir(exist_ok=True)
    
    # Frame counter untuk FPS
    frame_count = 0
    fps = 0
    
    print("\n" + "="*70)
    print("🚀 DETEKSI DIMULAI!")
    print("="*70)
    print("\nKontrol:")
    print("  [Q] - Keluar")
    print("  [S] - Screenshot")
    print("  [C] - Toggle confidence display")
    print("  [+] - Naikkan confidence threshold")
    print("  [-] - Turunkan confidence threshold")
    print("\nTampilkan buah (apple/banana/orange) di depan kamera...")
    print("-"*70)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Gagal membaca frame dari kamera")
                break
            
            # Inferensi YOLOv8
            results = model.predict(
                source=frame,
                conf=conf_threshold,
                iou=iou_threshold,
                device=device,
                verbose=False,
                stream=False
            )
            
            # Ambil frame hasil anotasi
            annotated_frame = results[0].plot()
            
            # Tambahkan informasi tambahan pada frame
            info_y = 30
            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (10, info_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            cv2.putText(
                annotated_frame,
                f"Conf Threshold: {conf_threshold:.2f}",
                (10, info_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            # Hitung jumlah deteksi per kelas
            if len(results[0].boxes) > 0:
                boxes = results[0].boxes
                class_counts = {}
                
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = results[0].names[cls_id]
                    class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                
                # Tampilkan jumlah deteksi
                y_offset = info_y + 60
                for cls_name, count in class_counts.items():
                    cv2.putText(
                        annotated_frame,
                        f"{cls_name.capitalize()}: {count}",
                        (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )
                    y_offset += 25
            
            # Tampilkan frame
            cv2.imshow("UAS - Fruits Detection (Apple, Banana, Orange)", annotated_frame)
            
            # Frame counter untuk FPS
            frame_count += 1
            if frame_count % 10 == 0:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps == 0:
                    fps = 30  # Default jika tidak bisa dibaca
            
            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n👋 Keluar dari aplikasi...")
                break
            
            elif key == ord('s'):
                # Simpan screenshot
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                screenshot_path = screenshot_dir / f"detection_{timestamp}.jpg"
                cv2.imwrite(str(screenshot_path), annotated_frame)
                print(f"📸 Screenshot disimpan: {screenshot_path.name}")
            
            elif key == ord('c'):
                # Toggle confidence display
                show_conf = not show_conf
                print(f"Confidence display: {'ON' if show_conf else 'OFF'}")
            
            elif key == ord('+') or key == ord('='):
                # Naikkan confidence threshold
                conf_threshold = min(conf_threshold + 0.05, 0.95)
                print(f"Confidence threshold: {conf_threshold:.2f}")
            
            elif key == ord('-') or key == ord('_'):
                # Turunkan confidence threshold
                conf_threshold = max(conf_threshold - 0.05, 0.05)
                print(f"Confidence threshold: {conf_threshold:.2f}")
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Deteksi dihentikan oleh user (Ctrl+C)")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
if __name__ == "__main__":
    main()