import cv2
from ultralytics import YOLO

# 1. Menetapkan model yang akan digunakan
# (Kamu bisa ganti dengan "best.pt" jika sudah punya model sendiri)
MODEL_PATH = "yolov8n.pt"

def detect_webcam():
    # Memuat model YOLO
    model = YOLO(MODEL_PATH)
    
    # 2. Mengakses kamera. 
    # Angka 0 biasanya merujuk pada webcam bawaan laptop. 
    # Jika kamu pakai kamera eksternal (USB), bisa coba ganti jadi 1 atau 2.
    cap = cv2.VideoCapture(0)
    
    # Memeriksa apakah kamera berhasil dibuka
    if not cap.isOpened():
        print("Error: Tidak dapat mengakses kamera.")
        return

    print("Kamera aktif! Klik pada jendela video dan tekan tombol 'q' untuk keluar.")

    # 3. Looping tak terbatas untuk menangkap gambar dari video terus-menerus
    while True:
        # Membaca frame (satu gambar) dari kamera
        # 'ret' adalah status boolean (True/False) apakah frame berhasil dibaca
        # 'frame' adalah data gambarnya
        ret, frame = cap.read()
        
        if not ret:
            print("Gagal mengambil frame dari kamera.")
            break
            
        # 4. Melakukan deteksi objek pada frame yang ditangkap
        # verbose=False digunakan agar terminal tidak kebanjiran teks proses deteksi
        results = model.predict(frame, conf=0.5, verbose=False)
        
        # Karena kita hanya memproses 1 frame setiap putaran, kita ambil hasil pertama [0]
        result = results[0]
        
        # 5. Menggambar kotak sempadan (bounding box) dan teks (otomatis!)
        annotated_frame = result.plot()
        
        # 6. Menampilkan hasil video secara langsung di jendela baru
        cv2.imshow("Deteksi Objek Live YOLOv8", annotated_frame)
        
        # 7. Menunggu input dari keyboard selama 1 milidetik.
        # Jika tombol 'q' ditekan, program akan keluar dari loop.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Menutup program...")
            break
            
    # 8. Jangan lupa untuk mematikan/melepaskan kamera setelah selesai
    cap.release()
    # Menutup semua jendela OpenCV yang terbuka
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_webcam()