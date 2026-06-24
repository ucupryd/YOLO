from roboflow import Roboflow

# 1. Masukkan API Key rahasia kamu (contek dari kode download Roboflow sebelumnya)
rf = Roboflow(api_key="pmoRhHoc26cvpbWEoE5Z")

# 2. Mengakses workspace kamu
workspace = rf.workspace("aterkia-2024")

# 3. Proses upload file best.pt ke Roboflow
print("Sedang mengunggah model ke Roboflow, mohon tunggu...")

workspace.deploy_model(
    model_type="yolov8",
    model_path=".",                  # Titik artinya mencari di folder saat ini (C:\Mekatro)
    project_ids=["mekatro-kepala-charger"], # ID Project kamu
    model_name="charger-v1",         # Nama bebas untuk modelmu
    filename="best.pt"               # Nama file yang mau diupload
)

print("Hore! Model berhasil diunggah ke server Roboflow!")