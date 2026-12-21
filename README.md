# Vision Transformer OpenMP

<p align="center">
  <img src="https://img.shields.io/badge/C-00599C?style=for-the-badge&logo=c&logoColor=white" alt="C">
  <img src="https://img.shields.io/badge/OpenMP-4B0082?style=for-the-badge&logoColor=white" alt="OpenMP">
  <img src="https://img.shields.io/badge/OpenCL-ED1C24?style=for-the-badge&logoColor=white" alt="OpenCL">
  <img src="https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA">
</p>

Triển khai Vision Transformer (ViT) bằng C/C++, OpenCV, OpenMP, OpenCL và CUDA (tuỳ chọn) cho bài toán phân loại ảnh CIFAR-10. Repo gồm trainer CPU + OpenMP (online SGD, batch size = 1) và trainer GPU (minibatch SGD) cho cả OpenCL lẫn CUDA.

## Kiến trúc

<p align="center">
  <img src="ViT-Architecture.png" alt="Kiến trúc Vision Transformer (ViT)" width="850">
  <br>
  <em>Kiến trúc Vision Transformer (ViT) và Transformer Encoder</em>
</p>

Mỗi ảnh `32x32x3` được chia thành `16` patch kích thước `8x8`, chiếu tuyến tính thành embedding, thêm CLS token và positional embedding, đi qua `2` encoder block (self-attention + MLP) rồi phân loại thành `10` class CIFAR-10.

| Thành phần | Giá trị |
|---|---:|
| Ảnh đầu vào | `32x32x3` |
| Patch | `8x8` |
| Số patch | `16` |
| Embedding dimension | `64` |
| Attention heads | `4` |
| MLP hidden dimension | `256` |
| Encoder blocks | `2` |
| Số class | `10` |
| Learning rate | `0.001` |

Thông tin chi tiết về pipeline forward/backward và sơ đồ huấn luyện: [`docs/training_pipeline.md`](docs/training_pipeline.md).

## Song song hóa

### CPU + OpenMP

- Vòng train chính chạy tuần tự vì mỗi sample được cập nhật ngay (online SGD, batch size = 1), tránh race condition trên shared parameters.
- OpenMP song song hóa bên trong MLP: các vòng forward (`linear 1`, GELU, `linear 2`) và backward (`recompute`, gradient, cập nhật trọng số) được chia theo `row`/`hidden_column`.
- Cách chia này không đổi kết quả toán học: loss thu được giống hệt khi chạy 1 thread.
- Trên CPU 4 core / 8 thread, `OMP_NUM_THREADS=4` cho tốc độ tốt nhất; đặt 8 thường chậm hơn do hyper-threading và tranh chấp cache.
- Chương trình có profiler theo từng giai đoạn và resource monitor theo core/RAM để đo mức độ song song thực tế.

### GPU + OpenCL

- Toàn bộ forward + backward của ViT được thực hiện bằng OpenCL kernel trên GPU (`src/opencl_vit_kernels.cl`, host trong `src/opencl_vit.c`).
- Trainer GPU dùng minibatch SGD (mặc định batch size = 32), khác với online SGD của trainer CPU.
- Logits GPU khớp CPU ở cùng điểm khởi tạo với sai khác ~1e-6; gradient được kiểm chứng bằng sai phân hữu hạn với sai số tương đối ~1e-4.

### GPU + CUDA (tuỳ chọn)

- Backend CUDA (`src/cuda_vit.cu`) mô phỏng cùng pipeline forward/backward/minibatch SGD như backend OpenCL, dùng khi máy có NVIDIA GPU và CUDA Toolkit (`nvcc`).
- Target CUDA được build riêng, không nằm trong `make` mặc định. Trên máy không có CUDA, `make train-cifar10-cuda` chỉ in thông báo thiếu `nvcc`; build CPU/OpenCL không bị ảnh hưởng.
- Có test `make test-cuda` để so khớp logits CPU/CUDA và gradient-check bằng sai phân hữu hạn (chạy trên máy có CUDA).

## Hiệu năng đạt được

Số liệu tham khảo trên i5-11320H / Intel Iris Xe, 5000 sample:

| | train (s) | eval (s) | tổng epoch (s) |
|---|---:|---:|---:|
| CPU online SGD (8 thread) | ~43 | ~18 | ~61 |
| GPU minibatch (batch 32) | ~5.7 | ~4.4 | ~10 |

- Trainer GPU nhanh hơn khoảng **7×** ở phần tính toán.
- Với OpenMP, đo trên máy 4 core / 8 thread cho thấy chế độ spin-wait mặc định đạt ~3.94 cores busy và epoch nhanh hơn ~16% so với `OMP_WAIT_POLICY=passive`.
- RSS của tiến trình rất nhỏ (~54 MB) vì dataset đọc từng ảnh và model chỉ có embedding dimension 64.

## Ví dụ chạy nhanh

```bash
# Cài dependency (Linux) và build
./install_dependencies.sh
make

# Train CPU + OpenMP: 3 epoch, tối đa 100 sample train/test
OMP_NUM_THREADS=4 ./build/train_cifar10 3 100

# Train trên toàn bộ dataset và lưu weights
OMP_NUM_THREADS=4 ./build/train_cifar10 10 0 build/model.vitw

# Train GPU + OpenCL (minibatch SGD)
make train-cifar10-gpu GPU_EPOCHS=5 GPU_SAMPLES=5000 GPU_BATCH=32

# Train GPU + CUDA (cần nvcc + NVIDIA GPU)
make train-cifar10-cuda GPU_EPOCHS=5 GPU_SAMPLES=5000 GPU_BATCH=32

# Inference trên một ảnh 32x32
./build/inference 0010.png build/model.vitw

# Kiểm tra nhanh
make test-patches
make test-opencl

# Docker (CPU)
docker compose build
docker compose run --rm train-cpu ./build/train_cifar10 3 100

# Docker (GPU OpenCL, cần /dev/dri)
docker compose run --rm train-gpu ./build/train_cifar10_gpu 5 5000 32
```

## Launcher và TUI (cấu hình tham số dễ hơn)

`scripts/train.py` là launcher bọc ngoài các binary (không sửa code C++): tự điền `OMP_NUM_THREADS`, `GPU_LR*`, `CUDA_LR*`... và chạy từ gốc repo đúng chỗ dataset.

```bash
# Hỏi từng mục (Enter = mặc định)
python3 scripts/train.py

# Truyền tham số trực tiếp: CPU (OpenMP), GPU (OpenCL) hoặc CUDA
python3 scripts/train.py --backend gpu --epochs 60 --batch 32 --lr 0.032 --decay cosine
python3 scripts/train.py --backend cpu --epochs 20 --threads 4
python3 scripts/train.py --backend cuda --epochs 60 --batch 32 --lr 0.032 --decay cosine

# Chỉ in lệnh, không chạy
python3 scripts/train.py --dry-run --backend gpu --epochs 5 --batch 32
```

**Giao diện TUI** (form trong terminal, cần `pip install npyscreen`):

```bash
python3 scripts/train_tui.py
```

TUI dùng **một cửa sổ main chia đôi thành 2 form con**:
- **nửa trên** chia 2/3 – 1/3: bên trái (`ConfigPanel`) là cấu hình backend (CPU/OpenCL/CUDA), checkbox lựa chọn xếp ngang và các trường tham số chia cột; bên phải (`DevicePanel`) hiển thị thông tin máy hiện tại (CPU, số core, RAM, GPU, OpenCL/CUDA, OS);
- **nửa dưới** (`TrainPanel`): nút **Train / Stop / Quit**, **thanh tiến độ** theo vòng train/eval và bảng **Precision / Recall / Accuracy (và loss) theo epoch** cho cả train lẫn test, kèm cột **LR** và **thời gian mỗi epoch** khi terminal đủ rộng, cập nhật real-time.

Bấm **Dừng** để dừng giữa chừng hoặc **Thoát** (`Ctrl-C`/`Ctrl-Q`) để kết thúc. TUI tự bật `PROGRESS_BAR=1` và tắt `BATCH_LOG`/`RESOURCE_REPORT` để terminal gọn.

Hướng dẫn chi tiết về cài đặt, dataset, tham số dòng lệnh, biến môi trường, thanh tiến trình, log/CSV, profiling và resource monitor: [`docs/usage.md`](docs/usage.md).
