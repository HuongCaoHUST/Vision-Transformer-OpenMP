# Vision Transformer OpenMP

<p align="center">
  <img src="docs/assets/icons/c.svg" alt="C" height="44">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/assets/icons/openmp.svg" alt="OpenMP" height="28">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/assets/icons/opencl.svg" alt="OpenCL" height="44">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/assets/icons/cuda.svg" alt="CUDA" height="44">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/assets/icons/opencv.svg" alt="OpenCV" height="44">
</p>
<p align="center">
  <b>C</b> &nbsp;·&nbsp; <b>OpenMP</b> &nbsp;·&nbsp; <b>OpenCL</b> &nbsp;·&nbsp; <b>CUDA</b> &nbsp;·&nbsp; <b>OpenCV</b>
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

Hướng dẫn chi tiết về cài đặt, dataset, tham số dòng lệnh, biến môi trường, thanh tiến trình, log/CSV, profiling và resource monitor: [`docs/usage.md`](docs/usage.md).
