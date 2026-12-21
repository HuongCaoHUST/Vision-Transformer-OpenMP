# Hướng dẫn sử dụng và vận hành

## Yêu cầu

- Linux hoặc môi trường có `bash`
- GCC/G++, GNU Make
- OpenMP
- OpenCV 4 và `opencv4.pc`
- OpenCL development files (`CL/cl.h` + `libOpenCL`) cho trainer GPU + OpenCL
- CUDA Toolkit (`nvcc`) cho trainer GPU + CUDA (tuỳ chọn)
- Thư viện header-only [`indicators`](https://github.com/p-ranav/indicators) để vẽ thanh tiến trình (đã có sẵn ở `include/third_party/indicators/indicators.hpp`)

Cài dependency tự động trên Linux (OpenCV + OpenCL; thêm `--with-cuda` nếu muốn cài CUDA Toolkit):

```bash
chmod +x install_dependencies.sh
./install_dependencies.sh
# hoặc cài kèm CUDA (Debian/Ubuntu: nvidia-cuda-toolkit, Arch: cuda)
./install_dependencies.sh --with-cuda
```

Script tự nhận diện Debian/Ubuntu, Fedora/RHEL hoặc Arch Linux. Sau khi cài xong:

```bash
make
```

Trên Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential pkg-config libopencv-dev
```

## Docker

Repo có sẵn `Dockerfile`, `.dockerignore` và `docker-compose.yml` (Ubuntu 24.04, build sẵn các binary trong `/workspace/build`).

Build image:

```bash
docker compose build
# hoặc
docker build -t vision-transformer-openmp:latest .
```

Chạy trainer CPU + OpenMP (mount dataset read-only và thư mục `runs` để ghi CSV):

```bash
docker compose run --rm train-cpu ./build/train_cifar10 3 100
```

Chạy trainer GPU + OpenCL (map thiết bị `/dev/dri` từ host; image có sẵn `intel-opencl-icd`):

```bash
docker compose run --rm train-gpu ./build/train_cifar10_gpu 5 5000 32
```

Không dùng compose:

```bash
docker run --rm -it \
  -v "$PWD/datasets:/workspace/datasets:ro" \
  -v "$PWD/runs:/workspace/runs" \
  -e OMP_NUM_THREADS=4 \
  vision-transformer-openmp:latest \
  ./build/train_cifar10 3 100

# GPU OpenCL
docker run --rm -it \
  --device /dev/dri:/dev/dri \
  -v "$PWD/datasets:/workspace/datasets:ro" \
  -v "$PWD/runs:/workspace/runs" \
  vision-transformer-openmp:latest \
  ./build/train_cifar10_gpu 5 5000 32

# Shell / inference trong container
docker compose run --rm train-cpu bash
docker compose run --rm train-cpu ./build/inference 0010.png build/model.vitw
```

Lưu ý: `datasets/` không được copy vào image để giữ image gọn và vì dữ liệu lớn; luôn mount `./datasets:/workspace/datasets:ro`. Nếu máy không có GPU Intel hoặc không có `/dev/dri`, chỉ chạy service `train-cpu`; các test CPU (`make test-patches`, `make test-cifar10`) chạy bình thường. Có thể đổi số thread bằng `OMP_NUM_THREADS=8 docker compose run ...`, và đổi tham số train bằng cách truyền command như các ví dụ trên.

## Dataset

Loader yêu cầu ảnh `.png`, `.jpg` hoặc `.jpeg`, kích thước `32x32`, theo cấu trúc:

```text
datasets/cifar10/
├── train/
│   ├── airplane/ automobile/ bird/ cat/ deer/
│   ├── dog/ frog/ horse/ ship/ truck/
└── test/
    ├── airplane/ automobile/ bird/ cat/ deer/
    └── dog/ frog/ horse/ ship/ truck/
```

Nhãn được ánh xạ theo thứ tự: `airplane=0`, `automobile=1`, `bird=2`, `cat=3`, `deer=4`, `dog=5`, `frog=6`, `horse=7`, `ship=8`, `truck=9`.

Ảnh được đọc ở dạng channels-last `[32, 32, 3]` và chuẩn hóa pixel về `[0, 1]`.

Kiểm tra loader:

```bash
make test-cifar10
```

## Build và chạy

```bash
make
make train-cifar10
```

Train nhận hai tham số:

```text
./build/train_cifar10 [số_epoch] [số_sample_tối_đa] [file_weights_output]
```

`0` ở tham số sample nghĩa là dùng toàn bộ split tương ứng. Ví dụ:

```bash
# 3 epoch, tối đa 100 sample train và 100 sample test
./build/train_cifar10 3 100

# 10 epoch trên toàn bộ train/test
./build/train_cifar10 10 0

# train và lưu trọng số theo format của code C/C++ này
./build/train_cifar10 3 100 build/model.vitw
```

Chạy inference trên một ảnh:

```bash
make inference IMAGE=0010.png WEIGHTS=build/model.vitw
# hoặc
./build/inference 0010.png build/model.vitw
```

Ảnh inference phải có kích thước `32x32x3`. Chương trình in ra tên class và xác suất dự đoán. File weights phải được tạo bởi chương trình train của repository này.

Mặc định:

```text
epochs       = 1
max_samples  = 100
learning_rate = 0.001
```

## Huấn luyện trên GPU (OpenCL)

Ngoài trainer CPU + OpenMP (`train_cifar10`) còn có một backend **OpenCL** chạy toàn bộ forward + backward trên GPU (Intel iGPU, NVIDIA, AMD...) theo **minibatch SGD**:

```bash
make train-cifar10-gpu GPU_EPOCHS=5 GPU_SAMPLES=5000 GPU_BATCH=32
# hoặc trực tiếp
./build/train_cifar10_gpu [số_epoch] [số_sample_tối_đa] [batch_size] [file_weights_output]
```

Tham số mặc định: `epochs=1`, `max_samples=100`, `batch_size=32`. `0` ở sample nghĩa là toàn bộ split.

### Chọn thiết bị OpenCL (iGPU Intel, NVIDIA, AMD...)

Khi khởi động, backend OpenCL liệt kê các thiết bị GPU khả dụng ra `stderr` kèm chỉ số, ví dụ:

```
[opencl_vit] 2 OpenCL device(s) available:
[opencl_vit]   [0] NVIDIA Corporation / NVIDIA GeForce RTX 3060
[opencl_vit]   [1] Intel(R) Corporation / Intel(R) Iris(R) Xe Graphics
[opencl_vit] selected device: NVIDIA Corporation / NVIDIA GeForce RTX 3060
```

Mặc định chọn GPU đầu tiên. Dùng 2 biến môi trường để chọn chủ động:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `OPENCL_DEVICE_VENDOR` | (không lọc) | chuỗi con (không phân biệt hoa thường) khớp với `vendor name`, vd `intel`, `nvidia`, `amd`, `iris`, `rtx` |
| `OPENCL_DEVICE_INDEX` | `0` | chỉ số trong danh sách thiết bị (sau khi lọc theo vendor) |

```bash
# train trên iGPU Intel
OPENCL_DEVICE_VENDOR=intel ./build/train_cifar10_gpu 5 5000 32

# train trên GPU NVIDIA (qua OpenCL ICD)
OPENCL_DEVICE_VENDOR=nvidia ./build/train_cifar10_gpu 5 5000 32

# nếu có nhiều NVIDIA GPU, chọn cái thứ 2
OPENCL_DEVICE_VENDOR=nvidia OPENCL_DEVICE_INDEX=1 ./build/train_cifar10_gpu 5 5000 32
```

Nếu không có thiết bị nào khớp, chương trình in `no device matches ...` và dừng.

### Learning rate và lịch trình giảm lr

Biến môi trường điều khiển learning rate của trainer GPU:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `GPU_LR` | `0.001` | learning rate ban đầu |
| `GPU_LR_DECAY` | (không giảm) | `linear` (giảm tuyến tính) hoặc `cosine` |
| `GPU_LR_MIN` | `0.0` | lr nhỏ nhất ở epoch cuối |

```bash
# linear decay: 0.032 -> 0.001
GPU_LR=0.032 GPU_LR_DECAY=linear GPU_LR_MIN=0.001 ./build/train_cifar10_gpu 60 0 32

# cosine decay
GPU_LR=0.032 GPU_LR_DECAY=cosine GPU_LR_MIN=0 ./build/train_cifar10_gpu 60 0 32
```

`lr` từng epoch được in trong dòng `Epoch ... - lr: ...`. Với batch lớn nên dùng `GPU_LR ≈ 0.001 × batch` (linear scaling) kèm decay để tránh dao động ở cuối.

### Điểm khác so với trainer CPU

| Khía cạnh | CPU `train_cifar10` | GPU `train_cifar10_gpu` |
|---|---|---|
| Thiết bị | CPU, OpenMP (8 thread) | GPU, OpenCL (chọn bằng `OPENCL_DEVICE_VENDOR`) |
| Cập nhật tham số | online SGD (1 sample = 1 update) | minibatch SGD (1 batch = 1 update) |
| Loss/gradient | chính xác theo CPU | float32, thứ tự cộng FMA có thể khác CPU → **gần đúng, không bit-identical** |
| Đánh giá mỗi epoch | CPU forward | GPU forward (logits đọc về host để tính metric) |

Vì minibatch gộp gradient nên **số lần update mỗi epoch ít hơn** (5000 sample ÷ batch 32 = 156 update, trong khi online SGD là 5000 update). Kết quả là accuracy mỗi epoch thấp hơn một chút so với online SGD với cùng số epoch; muốn tương đương thì tăng số epoch hoặc chỉnh `lr`.

### Kiểm chứng đúng (test)

```bash
make test-opencl
```

Test này so khớp logits GPU với CPU ở cùng điểm khởi tạo (sai khác ~1e-6) và **gradient-check bằng sai phân hữu hạn** trên một số tham số (sai số tương đối ~1e-4).

### Số liệu tham khảo (i5-11320H, Iris Xe, 5000 sample)

| | train (s) | eval (s) | tổng epoch (s) |
|---|---|---|---|
| CPU online SGD (8 thread) | ~43 | ~18 | ~61 |
| GPU minibatch (batch 32) | ~5.7 | ~4.4 | ~10 |

Trainer GPU nhanh hơn ~7× ở phần tính toán. Kernel nguồn nằm ở `src/opencl_vit_kernels.cl`, host ở `src/opencl_vit.c`, có thể trỏ tới file kernel khác bằng biến `OPENCL_VIT_KERNELS`.


Sau mỗi epoch chương trình in:

- train loss/accuracy/precision/recall/F1 sau khi hoàn tất toàn bộ update của epoch;
- test loss/accuracy/precision/recall/F1;
- số update thành công và sample lỗi;
- thời gian epoch và tốc độ update.

## Huấn luyện trên GPU (CUDA / NVIDIA)

Ngoài backend OpenCL còn có backend **CUDA** (`include/cuda_vit.h`, `src/cuda_vit.cu`, `train_cifar10_cuda.cpp`, `test_cuda_vit.cpp`) với cùng API/kiến trúc minibatch SGD. Target CUDA chỉ được build khi gọi riêng, nên `make` và `make train-cifar10` vẫn dùng được trên máy không có CUDA.

Yêu cầu để chạy CUDA:

- NVIDIA GPU + driver CUDA
- CUDA Toolkit có `nvcc` (mặc định tìm trong `PATH`, `CUDA_HOME=/usr/local/cuda`)

Train:

```bash
# tương đương trainer OpenCL: [epochs] [max_samples] [batch_size] [weights_output]
make train-cifar10-cuda GPU_EPOCHS=5 GPU_SAMPLES=5000 GPU_BATCH=32
# hoặc build rồi chạy trực tiếp
make build/train_cifar10_cuda
./build/train_cifar10_cuda 5 5000 32 build/model.vitw
```

Biến môi trường learning-rate: dùng `CUDA_LR`, `CUDA_LR_DECAY`, `CUDA_LR_MIN`; nếu không set sẽ fallback sang `GPU_LR`, `GPU_LR_DECAY`, `GPU_LR_MIN` như trainer OpenCL:

```bash
CUDA_LR=0.032 CUDA_LR_DECAY=cosine CUDA_LR_MIN=0 ./build/train_cifar10_cuda 60 0 32
```

Kiểm chứng đúng trên máy có CUDA:

```bash
make test-cuda
```

Test so khớp logits CPU và CUDA ở cùng điểm khởi tạo, gradient-check bằng sai phân hữu hạn rồi chạy vài bước train thử.

Tùy chọn build:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `NVCC` | `nvcc` | đường dẫn tới trình biên dịch CUDA |
| `CUDA_HOME` | `/usr/local/cuda` | thư mục CUDA Toolkit (dùng cho `-lcudart`) |
| `CUDA_ARCH` | `native` | kiến trúc GPU; có thể set `sm_75`, `sm_86`, ... nếu muốn build cho máy khác |

Nếu máy không có `nvcc`, các lệnh `make train-cifar10-cuda` / `make test-cuda` sẽ in thông báo thiếu CUDA Toolkit và dừng; dùng `make train-cifar10` (CPU + OpenMP) hoặc `make train-cifar10-gpu` (OpenCL) thay thế.

## Thanh tiến trình (indicators)

Khi chạy trực tiếp trong terminal, cả `train_cifar10` và `train_cifar10_gpu` hiển thị **thanh tiến trình** (vẽ trên `stderr`) cho từng epoch:

```text
Epoch 1/3 [=========>                              ] 23% [00m:11s<00m:35s] loss 2.1043 | avg 2.3105 | lr 0.0010 |  128.4 samples/s
```

- Thanh tiến trình của trainer CPU có thêm loss, avg loss, lr, samples/s; sau vòng train là hai thanh `eval train` / `eval test` (loss và accuracy tạm tính).
- Trainer GPU cũng có thanh cho vòng train và hai vòng đánh giá.
- Thanh chỉ vẽ lại tối đa mỗi 100 ms để không làm chậm vòng train; luôn cập nhật ở bước cuối để đạt 100%.
- `stdout` vẫn chỉ chứa log thường (dòng `Epoch ... - ...`, profiler, resource), nên có thể pipe/ghi file bình thường.

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `PROGRESS_BAR` | bật khi `stderr` là terminal | `0`/`off` để tắt, `1`/`on` để bật kể cả khi không phải terminal |

Khi thanh tiến trình đang bật và `stdout` cũng là terminal, log từng batch của trainer CPU sẽ được ẩn để không phá thanh. Nếu `stdout` bị pipe/ghi file (ví dụ `| tee ...`) thì log từng batch vẫn được ghi đầy đủ.

Bảng `Resource usage` (và các dòng `[res ...]` nếu bật sampler) cũng được ẩn mặc định khi thanh tiến trình đang bật để terminal gọn; CSV vẫn ghi bình thường nếu đặt `RESOURCE_CSV`/`RESOURCE_SAMPLE_CSV`. Bật lại bằng `RESOURCE_REPORT=1` (và `RESOURCE_SAMPLE_PRINT=1` cho sampler).

```bash
# tắt thanh tiến trình, quay lại log từng batch như cũ
PROGRESS_BAR=0 ./build/train_cifar10 3 100

# ép bật thanh tiến trình khi không chạy trong terminal
PROGRESS_BAR=1 ./build/train_cifar10_gpu 3 100 32
```

### Launcher và TUI

Nếu không muốn gõ trực tiếp binary và biến môi trường, dùng launcher hoặc TUI:

```bash
# Launcher CLI / hỏi tương tác (Enter = mặc định)
python3 scripts/train.py --backend gpu --epochs 60 --batch 32 --lr 0.032 --decay cosine
python3 scripts/train.py --backend cpu --epochs 20 --threads 4
python3 scripts/train.py --backend cuda --epochs 60 --batch 32 --lr 0.032 --decay cosine
python3 scripts/train.py --dry-run --backend gpu --epochs 5 --batch 32

# TUI (cần pip install npyscreen)
python3 scripts/train_tui.py
```

Launcher tự set `OMP_NUM_THREADS` cho CPU và `GPU_LR`/`GPU_LR_DECAY`/`GPU_LR_MIN` (hoặc `CUDA_LR*` cho CUDA), rồi chạy binary từ gốc repo. TUI hiển thị **một cửa sổ main**: hàng trên chia 2/3 cho form cấu hình tham số (`ConfigPanel`: checkbox xếp ngang, các trường chia cột) và 1/3 cho thông tin máy (`DevicePanel`: CPU, số core, RAM, GPU, OpenCL/CUDA, OS); bên dưới là form Train (`TrainPanel`) gồm nút **Train / Stop / Quit**, thanh tiến độ (đọc progress bar trên `stderr`) và bảng Precision/Recall/Accuracy/loss theo epoch (kèm cột LR và thời gian mỗi epoch khi terminal đủ rộng) (đọc stdout). Dùng **Stop** để dừng giữa chừng hoặc **Quit** (`Ctrl-C`/`Ctrl-Q`). TUI tự đặt `PROGRESS_BAR=1`, `BATCH_LOG=0`, `RESOURCE_REPORT=0`, `LC_NUMERIC=C`.

## Log từng batch (theo dõi từng bước)

Vì batch size = 1, mỗi batch là một sample, nên khi thanh tiến trình tắt (hoặc khi `stdout` không phải terminal) chương trình in **một dòng cho mỗi batch**:

```text
Per-batch log: every batch (BATCH_LOG=0 to disable)
Epoch 1/1 - batch 1/5 - loss: 3.967950 - avg step loss: 3.967950 - lr: 0.001000 - samples/s: 146.57 - elapsed: 0.01 s
Epoch 1/1 - batch 2/5 - loss: 3.513950 - avg step loss: 3.740950 - lr: 0.001000 - samples/s: 160.55 - elapsed: 0.01 s
Epoch 1/1 - batch 3/5 - loss: 0.708376 - avg step loss: 2.730092 - lr: 0.001000 - samples/s: 162.51 - elapsed: 0.02 s
```

| Trường | Ý nghĩa |
|---|---|
| `batch i/N` | sample thứ `i` trong epoch (dataset đã shuffle) |
| `loss` | cross-entropy của riêng batch này, đo **trước** khi update |
| `avg step loss` | trung bình `loss` của các batch đã chạy trong epoch |
| `lr` | learning rate hiện tại |
| `samples/s` | tốc độ trung bình từ đầu epoch (sample/s, bằng update/s vì batch = 1) |
| `elapsed` | thời gian từ đầu epoch tới batch này |

Dòng được `flush` ngay, nên xem được real-time kể cả khi pipe qua `tee`/file. Nếu một batch lỗi (đọc ảnh hỏng, `train_step` trả lỗi) thì in `... - failed` để không bị hụt số thứ tự.

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `BATCH_LOG` | bật | `0` hoặc `off` để tắt log từng batch (khi thanh tiến trình tắt) |
| `BATCH_LOG_EVERY` | `1` | chỉ in mỗi N batch (ví dụ `50`); batch cuối của epoch luôn được in |

```bash
# in mọi batch
OMP_NUM_THREADS=4 ./build/train_cifar10 5 50000

# theo dõi thưa hơn: 1 dòng mỗi 100 batch
BATCH_LOG_EVERY=100 OMP_NUM_THREADS=4 ./build/train_cifar10 20 50000 | tee runs/train_$(date +%s).log

# tắt hẳn log từng batch (chỉ còn log theo epoch)
BATCH_LOG=0 OMP_NUM_THREADS=4 ./build/train_cifar10 20 50000
```

Lưu ý phân biệt hai con số loss:

- `loss` / `avg step loss` trong log từng batch là loss **lúc train**, đo trước mỗi lần update (nên khá nhiễu, dao động mạnh giữa các sample).
- `train loss` trong dòng `Epoch ...` là loss **forward-only sau khi epoch đã update xong** (cùng pass với accuracy/precision/recall), nên thấp hơn và ổn định hơn.

Log từng batch chỉ là I/O in ra, không ảnh hưởng phép tính: với 200 sample/1 epoch loss vẫn `2.403251` (test `2.552603`) như khi tắt log.

## Độ đo đánh giá (precision, recall, F1) và CSV theo epoch

```text
Epoch 1/2 - train loss: 2.403251 - train accuracy: 13.00% - train precision: 8.63% - train recall: 13.71% - train f1: 10.59% - test loss: 2.552603 - test accuracy: 12.50% - test precision: 4.49% - test recall: 11.15% - test f1: 6.40% - ...
```

Cách tính (multi-class, CIFAR-10 có 10 class):

| Độ đo | Công thức | Ghi chú |
|---|---|---|
| accuracy | `correct / total` | đã có từ trước |
| precision (macro) | `TP_c / (TP_c + FP_c)` rồi lấy trung bình theo class | class không được dự đoán → precision 0 |
| recall (macro) | `TP_c / (TP_c + FN_c)` rồi lấy trung bình theo class | class không xuất hiện trong split → recall 0 |
| F1 (macro) | `2PR / (P + R)` từ precision/recall macro | |

Macro-average chạy trên các class **có mặt trong split** (có trong nhãn thật hoặc trong dự đoán). Với bài toán single-label nhiều class, micro-precision = micro-recall = accuracy, nên chỉ số macro mới cho biết thêm thông tin (model có bỏ rơi một class nào không). Vì vậy log dùng macro; accuracy vẫn được giữ riêng để so sánh trực tiếp với các lần chạy trước.

Metrics được tính trong cùng evaluation pass với accuracy (sau khi epoch đã update xong), nên `train_*` là hiệu năng trên tập train tại thời điểm cuối epoch, `test_*` là trên tập test.

### CSV theo epoch

Mặc định ghi `runs/metrics.csv` (thư mục `runs/` được tạo nếu chưa có), mỗi epoch một dòng, `fflush` ngay sau mỗi epoch nên đọc được cả khi đang train:

```csv
epoch,epochs,threads,train_loss,train_accuracy,train_precision,train_recall,train_f1,test_loss,test_accuracy,test_precision,test_recall,test_f1,updates,failed,train_samples,test_samples,epoch_seconds,updates_per_second
1,2,4,2.403251,13.00,8.63,13.71,10.59,2.552603,12.50,4.49,11.15,6.40,200,0,200,200,1.903840,105.05
2,2,4,2.423958,14.50,6.59,15.47,9.24,2.493468,14.50,5.90,15.45,8.54,200,0,200,200,1.782145,112.22
```

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `METRICS_CSV` | `runs/metrics.csv` | đổi đường dẫn file |
| `METRICS_CSV=0` (hoặc `off`) | | tắt ghi CSV |

```bash
METRICS_CSV=runs/run_lr001.csv OMP_NUM_THREADS=4 ./build/train_cifar10 5 200
```

Đây chỉ là bookkeeping (đếm TP/FP/FN), không ảnh hưởng update, nên loss vẫn `2.403251` như trước khi thêm.

### Dựng lại CSV từ log terminal

Khi không bật `METRICS_CSV` (hoặc file CSV bị lỗi/ghi dở), có thể dựng lại bảng metric theo epoch từ chính log stdout:

```bash
make metrics-from-log                                  # log -> runs/validation_metrics.csv
./scripts/log_to_csv.sh log runs/validation_metrics.csv # hoặc gọi trực tiếp
./scripts/log_to_csv.sh path/to/other.log /tmp/m.csv
```

Script đọc các dòng tổng kết `Epoch N/M - ... - updates: ...`, giữ lần xuất hiện cuối cùng của mỗi epoch (log có thể chứa nhiều lần chạy hoặc lần chạy bị `^C`), bỏ qua dòng log từng batch (`Epoch N/M - batch i/N - ...`), sắp xếp theo epoch và xuất:

```csv
epoch,epochs,train_loss,train_accuracy,train_precision,train_recall,train_f1,val_loss,val_accuracy,val_precision,val_recall,val_f1,updates,failed,epoch_seconds,train_updates_per_second
1,20,1.582894,42.55,43.31,42.55,42.93,1.596756,41.95,41.52,41.95,41.74,50000,0,478.929219,127.87
...
20,20,0.845671,69.44,70.66,69.44,70.05,1.290806,54.63,55.72,54.63,55.17,50000,0,494.960742,122.92
```

Repo không có validation split riêng (xem [`training_pipeline.md`](training_pipeline.md)): sau mỗi epoch chương trình đánh giá trên train và test, nên **`val_*` chính là `test_*` trong log** — đặt tên `val_*` cho đúng mục đích theo dõi validation. Sau khi ghi file, script in tóm tắt epoch tốt nhất:

```text
Da ghi runs/validation_metrics.csv (20 epoch)
  val_accuracy tot nhat : 55.80% (epoch 13)
  val_f1 tot nhat       : 56.03% (epoch 13)
  val_loss nho nhat     : 1.2430 (epoch 13)
  epoch cuoi (20)      : train_acc 69.44% | val_acc 54.63% | gap 14.81 diem | val_loss 1.2908
```

Lưu ý: `train_updates_per_second` lấy từ log, tính trên riêng vòng train; còn `updates_per_second` trong `runs/metrics.csv` (do chương trình ghi) tính trên cả epoch gồm evaluation, nên hai số khác nhau.

## Đo thời gian từng giai đoạn (profiling)

Sau mỗi epoch, chương trình in thêm bảng breakdown để thấy giai đoạn nào chiếm nhiều thời gian:

```text
=== Epoch 1/1 breakdown ===
epoch wall        :     4.0205 s
measured (loop+ev):     4.0205 s  (100.0%)
unaccounted       :     0.0000 s

stage                                                  total(s)   %wall  cores    ms/call      calls
-----------------------------------------------------------------------------------------------
training loop (samples + data load)                      3.1943    79.5   3.96   3194.325          1
  data load (cv::imread)                                   0.0189     0.5   1.00      0.094        200
  train step (forward + backward + update)                 3.1753    79.0   3.97     15.876        200
    forward                                                  0.4034    10.0   3.89      2.017        200
      ...
    backward + update                                        2.7715    68.9   3.96     13.858        200
      ...
evaluation (train + test)                                0.8261    20.5   1.00    826.141          1
  ...
```

Các cột:

| Cột | Ý nghĩa |
|---|---|
| `total(s)` | tổng thời gian tích lũy của stage trong epoch |
| `%wall` | tỷ lệ so với thời gian epoch |
| `cores` | `CPU time / wall time` của stage, tức số core trung bình đang bận (2.00 = dùng 2 core) |
| `ms/call` | thời gian trung bình mỗi lần gọi |
| `calls` | số lần gọi trong epoch |

Cây giai đoạn:

```text
training loop
├── data load (cv::imread)
└── train step
    ├── forward
    │   ├── patch embedding / CLS token / positional embedding
    │   ├── encoder blocks
    │   │   ├── LayerNorm 1
    │   │   ├── self-attention (Q/K/V, scores + softmax, output projection)
    │   │   ├── residual add
    │   │   ├── LayerNorm 2
    │   │   └── MLP (linear 1, GELU, linear 2)
    │   └── classifier
    ├── cross-entropy loss
    └── backward + update
        ├── dL/dCLS feature gradient / classifier update
        ├── encoder blocks
        │   ├── forward recompute
        │   ├── MLP backward (recompute, input grads, weight updates)
        │   ├── LayerNorm 2 backward / residual / self-attention backward
        │   └── LayerNorm 1 backward
        └── positional embedding / CLS token / patch embedding
evaluation (train + test)
├── data load / forward / loss
└── train split / test split
```

Ghi chú:

- Các stage bên trong layer chỉ được đo khi `profiler_scope` là `PROF_SCOPE_TRAIN`; evaluation chạy với scope tắt nên chi phí eval không bị trộn vào breakdown forward/backward.
- Profiler dùng `clock_gettime(CLOCK_MONOTONIC)` và chỉ đặt timer quanh từng khối, không đặt trong vòng lặp trong cùng, nên overhead không đáng kể.
- Bộ đếm là biến global và **chưa thread-safe**, phù hợp với code train tuần tự hiện tại. Khi song song hóa bằng OpenMP cần dùng accumulator riêng cho từng thread (hoặc chỉ đo phần chạy serial).
- Code profiler: `include/profiler.h`, `src/profiler.c`.

## Đo mức sử dụng tài nguyên (CPU theo core, RAM)

Song song với profiler thời gian, chương trình lấy snapshot tài nguyên ở đầu và cuối mỗi epoch rồi in phần chênh lệch:

```text
=== Resource usage: Epoch 1/1 ===
wall time           :   2.1217 s
process CPU (u+s)   :   8.4271 s  -> 3.97 cores busy on average
                        99.3% of 4 requested threads | system busy 61.8%
background/other    :     1.44 cores busy (measurement noise)
memory              : RSS 54.3 MB | peak 54.3 MB | VSZ 201.6 MB
faults / switches   : minor +130 | major +0 | vol ctx +3 | invol ctx +890 | threads 4
per-core busy %      : cpu0   22.1% cpu1   78.7% cpu2   92.9% cpu3   99.5%
per-core busy %      : cpu4   99.5% cpu5   45.5% cpu6   28.4% cpu7   25.4%
                      4 core(s) above 50% | busiest 99.5% | quietest 22.1%
note: per-core % is system-wide (other processes included); compare with background/other above.
```

Cách đọc:

| Dòng | Ý nghĩa |
|---|---|
| `process CPU (u+s)` | tổng CPU time của mọi thread (user + system), lấy từ `getrusage(RUSAGE_SELF)` |
| `cores busy` | `process CPU / wall` — **số core trung bình thực sự bận**; lý tưởng bằng số thread |
| `% of N requested` | hiệu suất song song so với `OMP_NUM_THREADS`; thấp nghĩa là còn nhiều đoạn serial |
| `system busy` | % thời gian tất cả logical CPU không idle, từ `/proc/stat` |
| `background/other` | `system busy` trừ phần của process — dùng để phát hiện máy đang có tải khác |
| `per-core busy %` | % bận của từng logical CPU, tính từ delta các cột trong `/proc/stat` |
| `memory` | `VmRSS`, `VmHWM` (đỉnh RSS) và `VmSize` từ `/proc/self/status` |
| `faults / switches` | page fault và context switch (voluntary/involuntary) trong epoch |
| `threads` | số thread của process ở cuối epoch (OpenMP pool + main) |

Cột `cores` trong bảng profiler cũng dùng cùng ý tưởng: `CPU time của stage / wall time của stage`. Ví dụ `backward + update` = 3.96 nghĩa là stage đó dùng trung bình ~4 core, còn `cross-entropy loss` = 1.00 nghĩa là hoàn toàn serial. Stage nào không có số đo (các stage con bên trong layer) sẽ hiện `-`.

### Xuất CSV để vẽ biểu đồ

```bash
RESOURCE_CSV=runs/resource.csv OMP_NUM_THREADS=4 ./build/train_cifar10 3 200
```

Mỗi epoch một dòng: `epoch,threads,requested_threads,wall_s,cpu_s,cores_busy,util_pct,rss_mb,peak_rss_mb,vsz_mb,minor_faults,major_faults,vol_ctx_sw,invol_ctx_sw,core0_pct,...,coreN_pct`. Số cột `coreN_pct` bằng số logical CPU của máy.

### Log theo thời gian (lấy mẫu mỗi N ms)

Ngoài snapshot theo epoch, có một sampler chạy nền lấy mẫu theo chu kỳ:

```bash
RESOURCE_SAMPLE_MS=2000 OMP_NUM_THREADS=4 ./build/train_cifar10 3 200
```

Mỗi mẫu in một dòng:

```text
Resource sampling every 2000 ms -> runs/resource_samples.csv
[res    2.00s] 3.99 cores | RSS  54.4 MB (peak  54.4) | core%  94  90  23 100  28  31 100  29
[res    4.00s] 3.97 cores | RSS  54.4 MB (peak  54.4) | core% 100 100  26 100  32  30 100  40
[res    6.00s] 3.98 cores | RSS  54.4 MB (peak  54.4) | core% 100 100  24 100  36  26  99  38
```

Cột `t_s` là thời gian kể từ lúc bắt đầu train. Mỗi dòng là trung bình của **khoảng giữa hai mẫu**, không phải trung bình cộng dồn, nên nhìn được dao động theo thời gian (ví dụ đoạn eval dùng 1 core, đoạn MLP dùng 4 core).

Biến môi trường:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `RESOURCE_SAMPLE_MS` | không set (tắt) | chu kỳ lấy mẫu, tính bằng ms; set để bật sampler |
| `RESOURCE_SAMPLE_CSV` | `runs/resource_samples.csv` | file CSV của chuỗi mẫu |
| `RESOURCE_SAMPLE_PRINT` | `1` (tắt khi bật progress bar) | `0` để tắt các dòng `[res ...]` trên stdout, chỉ ghi CSV; `1` để bật lại |
| `RESOURCE_REPORT` | bật (tắt khi bật progress bar) | `0` để tắt bảng `Resource usage`, `1` để bật lại |
| `RESOURCE_CSV` | không set | CSV tổng hợp theo epoch (mục trước) |

CSV mẫu: `t_s,cpu_s,cores_busy,rss_mb,peak_rss_mb,threads,vol_ctx_sw,invol_ctx_sw,core0_pct,...,coreN_pct` — mỗi dòng là một mẫu, sẵn sàng để vẽ bằng gnuplot/pandas.

Lưu ý:

- Sampler là **một thread thêm** (process sẽ có 5 thread khi `OMP_NUM_THREADS=4`). Mỗi mẫu chỉ tốn vài chục µs đọc `/proc`, nhưng thread này vẫn tranh CPU với pool OpenMP. Với chu kỳ 2 s, ảnh hưởng nằm trong nhiễu đo; với chu kỳ 100 ms vẫn dùng được nhưng nên so sánh với lần chạy không bật sampler.
- Sampler chỉ đọc `/proc` + `getrusage`, không can thiệp dữ liệu train, nên loss không đổi.
- Muốn **không** thêm thread nào vào process thì dùng công cụ ngoài (`pidstat 1`) thay vì sampler.

### Lưu ý khi đọc số

- `per-core busy %` là **toàn hệ thống**, không riêng process này. Đo trên máy rảnh và kiểm tra `background/other` gần 0 để có số sạch.
- `cores busy` tính cả thời gian thread OpenMP **spin-wait** giữa các vùng song song. libgomp mặc định quay vòng chờ một lúc rồi mới ngủ, nên các stage serial như `data load` có thể hiện `cores` > 1. So sánh hai chế độ:

  ```bash
  OMP_NUM_THREADS=4 ./build/train_cifar10 1 200                          # spin-wait (mặc định)
  OMP_WAIT_POLICY=passive OMP_NUM_THREADS=4 ./build/train_cifar10 1 200  # ngủ khi chờ
  ```

  Trên máy 4 core / 8 thread: mặc định ~3.94 cores busy và 2.34 s; `passive` ~2.07 cores busy và 2.72 s nhưng ~32k voluntary context switch mỗi epoch. Spin-wait tốn CPU nhưng epoch nhanh hơn ~16%. Muốn đo "CPU hữu ích" thì dùng `passive`; muốn đo throughput thì để mặc định.
- RSS rất nhỏ (~54 MB) vì dataset đọc từng ảnh và model chỉ 64 chiều embedding — bộ nhớ không phải nút thắt ở cấu hình này.
- `resource_monitor` chỉ đọc `/proc` và `getrusage`, không tạo thread, không ảnh hưởng kết quả toán học (loss vẫn `2.403251` như trước khi thêm).

### Công cụ ngoài (khi cần chi tiết hơn)

```bash
# CPU theo core, RSS, context switch của process đang chạy, mỗi 1 giây
pidstat -u -r -w -p $(pgrep -n train_cifar10) 1

# peak RSS + page fault + context switch của cả lần chạy
/usr/bin/time -v env OMP_NUM_THREADS=4 ./build/train_cifar10 1 200

# IPC, cache miss, branch miss; -r 3 để lấy trung bình nhiều lần
perf stat -r 3 -e task-clock,cycles,instructions,cache-misses,branches ./build/train_cifar10 1 200

# Nếu chạy trong container / cgroup v2
cat /sys/fs/cgroup/cpu.stat /sys/fs/cgroup/memory.peak
```

`pidstat` và `perf` cho số chính xác hơn nhưng không gắn được với từng epoch/stage; logger trong chương trình trả lời trực tiếp câu hỏi "epoch này dùng bao nhiêu core, tốn bao nhiêu RAM, stage nào chưa song song".

Code: `include/resource_monitor.h`, `src/resource_monitor.c`.

## Các lệnh kiểm tra khác

```bash
# Kiểm tra patch embedding, encoder, logits và full ViT update
make test-patches

# Chạy demo forward với 0010.png
make run

# Xóa binary build
make clean
```

`dowload_datasets.py` là script mẫu dùng Ultralytics và không tự tạo đúng cấu trúc thư mục mà loader C++ yêu cầu.
