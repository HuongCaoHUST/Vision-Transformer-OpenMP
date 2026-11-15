# Vision Transformer OpenMP

Triển khai Vision Transformer (ViT) bằng C/C++, OpenCV và OpenMP. Pipeline đọc CIFAR-10 dạng thư mục, huấn luyện toàn bộ ViT với batch size = 1 và đánh giá trên train/test sau mỗi epoch.

## Yêu cầu

- Linux hoặc môi trường có `bash`
- GCC/G++, GNU Make
- OpenMP
- OpenCV 4 và `opencv4.pc`

Cài dependency tự động trên Linux:

```bash
chmod +x install_dependencies.sh
./install_dependencies.sh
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

Sau mỗi epoch chương trình in:

- train loss/accuracy sau khi hoàn tất toàn bộ update của epoch;
- test loss/accuracy;
- số update thành công và sample lỗi;
- thời gian epoch và tốc độ update.

## Đo thời gian từng giai đoạn (profiling)

Sau mỗi epoch, chương trình in thêm bảng breakdown để thấy giai đoạn nào chiếm nhiều thời gian:

```text
=== Epoch 1/1 breakdown ===
epoch wall        :     4.0205 s
measured (loop+ev):     4.0205 s  (100.0%)
unaccounted       :     0.0000 s

stage                                                  total(s)   %wall    ms/call      calls
---------------------------------------------------------------------------------------
training loop (samples + data load)                      3.1943    79.5   3194.325          1
  data load (cv::imread)                                   0.0189     0.5      0.094        200
  train step (forward + backward + update)                 3.1753    79.0     15.876        200
    forward                                                  0.4034    10.0      2.017        200
      ...
    backward + update                                        2.7715    68.9     13.858        200
      ...
evaluation (train + test)                                0.8261    20.5    826.141          1
  ...
```

Các cột:

| Cột | Ý nghĩa |
|---|---|
| `total(s)` | tổng thời gian tích lũy của stage trong epoch |
| `%wall` | tỷ lệ so với thời gian epoch |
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

## Luồng huấn luyện

Mỗi sample đi qua toàn bộ pipeline:

```text
image
  -> patch embedding
  -> CLS token + positional embedding
  -> encoder block 1..N
  -> classifier
  -> cross entropy
  -> backward qua classifier, encoder, positional/CLS và patch embedding
  -> cập nhật với batch size = 1
```

Các tham số được cập nhật gồm patch embedding, CLS token, positional embedding, LayerNorm gamma/beta, Q/K/V/output projection, MLP và classification head. CLS token và positional embedding được khởi tạo bằng Xavier thay vì zero cố định. Mỗi encoder block dùng seed riêng.

Do update xảy ra ngay sau từng sample (batch size = 1), vòng train chính hiện tuần tự để bảo đảm thứ tự cập nhật và tránh race condition trên shared parameters. OpenMP được dùng để song song hóa bên trong MLP: các vòng forward (`linear 1`, `GELU`, `linear 2`) và các vòng backward (`recompute`, gradient, cập nhật trọng số) được chia theo `row`/`hidden_column`. Cách này không đổi kết quả toán học vì mỗi thread chỉ ghi vào phần tử riêng, và loss thu được giống hệt khi chạy 1 thread.

Trên CPU 4 core / 8 thread, `OMP_NUM_THREADS=4` cho tốc độ tốt nhất; đặt 8 thường chậm hơn do hyper-threading và tranh chấp cache:

```bash
OMP_NUM_THREADS=4 ./build/train_cifar10 1 200
```

Loss dùng để in sau epoch được tính lại bằng một evaluation pass, nên không bị nhầm với loss trước update của từng sample.

## Cấu hình mô hình

| Thành phần | Giá trị |
|---|---:|
| Ảnh | `32x32x3` |
| Patch | `8x8` |
| Số patch | `16` |
| Embedding dimension | `64` |
| Attention heads | `4` |
| MLP hidden dimension | `256` |
| Encoder blocks | `2` |
| Số class | `10` |
| Learning rate | `0.001` |

Mỗi ảnh tạo `16` patch và `1` CLS token, tổng cộng `17` token.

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
