# Sơ đồ pipeline huấn luyện

Hai sơ đồ dưới đây mô tả pipeline hiện tại của `build/train_cifar10` (batch size = 1, online SGD, lr = 0.001).

## 1. Vòng huấn luyện tổng quát

![Training pipeline](training_pipeline.png)

Luồng chính:

1. `Cifar10Dataset` đọc ảnh PNG 32×32×3 từ `datasets/cifar10/train` và `test`, gán nhãn theo tên thư mục class, chuẩn hóa pixel về `[0, 1]`.
2. Mỗi epoch: shuffle dataset với seed `epoch + 1`.
3. Mỗi sample (batch size = 1):
   - đọc ảnh từ đĩa;
   - forward ViT → logits `[1, 10]`;
   - cross-entropy → loss và `dL/dlogits`;
   - backward + cập nhật toàn bộ tham số ngay (online SGD).
4. Sau mỗi epoch: đánh giá forward-only trên train split và test split, in loss/accuracy/thời gian.
5. Sau epoch cuối: nếu có `weights_path`, lưu checkpoint `.vitw`.

## 2. Một bước forward / backward

![Training step](training_step.png)

- **Xanh (forward):** ảnh → patch embedding → thêm CLS token → positional embedding → các encoder block (pre-norm) → lấy CLS feature → classifier → logits → cross-entropy.
- **Cam (backward + update):** đi ngược từ `dL/dlogits`:
  - cập nhật classifier;
  - tính `dL/dCLS` bằng classifier weight **cũ**;
  - backward từng encoder block theo thứ tự ngược, cập nhật MLP, LayerNorm, MHA, LN1;
  - cập nhật positional embedding, CLS token, patch embedding.

Trong block, gradient của residual được tính đầy đủ:

```text
dL/dh = g + dL/dh(nhánh MLP)
```

với `g = dL/d(output của block)`.

## 3. Liên hệ với code

| Bước trong sơ đồ | Hàm / file |
|---|---|
| Đọc dữ liệu | `Cifar10Dataset::get()`, `shuffle()` — `src/cifar10_dataset.cpp` |
| Forward toàn model | `vision_transformer_forward()` — `src/vision_transformer.c` |
| Loss + gradient logits | `cross_entropy_loss()` — `src/cross_entropy.c` |
| Một bước train | `vision_transformer_train_step()` — `src/vision_transformer.c` |
| Backward encoder block | `transformer_encoder_backward()` — `src/transformer_encoder.c` |
| Backward MHA / MLP / LN | `multi_head_attention_backward()`, `mlp_backward()`, `layer_norm_backward()` |
| Evaluation | `evaluate_dataset()` — `train_cifar10.cpp` |
| Lưu checkpoint | `vision_transformer_save_weights()` — `src/vision_transformer.c` |

## 4. File nguồn và cách render lại

| File | Mô tả |
|---|---|
| `training_pipeline.dot` | Nguồn Graphviz sơ đồ vòng huấn luyện |
| `training_step.dot` | Nguồn Graphviz sơ đồ forward/backward |
| `training_pipeline.svg`, `training_step.svg` | Bản vector cho báo cáo |
| `training_pipeline.png`, `training_step.png` | Bản ảnh |

Render lại:

```bash
cd docs

dot -Tpng -Gdpi=180 training_pipeline.dot -o training_pipeline.png
dot -Tsvg training_pipeline.dot -o training_pipeline.svg

dot -Tpng -Gdpi=180 training_step.dot -o training_step.png
dot -Tsvg training_step.dot -o training_step.svg
```
