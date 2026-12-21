#ifndef OPENCL_VIT_H
#define OPENCL_VIT_H

#include <stddef.h>

#include "vision_transformer.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Batched Vision Transformer trainer running on an OpenCL device (Intel
 * iGPU, NVIDIA/AMD GPU, or any other OpenCL-capable device).  The weights are
 * initialized from a CPU VisionTransformer so the two implementations start
 * from the same point; after training the parameters can be copied back for
 * evaluation or checkpointing.
 *
 * Device selection: by default the first GPU device is used.  Set
 * OPENCL_DEVICE_VENDOR (case-insensitive substring of "vendor name", e.g.
 * "intel" or "nvidia") and/or OPENCL_DEVICE_INDEX to pick a specific device.
 *
 * Math notes: float32 GEMM accumulation order may differ from the CPU, so
 * results are close but not bit-identical to the CPU trainer.  This backend
 * uses minibatch SGD (gradients averaged over `batch_size` samples).
 */

typedef struct GpuVit GpuVit;

/* Create a GPU ViT initialized from `source`.  `batch_size` is the max number
 * of samples processed per call (>= 1).  Returns NULL on failure. */
GpuVit *gpu_vit_create(const VisionTransformer *source, size_t batch_size);

/* Set SGD momentum and weight-decay coefficients (0 = plain SGD). */
void gpu_vit_set_optimizer(GpuVit *gpu, float momentum, float weight_decay);

void gpu_vit_free(GpuVit *gpu);

/* Forward-only over `count` images (count <= batch_size).  Writes logits
 * [count, number_of_classes] to `logits_out`.  Returns 0 on success. */
int gpu_vit_forward(
    GpuVit *gpu,
    const float *images,
    size_t count,
    float *logits_out);

/* One minibatch: forward, backward and SGD update with `learning_rate`.
 * Writes the mean cross-entropy loss (over `count` samples) to `loss`. */
int gpu_vit_train_batch(
    GpuVit *gpu,
    const float *images,
    const size_t *labels,
    size_t count,
    float learning_rate,
    float *loss);

/* Copy the GPU parameters back into a CPU model (for evaluation/saving). */
int gpu_vit_sync_to_cpu(GpuVit *gpu, VisionTransformer *model);

/* Total number of scalar parameters (shared by params and gradients). */
size_t gpu_vit_parameter_count(const GpuVit *gpu);

/*
 * Debug / test helpers.  Forward + backward WITHOUT the SGD update, leaving
 * the accumulated gradients readable via gpu_vit_read_grads.
 */
int gpu_vit_compute_grads(
    GpuVit *gpu,
    const float *images,
    const size_t *labels,
    size_t count,
    float *loss);
int gpu_vit_read_params(GpuVit *gpu, float *host_out);
int gpu_vit_write_params(GpuVit *gpu, const float *host_in);
int gpu_vit_read_grads(GpuVit *gpu, float *host_out);

#ifdef __cplusplus
}
#endif

#endif /* OPENCL_VIT_H */
