#ifndef CUDA_VIT_H
#define CUDA_VIT_H

#include <stddef.h>

#include "vision_transformer.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Batched Vision Transformer trainer running on an NVIDIA CUDA device.
 * This mirrors the OpenCL backend API: weights are initialized from a CPU
 * VisionTransformer, gradients are averaged over `batch_size` samples and
 * parameters are updated with minibatch SGD.
 *
 * Build only when the CUDA toolkit (nvcc) is available on the machine.
 */

typedef struct CudaVit CudaVit;

/* Create a CUDA ViT initialized from `source`.  `batch_size` is the max number
 * of samples processed per call (>= 1).  Returns NULL on failure. */
CudaVit *cuda_vit_create(const VisionTransformer *source, size_t batch_size);

/* Set SGD momentum and weight-decay coefficients (0 = plain SGD). */
void cuda_vit_set_optimizer(CudaVit *cuda, float momentum, float weight_decay);

void cuda_vit_free(CudaVit *cuda);

/* Forward-only over `count` images (count <= batch_size).  Writes logits
 * [count, number_of_classes] to `logits_out`.  Returns 0 on success. */
int cuda_vit_forward(
    CudaVit *cuda,
    const float *images,
    size_t count,
    float *logits_out);

/* One minibatch: forward, backward and SGD update with `learning_rate`.
 * Writes the mean cross-entropy loss (over `count` samples) to `loss`. */
int cuda_vit_train_batch(
    CudaVit *cuda,
    const float *images,
    const size_t *labels,
    size_t count,
    float learning_rate,
    float *loss);

/* Copy the GPU parameters back into a CPU model (for evaluation/saving). */
int cuda_vit_sync_to_cpu(CudaVit *cuda, VisionTransformer *model);

/* Total number of scalar parameters (shared by params and gradients). */
size_t cuda_vit_parameter_count(const CudaVit *cuda);

/*
 * Debug / test helpers.  Forward + backward WITHOUT the SGD update, leaving
 * the accumulated gradients readable via cuda_vit_read_grads.
 */
int cuda_vit_compute_grads(
    CudaVit *cuda,
    const float *images,
    const size_t *labels,
    size_t count,
    float *loss);
int cuda_vit_read_params(CudaVit *cuda, float *host_out);
int cuda_vit_write_params(CudaVit *cuda, const float *host_in);
int cuda_vit_read_grads(CudaVit *cuda, float *host_out);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_VIT_H */
