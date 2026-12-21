#ifndef VISION_TRANSFORMER_H
#define VISION_TRANSFORMER_H

#include <stddef.h>

#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VisionTransformer VisionTransformer;
typedef struct PatchEmbedding PatchEmbedding;
typedef struct TransformerEncoder TransformerEncoder;

VisionTransformer *vision_transformer_create(
    size_t image_height,
    size_t image_width,
    size_t patch_size,
    size_t channels,
    size_t embedding_dimension,
    size_t number_of_heads,
    size_t mlp_hidden_dimension,
    size_t number_of_encoder_blocks,
    size_t number_of_classes);

void vision_transformer_free(VisionTransformer *model);

/* Save/load a checkpoint produced by this implementation. */
TensorStatus vision_transformer_save_weights(
    const VisionTransformer *model,
    const char *path);
VisionTransformer *vision_transformer_load_weights(const char *path);

/* Return logits with shape [1, number_of_classes]. */
Tensor *vision_transformer_forward(
    const VisionTransformer *model,
    const Tensor *image);

/* Return the encoded CLS feature with shape [1, embedding_dimension]. */
Tensor *vision_transformer_forward_features(
    const VisionTransformer *model,
    const Tensor *image);

/* Legacy linear-probe step: update only the classification head. */
TensorStatus vision_transformer_train_classifier_step(
    VisionTransformer *model,
    const Tensor *features,
    size_t target_class,
    float learning_rate,
    float *loss);

/* Train the complete ViT on one labeled image with batch size = 1. */
TensorStatus vision_transformer_train_step(
    VisionTransformer *model,
    const Tensor *image,
    size_t target_class,
    float learning_rate,
    float momentum,
    float weight_decay,
    float *loss);

size_t vision_transformer_number_of_classes(const VisionTransformer *model);
size_t vision_transformer_number_of_blocks(const VisionTransformer *model);

/*
 * Parameter accessors used by the OpenCL backend to pack/unpack the raw float
 * arrays.  The layout matches vision_transformer_save_weights exactly.
 */
PatchEmbedding *vision_transformer_patch_embedding_mut(VisionTransformer *model);
TransformerEncoder *vision_transformer_encoder_block_mut(
    VisionTransformer *model,
    size_t index);
float *vision_transformer_classifier_weight_mut(VisionTransformer *model);
float *vision_transformer_classifier_bias_mut(VisionTransformer *model);
float *vision_transformer_cls_token_data_mut(VisionTransformer *model);
float *vision_transformer_position_embedding_data_mut(VisionTransformer *model);

#ifdef __cplusplus
}
#endif

#endif /* VISION_TRANSFORMER_H */
