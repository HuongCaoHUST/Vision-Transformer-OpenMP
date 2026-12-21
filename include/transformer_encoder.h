#ifndef TRANSFORMER_ENCODER_H
#define TRANSFORMER_ENCODER_H

#include <stddef.h>
#include <stdint.h>

#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TransformerEncoder TransformerEncoder;
typedef struct LayerNorm LayerNorm;
typedef struct MultiHeadAttention MultiHeadAttention;
typedef struct MlpBlock MlpBlock;

TransformerEncoder *transformer_encoder_create(
    size_t embedding_dimension,
    size_t number_of_heads,
    size_t mlp_hidden_dimension);
TransformerEncoder *transformer_encoder_create_seeded(
    size_t embedding_dimension,
    size_t number_of_heads,
    size_t mlp_hidden_dimension,
    uint32_t seed);
void transformer_encoder_free(TransformerEncoder *block);

/* Apply a pre-normalized Transformer encoder block to [tokens, embedding]. */
Tensor *transformer_encoder_forward(
    const TransformerEncoder *block,
    const Tensor *input);

/* Backpropagate through the complete pre-norm block and update parameters. */
Tensor *transformer_encoder_backward(
    TransformerEncoder *block,
    const Tensor *input,
    const Tensor *output_gradient,
    float learning_rate,
    float momentum,
    float weight_decay);

size_t transformer_encoder_embedding_dimension(const TransformerEncoder *block);

/* Access the sublayers for checkpoint save/load. */
LayerNorm *transformer_encoder_attention_norm_mut(TransformerEncoder *block);
MultiHeadAttention *transformer_encoder_attention_mut(TransformerEncoder *block);
LayerNorm *transformer_encoder_mlp_norm_mut(TransformerEncoder *block);
MlpBlock *transformer_encoder_mlp_mut(TransformerEncoder *block);

#ifdef __cplusplus
}
#endif

#endif /* TRANSFORMER_ENCODER_H */
