#include "patch_embedding.h"

#include <stdlib.h>

#include "initializer.h"

struct PatchEmbedding {
    size_t image_height;
    size_t image_width;
    size_t patch_size;
    size_t channels;
    size_t patch_dimension;
    size_t embedding_dimension;
    size_t patches_per_row;
    size_t patches_per_column;
    size_t number_of_patches;
    Tensor *weights;
    Tensor *bias;
    float *weights_velocity;
    float *bias_velocity;
};

static int multiplication_overflows(size_t left, size_t right)
{
    return right != 0 && left > (size_t)-1 / right;
}

PatchEmbedding *patch_embedding_create(
    size_t image_height,
    size_t image_width,
    size_t patch_size,
    size_t channels,
    size_t embedding_dim)
{
    PatchEmbedding *layer;
    size_t weights_shape[2];
    size_t bias_shape[1];

    if (image_height == 0 || image_width == 0 || patch_size == 0 || channels == 0
        || embedding_dim == 0 || image_height % patch_size != 0
        || image_width % patch_size != 0) {
        return NULL;
    }

    layer = (PatchEmbedding *)calloc(1, sizeof(*layer));
    if (layer == NULL) {
        return NULL;
    }

    layer->image_height = image_height;
    layer->image_width = image_width;
    layer->patch_size = patch_size;
    layer->channels = channels;
    layer->embedding_dimension = embedding_dim;
    layer->patches_per_row = image_width / patch_size;
    layer->patches_per_column = image_height / patch_size;

    if (multiplication_overflows(layer->patches_per_row, layer->patches_per_column)
        || multiplication_overflows(patch_size, patch_size)
        || multiplication_overflows(patch_size * patch_size, channels)) {
        free(layer);
        return NULL;
    }

    layer->number_of_patches = layer->patches_per_row * layer->patches_per_column;
    layer->patch_dimension = patch_size * patch_size * channels;

    weights_shape[0] = layer->patch_dimension;
    weights_shape[1] = embedding_dim;
    bias_shape[0] = embedding_dim;

    layer->weights = tensor_zeros(weights_shape, 2);
    layer->bias = tensor_zeros(bias_shape, 1);
    layer->weights_velocity = (float *)calloc(
        layer->patch_dimension * embedding_dim, sizeof(float));
    layer->bias_velocity = (float *)calloc(embedding_dim, sizeof(float));
    if (layer->weights == NULL || layer->bias == NULL
        || layer->weights_velocity == NULL || layer->bias_velocity == NULL) {
        patch_embedding_free(layer);
        return NULL;
    }

    (void)tensor_fill_xavier(
        layer->weights, layer->patch_dimension, embedding_dim, 0x1001u);

    return layer;
}

void patch_embedding_free(PatchEmbedding *layer)
{
    if (layer != NULL) {
        tensor_free(layer->weights);
        tensor_free(layer->bias);
        free(layer->weights_velocity);
        free(layer->bias_velocity);
        free(layer);
    }
}

Tensor *patch_embedding_forward(const PatchEmbedding *layer, const Tensor *image)
{
    size_t image_shape[3];
    size_t output_shape[2];
    const float *input_data;
    const float *weights;
    const float *bias;
    Tensor *output;
    float *output_data;
    size_t patch_row;
    size_t patch_column;
    size_t row;
    size_t column;
    size_t channel;
    size_t patch_index;
    size_t patch_offset;
    size_t embedding_index;

    if (layer == NULL || image == NULL || tensor_ndim(image) != 3) {
        return NULL;
    }

    image_shape[0] = layer->image_height;
    image_shape[1] = layer->image_width;
    image_shape[2] = layer->channels;

    if (tensor_shape(image)[0] != image_shape[0]
        || tensor_shape(image)[1] != image_shape[1]
        || tensor_shape(image)[2] != image_shape[2]) {
        return NULL;
    }

    output_shape[0] = layer->number_of_patches;
    output_shape[1] = layer->embedding_dimension;
    output = tensor_zeros(output_shape, 2);
    if (output == NULL) {
        return NULL;
    }

    input_data = tensor_data(image);
    weights = tensor_data(layer->weights);
    bias = tensor_data(layer->bias);
    output_data = tensor_data_mut(output);

    for (patch_row = 0; patch_row < layer->patches_per_column; ++patch_row) {
        for (patch_column = 0; patch_column < layer->patches_per_row; ++patch_column) {
            patch_index = patch_row * layer->patches_per_row + patch_column;

            for (embedding_index = 0;
                 embedding_index < layer->embedding_dimension;
                 ++embedding_index) {
                float value = bias[embedding_index];

                patch_offset = 0;
                for (row = 0; row < layer->patch_size; ++row) {
                    for (column = 0; column < layer->patch_size; ++column) {
                        size_t image_row = patch_row * layer->patch_size + row;
                        size_t image_column = patch_column * layer->patch_size + column;
                        size_t pixel_offset =
                            (image_row * layer->image_width + image_column) * layer->channels;

                        for (channel = 0; channel < layer->channels; ++channel) {
                            value += input_data[pixel_offset + channel]
                                * weights[patch_offset * layer->embedding_dimension
                                          + embedding_index];
                            ++patch_offset;
                        }
                    }
                }

                output_data[patch_index * layer->embedding_dimension + embedding_index] = value;
            }
        }
    }

    return output;
}

size_t patch_embedding_num_patches(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->number_of_patches;
}

size_t patch_embedding_patch_dimension(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->patch_dimension;
}

size_t patch_embedding_embedding_dimension(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->embedding_dimension;
}

size_t patch_embedding_image_height(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->image_height;
}

size_t patch_embedding_image_width(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->image_width;
}

size_t patch_embedding_patch_size(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->patch_size;
}

size_t patch_embedding_channels(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->channels;
}

size_t patch_embedding_patches_per_row(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->patches_per_row;
}

size_t patch_embedding_patches_per_column(const PatchEmbedding *layer)
{
    return layer == NULL ? 0 : layer->patches_per_column;
}

float *patch_embedding_weights_mut(PatchEmbedding *layer)
{
    return layer == NULL ? NULL : tensor_data_mut(layer->weights);
}

float *patch_embedding_bias_mut(PatchEmbedding *layer)
{
    return layer == NULL ? NULL : tensor_data_mut(layer->bias);
}

TensorStatus patch_embedding_backward(
    PatchEmbedding *layer,
    const Tensor *image,
    const Tensor *output_gradient,
    float learning_rate,
    float momentum,
    float weight_decay)
{
    const size_t *gradient_shape;
    const float *image_data;
    const float *gradient_data;
    float *weight_data;
    float *bias_data;
    float *weight_gradient;
    float *bias_gradient;
    size_t weight_index;
    size_t patch_row;
    size_t patch_column;
    size_t row;
    size_t column;
    size_t channel;
    size_t patch_index;
    size_t patch_offset;
    size_t embedding_index;

    if (layer == NULL || image == NULL || output_gradient == NULL
        || learning_rate <= 0.0f || tensor_ndim(image) != 3
        || tensor_ndim(output_gradient) != 2) {
        return TENSOR_ERROR_INVALID_ARGUMENT;
    }

    if (tensor_shape(image)[0] != layer->image_height
        || tensor_shape(image)[1] != layer->image_width
        || tensor_shape(image)[2] != layer->channels) {
        return TENSOR_ERROR_SHAPE_MISMATCH;
    }

    gradient_shape = tensor_shape(output_gradient);
    if (gradient_shape[0] != layer->number_of_patches
        || gradient_shape[1] != layer->embedding_dimension) {
        return TENSOR_ERROR_SHAPE_MISMATCH;
    }

    image_data = tensor_data(image);
    gradient_data = tensor_data(output_gradient);
    weight_data = tensor_data_mut(layer->weights);
    bias_data = tensor_data_mut(layer->bias);

    weight_gradient = (float *)calloc(
        layer->patch_dimension * layer->embedding_dimension, sizeof(float));
    bias_gradient = (float *)calloc(layer->embedding_dimension, sizeof(float));
    if (weight_gradient == NULL || bias_gradient == NULL) {
        free(weight_gradient);
        free(bias_gradient);
        return TENSOR_ERROR_ALLOCATION;
    }

    for (patch_row = 0; patch_row < layer->patches_per_column; ++patch_row) {
        for (patch_column = 0; patch_column < layer->patches_per_row; ++patch_column) {
            patch_index = patch_row * layer->patches_per_row + patch_column;
            for (embedding_index = 0;
                 embedding_index < layer->embedding_dimension;
                 ++embedding_index) {
                const float output_gradient_value =
                    gradient_data[patch_index * layer->embedding_dimension + embedding_index];
                patch_offset = 0;

                bias_gradient[embedding_index] += output_gradient_value;
                for (row = 0; row < layer->patch_size; ++row) {
                    for (column = 0; column < layer->patch_size; ++column) {
                        const size_t image_row = patch_row * layer->patch_size + row;
                        const size_t image_column = patch_column * layer->patch_size + column;
                        const size_t pixel_offset =
                            (image_row * layer->image_width + image_column) * layer->channels;

                        for (channel = 0; channel < layer->channels; ++channel) {
                            weight_gradient[patch_offset * layer->embedding_dimension
                                            + embedding_index] +=
                                image_data[pixel_offset + channel]
                                * output_gradient_value;
                            ++patch_offset;
                        }
                    }
                }
            }
        }
    }

    for (embedding_index = 0;
         embedding_index < layer->embedding_dimension;
         ++embedding_index) {
        for (weight_index = 0;
             weight_index < layer->patch_dimension;
             ++weight_index) {
            const size_t offset =
                weight_index * layer->embedding_dimension + embedding_index;
            layer->weights_velocity[offset] =
                momentum * layer->weights_velocity[offset]
                + weight_gradient[offset] + weight_decay * weight_data[offset];
            weight_data[offset] -= learning_rate * layer->weights_velocity[offset];
        }
        layer->bias_velocity[embedding_index] =
            momentum * layer->bias_velocity[embedding_index]
            + bias_gradient[embedding_index] + weight_decay * bias_data[embedding_index];
        bias_data[embedding_index] -= learning_rate * layer->bias_velocity[embedding_index];
    }

    free(weight_gradient);
    free(bias_gradient);

    return TENSOR_OK;
}
