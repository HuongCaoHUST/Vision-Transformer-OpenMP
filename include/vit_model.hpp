#ifndef VIT_MODEL_HPP
#define VIT_MODEL_HPP

#include <cstddef>
#include <cstdlib>
#include <cstring>

/*
 * Selectable ViT architectures for CIFAR-10 (image 32x32, patch 8, 3 channels,
 * 10 classes).  The "MODEL" environment variable picks one:
 *
 *   "small" -> embed 128, 8 heads, MLP 512, 4 blocks   (~0.8M params)
 *   "base"  -> embed 192, 8 heads, MLP 768, 6 blocks   (~3M params)
 *   anything else (unset / "tiny") -> embed 64, 4 heads, MLP 256, 2 blocks
 */
struct VitModelConfig {
    std::size_t embed_dim;
    std::size_t heads;
    std::size_t mlp_hidden;
    std::size_t blocks;
};

inline VitModelConfig vit_model_config(void)
{
    const char *model = std::getenv("MODEL");
    if (model != nullptr && std::strcmp(model, "small") == 0) {
        return {128, 8, 512, 4};
    }
    if (model != nullptr && std::strcmp(model, "base") == 0) {
        return {192, 8, 768, 6};
    }
    return {64, 4, 256, 2};
}

#endif /* VIT_MODEL_HPP */
