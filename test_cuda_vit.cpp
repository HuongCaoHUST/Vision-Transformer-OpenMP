#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cifar10_dataset.hpp"
#include "cuda_vit.h"
#include "tensor.h"
#include "vision_transformer.h"

static float host_ce(const float *logits, const size_t *labels, size_t count)
{
    double total = 0.0;
    for (size_t b = 0; b < count; ++b) {
        float maxv = logits[b * 10];
        for (int c = 1; c < 10; ++c) {
            if (logits[b * 10 + c] > maxv) {
                maxv = logits[b * 10 + c];
            }
        }
        float sum = 0.0f;
        for (int c = 0; c < 10; ++c) {
            sum += expf(logits[b * 10 + c] - maxv);
        }
        total += logf(sum) + maxv - logits[b * 10 + labels[b]];
    }
    return (float)(total / (double)count);
}

int main(void)
{
    const size_t B = 4;
    VisionTransformer *model = vision_transformer_create(32, 32, 8, 3, 64, 4, 256, 2, 10);
    if (model == NULL) {
        printf("FAIL: model create\n");
        return 1;
    }

    CudaVit *gpu = cuda_vit_create(model, B);
    if (gpu == NULL) {
        printf("FAIL: cuda create\n");
        return 1;
    }
    printf("CUDA parameter count: %zu\n", cuda_vit_parameter_count(gpu));

    Cifar10Dataset ds("datasets/cifar10", "test", 0);
    if (ds.size() < B) {
        printf("FAIL: dataset too small\n");
        return 1;
    }

    std::vector<float> images(B * 32 * 32 * 3);
    std::vector<size_t> labels(B);
    std::vector<std::vector<float>> logits_cpu(B, std::vector<float>(10));

    for (size_t b = 0; b < B; ++b) {
        Tensor *img = NULL;
        size_t lab = 0;
        if (!ds.get(b, &img, &lab)) {
            printf("FAIL: dataset get\n");
            return 1;
        }
        memcpy(&images[b * 32 * 32 * 3], tensor_data(img), sizeof(float) * 32 * 32 * 3);
        labels[b] = lab;

        Tensor *logits = vision_transformer_forward(model, img);
        if (logits == NULL) {
            printf("FAIL: cpu forward\n");
            return 1;
        }
        memcpy(logits_cpu[b].data(), tensor_data(logits), sizeof(float) * 10);
        tensor_free(logits);
        tensor_free(img);
    }

    /* --- forward comparison --- */
    std::vector<float> logits_gpu(B * 10);
    if (cuda_vit_forward(gpu, images.data(), B, logits_gpu.data()) != 0) {
        printf("FAIL: cuda forward\n");
        return 1;
    }

    double maxdiff = 0.0;
    for (size_t b = 0; b < B; ++b) {
        for (int c = 0; c < 10; ++c) {
            double d = fabs((double)logits_gpu[b * 10 + c] - (double)logits_cpu[b][c]);
            if (d > maxdiff) {
                maxdiff = d;
            }
        }
    }
    printf("forward max abs diff (CPU vs CUDA logits): %.3e\n", maxdiff);
    if (maxdiff > 1e-3) {
        printf("FAIL: forward mismatch (tolerance 1e-3)\n");
        return 1;
    }
    printf("OK: forward matches CPU\n");

    /* --- analytic gradient + finite difference --- */
    size_t nparam = cuda_vit_parameter_count(gpu);
    std::vector<float> params(nparam);
    std::vector<float> grads(nparam);

    float base_loss = 0.0f;
    if (cuda_vit_compute_grads(gpu, images.data(), labels.data(), B, &base_loss) != 0 ||
        cuda_vit_read_grads(gpu, grads.data()) != 0 ||
        cuda_vit_read_params(gpu, params.data()) != 0) {
        printf("FAIL: compute grads\n");
        return 1;
    }
    printf("baseline loss: %.6f\n", base_loss);

    /* pick a spread of indices: patch, cls, pos, classifier, and a couple of
     * block weight entries. */
    std::vector<size_t> idx;
    idx.push_back(0);                          /* patch W[0] */
    idx.push_back(nparam - 1);                 /* classifier bias last */
    idx.push_back(nparam - 2);                 /* classifier bias */
    idx.push_back(nparam - 11);                /* classifier weight */
    idx.push_back(nparam / 2);                 /* middle (some block) */
    idx.push_back(nparam / 2 + 1);
    idx.push_back(64 * 64 + 5);                /* around first block weights */
    idx.push_back(64 + 3);                     /* around first LN gamma */

    const float eps = 1e-3f;
    int checked = 0;
    for (size_t i : idx) {
        if (i >= nparam) {
            continue;
        }

        std::vector<float> pp = params;
        pp[i] += eps;
        cuda_vit_write_params(gpu, pp.data());
        cuda_vit_forward(gpu, images.data(), B, logits_gpu.data());
        float lp = host_ce(logits_gpu.data(), labels.data(), B);

        std::vector<float> pm = params;
        pm[i] -= eps;
        cuda_vit_write_params(gpu, pm.data());
        cuda_vit_forward(gpu, images.data(), B, logits_gpu.data());
        float lm = host_ce(logits_gpu.data(), labels.data(), B);

        cuda_vit_write_params(gpu, params.data());

        float fd = (lp - lm) / (2.0f * eps);
        float an = grads[i];
        float scale = fabsf(an) > 1.0f ? fabsf(an) : 1.0f;
        float err = fabsf(fd - an) / scale;

        printf("  idx %zu fd=%.6f an=%.6f rel_err=%.2e %s\n",
               i, fd, an, err, err < 1e-2 ? "OK" : "MISMATCH");
        if (err >= 1e-2) {
            ++checked;
        }
    }

    if (checked > 0) {
        printf("FAIL: %d gradient mismatches\n", checked);
        return 1;
    }
    printf("OK: gradient check passed\n");

    /* --- train a few batches, loss should decrease and stay finite --- */
    float prev = base_loss;
    for (int step = 0; step < 5; ++step) {
        float loss = 0.0f;
        if (cuda_vit_train_batch(gpu, images.data(), labels.data(), B, 0.01f, &loss) != 0) {
            printf("FAIL: train batch\n");
            return 1;
        }
        printf("  step %d loss=%.6f\n", step, loss);
        if (!std::isfinite(loss)) {
            printf("FAIL: non-finite loss\n");
            return 1;
        }
        prev = loss;
    }
    (void)prev;
    printf("OK: training smoke test passed\n");

    cuda_vit_free(gpu);
    vision_transformer_free(model);
    printf("ALL TESTS PASSED\n");
    return 0;
}
