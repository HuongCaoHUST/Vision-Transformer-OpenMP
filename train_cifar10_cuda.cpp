#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <omp.h>

#include "cifar10_dataset.hpp"
#include "cuda_vit.h"
#include "optimizer.hpp"
#include "tensor.h"
#include "training_progress.hpp"
#include "vision_transformer.h"
#include "vit_model.hpp"

using namespace std;

static constexpr size_t kMaxClasses = 64;

enum class LrDecay { None, Linear, Cosine };

/* Learning-rate schedule: linear or cosine decay from `base` (epoch 0) to
 * `min_lr` (last epoch). */
static float schedule_lr(float base, float min_lr, size_t epoch, size_t epochs,
                         LrDecay decay, size_t warmup)
{
    if (epochs <= 1) {
        return base;
    }
    if (warmup > 0 && epoch < warmup) {
        /* Linear warmup from ~0 up to `base`. */
        return base * (float)(epoch + 1) / (float)warmup;
    }
    if (epochs <= warmup + 1) {
        return base;
    }
    const double pi = 3.14159265358979323846;
    const double t = (double)(epoch - warmup) / (double)(epochs - warmup - 1);
    switch (decay) {
        case LrDecay::Linear:
            return base + (min_lr - base) * (float)t;
        case LrDecay::Cosine:
            return (float)(min_lr + 0.5 * (base - min_lr) * (1.0 + cos(pi * t)));
        case LrDecay::None:
        default:
            return base;
    }
}

struct EvalResult {
    float total_loss = 0.0f;
    size_t successful = 0;
    size_t failed = 0;
    size_t correct = 0;
    size_t num_classes = 0;
    size_t true_count[kMaxClasses] = {};
    size_t pred_count[kMaxClasses] = {};
    size_t correct_count[kMaxClasses] = {};
};

struct Metrics {
    double accuracy = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double f1 = 0.0;
};

static float average_loss(const EvalResult &r)
{
    return r.successful == 0 ? 0.0f : r.total_loss / (float)r.successful;
}

static Metrics metrics(const EvalResult &r)
{
    Metrics m;
    if (r.successful > 0) {
        m.accuracy = 100.0 * (double)r.correct / (double)r.successful;
    }
    double ps = 0.0, rs = 0.0;
    size_t used = 0;
    for (size_t c = 0; c < r.num_classes; ++c) {
        if (r.true_count[c] + r.pred_count[c] == 0) {
            continue;
        }
        if (r.pred_count[c] > 0) {
            ps += (double)r.correct_count[c] / (double)r.pred_count[c];
        }
        if (r.true_count[c] > 0) {
            rs += (double)r.correct_count[c] / (double)r.true_count[c];
        }
        ++used;
    }
    if (used > 0) {
        m.precision = 100.0 * ps / (double)used;
        m.recall = 100.0 * rs / (double)used;
    }
    if (m.precision + m.recall > 0.0) {
        m.f1 = 2.0 * m.precision * m.recall / (m.precision + m.recall);
    }
    return m;
}

static string eval_postfix(const EvalResult &r)
{
    char buffer[96];
    const float loss = r.successful == 0 ? 0.0f : r.total_loss / (float)r.successful;
    const double accuracy =
        r.successful == 0 ? 0.0 : 100.0 * (double)r.correct / (double)r.successful;

    snprintf(buffer, sizeof(buffer), "loss %8.4f | acc %5.1f%%", loss, accuracy);
    return string(buffer);
}

/* Batch evaluation on the GPU (forward-only), metrics computed on the host. */
static void evaluate_cuda(CudaVit *gpu, const Cifar10Dataset &ds, size_t batch_size,
                         vector<float> &images, vector<size_t> &labels,
                         vector<float> &logits, EvalResult *r,
                         TrainingProgressBar *progress = nullptr)
{
    *r = EvalResult{};
    size_t i = 0;
    while (i < ds.size()) {
        size_t n = min(batch_size, ds.size() - i);
        if (progress != nullptr) {
            progress->update(i, eval_postfix(*r));
        }
        for (size_t b = 0; b < n; ++b) {
            Tensor *img = nullptr;
            size_t lab = 0;
            if (!ds.get(i + b, &img, &lab)) {
                continue;
            }
            memcpy(&images[b * 32 * 32 * 3], tensor_data(img), sizeof(float) * 32 * 32 * 3);
            labels[b] = lab;
            tensor_free(img);
        }
        if (cuda_vit_forward(gpu, images.data(), n, logits.data()) != 0) {
            ++r->failed;
            i += n;
            if (progress != nullptr) {
                progress->update(i, eval_postfix(*r));
            }
            continue;
        }
        for (size_t b = 0; b < n; ++b) {
            const float *ld = &logits[b * 10];
            size_t pred = 0;
            float maxv = ld[0];
            for (size_t c = 1; c < 10; ++c) {
                if (ld[c] > ld[pred]) {
                    pred = c;
                }
                if (ld[c] > maxv) {
                    maxv = ld[c];
                }
            }
            size_t label = labels[b];
            float sum = 0.0f;
            for (size_t c = 0; c < 10; ++c) {
                sum += expf(ld[c] - maxv);
            }
            r->total_loss += logf(sum) + maxv - ld[label];
            ++r->successful;
            if (pred == label) {
                ++r->correct;
                ++r->correct_count[label];
            }
            if (label < kMaxClasses && pred < kMaxClasses) {
                r->num_classes = 10;
                ++r->true_count[label];
                ++r->pred_count[pred];
            }
        }
        i += n;
        if (progress != nullptr) {
            progress->update(i, eval_postfix(*r));
        }
    }
}

int main(int argc, char **argv)
{
    const size_t epochs = argc > 1 ? strtoul(argv[1], nullptr, 10) : 1;
    const size_t max_samples = argc > 2 ? strtoul(argv[2], nullptr, 10) : 100;
    const size_t batch_size = argc > 3 ? strtoul(argv[3], nullptr, 10) : 32;
    const char *weights_path = argc > 4 ? argv[4] : nullptr;
    float lr = 0.001f;
    float lr_min = 0.0f;
    LrDecay lr_decay = LrDecay::None;
    {
        const char *lr_env = getenv("CUDA_LR");
        if (lr_env == nullptr || lr_env[0] == '\0') {
            lr_env = getenv("GPU_LR");
        }
        if (lr_env != nullptr && lr_env[0] != '\0') {
            lr = strtof(lr_env, nullptr);
        }
        const char *decay_env = getenv("CUDA_LR_DECAY");
        if (decay_env == nullptr || decay_env[0] == '\0') {
            decay_env = getenv("GPU_LR_DECAY");
        }
        if (decay_env != nullptr) {
            if (strcmp(decay_env, "linear") == 0) {
                lr_decay = LrDecay::Linear;
            } else if (strcmp(decay_env, "cosine") == 0) {
                lr_decay = LrDecay::Cosine;
            }
        }
        const char *min_env = getenv("CUDA_LR_MIN");
        if (min_env == nullptr || min_env[0] == '\0') {
            min_env = getenv("GPU_LR_MIN");
        }
        if (min_env != nullptr && min_env[0] != '\0') {
            lr_min = strtof(min_env, nullptr);
        }
    }

    const char *augment_env = getenv("DATA_AUGMENT");
    const bool data_augment = augment_env != nullptr
        && (strcmp(augment_env, "1") == 0 || strcmp(augment_env, "on") == 0
            || strcmp(augment_env, "true") == 0);

    const OptimizerConfig opt_cfg = optimizer_config_from_env();

    if (epochs == 0 || batch_size == 0) {
        fprintf(stderr, "epochs and batch_size must be > 0\n");
        return EXIT_FAILURE;
    }

    Cifar10Dataset train_ds("datasets/cifar10", "train", max_samples);
    Cifar10Dataset test_ds("datasets/cifar10", "test", max_samples);
    if (train_ds.size() == 0) {
        fprintf(stderr, "The CIFAR-10 training dataset is empty\n");
        return EXIT_FAILURE;
    }

    const VitModelConfig model_cfg = vit_model_config();
    VisionTransformer *model = vision_transformer_create(
        32, 32, 8, 3, model_cfg.embed_dim, model_cfg.heads,
        model_cfg.mlp_hidden, model_cfg.blocks, 10);
    if (model == nullptr) {
        fprintf(stderr, "Unable to create ViT\n");
        return EXIT_FAILURE;
    }
    printf("Model: embed %zu, heads %zu, MLP %zu, blocks %zu\n",
           model_cfg.embed_dim, model_cfg.heads,
           model_cfg.mlp_hidden, model_cfg.blocks);

    CudaVit *gpu = cuda_vit_create(model, batch_size);
    if (gpu == nullptr) {
        fprintf(stderr, "Unable to create CUDA ViT backend (is an NVIDIA GPU + CUDA driver available?)\n");
        return EXIT_FAILURE;
    }
    cuda_vit_set_optimizer(gpu, opt_cfg.momentum, opt_cfg.weight_decay);

    printf("Training samples: %zu\n", train_ds.size());
    printf("Evaluation samples: %zu\n", test_ds.size());
    printf("Epochs: %zu\n", epochs);
    printf("Batch size: %zu\n", batch_size);
    printf("Learning rate: %.4f", lr);
    if (lr_decay == LrDecay::Linear) {
        printf(" (linear decay to %.4f)", lr_min);
    } else if (lr_decay == LrDecay::Cosine) {
        printf(" (cosine decay to %.4f)", lr_min);
    }
    printf("\n");
    printf("Parameters: %zu\n", cuda_vit_parameter_count(gpu));
    printf("Optimizer: momentum %.2f, weight decay %.4f, warmup %d epochs\n",
           opt_cfg.momentum, opt_cfg.weight_decay, opt_cfg.warmup_epochs);

    const bool progress_enabled = TrainingProgressBar::enabled_from_env();
    if (progress_enabled) {
        printf("Progress bar: enabled on stderr (PROGRESS_BAR=0 to disable)\n");
    }
    fflush(stdout);

    vector<float> images(batch_size * 32 * 32 * 3);
    vector<size_t> labels(batch_size);
    vector<float> logits(batch_size * 10);

    for (size_t epoch = 0; epoch < epochs; ++epoch) {
        const double t0 = omp_get_wtime();
        const float epoch_lr = schedule_lr(lr, lr_min, epoch, epochs, lr_decay,
                                           (size_t)opt_cfg.warmup_epochs);
        train_ds.shuffle((uint32_t)(epoch + 1));

        double loss_sum = 0.0;
        size_t updates = 0;
        size_t i = 0;
        const double train_t0 = omp_get_wtime();
        TrainingProgressBar train_progress(
            progress_enabled,
            "Epoch " + to_string(epoch + 1) + "/" + to_string(epochs) + " ",
            train_ds.size());
        while (i < train_ds.size()) {
            size_t n = min(batch_size, train_ds.size() - i);
            for (size_t b = 0; b < n; ++b) {
                Tensor *img = nullptr;
                size_t lab = 0;
                if (!train_ds.get(i + b, &img, &lab, data_augment)) {
                    continue;
                }
                memcpy(&images[b * 32 * 32 * 3], tensor_data(img), sizeof(float) * 32 * 32 * 3);
                labels[b] = lab;
                tensor_free(img);
            }
            float loss = 0.0f;
            if (cuda_vit_train_batch(gpu, images.data(), labels.data(), n, epoch_lr, &loss) != 0) {
                fprintf(stderr, "CUDA training failed at epoch %zu\n", epoch + 1);
                return EXIT_FAILURE;
            }
            loss_sum += (double)loss * (double)n;
            updates += n;
            i += n;
            if (train_progress.active()) {
                const double elapsed = omp_get_wtime() - train_t0;
                char postfix[160];

                snprintf(postfix, sizeof(postfix),
                         "loss %8.4f | lr %8.4f | %8.1f samples/s",
                         updates == 0 ? 0.0f
                                      : (float)(loss_sum / (double)updates),
                         epoch_lr,
                         elapsed > 0.0 ? (double)updates / elapsed : 0.0);
                train_progress.update(i, postfix);
            }
        }
        const double train_seconds = omp_get_wtime() - train_t0;
        const float avg_step_loss = updates == 0 ? 0.0f : (float)(loss_sum / (double)updates);

        EvalResult tr, te;
        TrainingProgressBar train_eval_progress(
            progress_enabled,
            "Epoch " + to_string(epoch + 1) + "/" + to_string(epochs)
                + " eval train ",
            train_ds.size());
        evaluate_cuda(gpu, train_ds, batch_size, images, labels, logits, &tr,
                     &train_eval_progress);
        TrainingProgressBar test_eval_progress(
            progress_enabled,
            "Epoch " + to_string(epoch + 1) + "/" + to_string(epochs)
                + " eval test ",
            test_ds.size());
        evaluate_cuda(gpu, test_ds, batch_size, images, labels, logits, &te,
                     &test_eval_progress);
        const double epoch_seconds = omp_get_wtime() - t0;
        Metrics mt = metrics(tr);
        Metrics me = metrics(te);

        printf("Epoch %zu/%zu - train loss: %.6f - train accuracy: %.2f%% - "
               "train precision: %.2f%% - train recall: %.2f%% - train f1: %.2f%% - "
               "test loss: %.6f - test accuracy: %.2f%% - test precision: %.2f%% - "
               "test recall: %.2f%% - test f1: %.2f%% - "
               "updates: %zu - lr: %.5f - time: %.3f s - samples/s: %.1f\n",
               epoch + 1, epochs, average_loss(tr), mt.accuracy, mt.precision, mt.recall, mt.f1,
               average_loss(te), me.accuracy, me.precision, me.recall, me.f1,
               updates, epoch_lr, epoch_seconds,
               epoch_seconds > 0.0 ? (double)updates / epoch_seconds : 0.0);
        printf("  avg step loss: %.6f | train loop: %.3f s (%.1f samples/s) | eval: %.3f s\n",
               avg_step_loss, train_seconds,
               train_seconds > 0.0 ? (double)updates / train_seconds : 0.0,
               epoch_seconds - train_seconds);
        fflush(stdout);
    }

    if (weights_path != nullptr) {
        cuda_vit_sync_to_cpu(gpu, model);
        if (vision_transformer_save_weights(model, weights_path) != TENSOR_OK) {
            fprintf(stderr, "Unable to save weights to %s\n", weights_path);
        } else {
            printf("Weights saved to %s\n", weights_path);
        }
    }

    cuda_vit_free(gpu);
    vision_transformer_free(model);
    return EXIT_SUCCESS;
}
