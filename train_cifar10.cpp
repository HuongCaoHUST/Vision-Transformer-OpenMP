#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>

#include <omp.h>

#include "cifar10_dataset.hpp"
#include "cross_entropy.h"
#include "profiler.h"
#include "tensor.h"
#include "vision_transformer.h"

using namespace std;

struct EvaluationResult {
    float total_loss = 0.0f;
    size_t successful_samples = 0;
    size_t failed_samples = 0;
    size_t correct_samples = 0;
};

static void evaluate_dataset(
    const Cifar10Dataset &dataset,
    const VisionTransformer *model,
    EvaluationResult *result)
{
    if (result == nullptr) {
        return;
    }

    *result = EvaluationResult{};
    for (size_t index = 0; index < dataset.size(); ++index) {
        Tensor *image = nullptr;
        Tensor *logits = nullptr;
        Tensor *gradient = nullptr;
        size_t label = 0;
        float loss = 0.0f;
        double section_start;

        section_start = profiler_now();
        const bool loaded = dataset.get(index, &image, &label);
        profiler_add(PROF_EVAL_DATA_LOAD, profiler_now() - section_start);

        if (!loaded) {
            ++result->failed_samples;
            continue;
        }

        section_start = profiler_now();
        logits = vision_transformer_forward(model, image);
        profiler_add(PROF_EVAL_FORWARD, profiler_now() - section_start);

        if (logits == nullptr) {
            ++result->failed_samples;
            tensor_free(image);
            continue;
        }

        section_start = profiler_now();
        const TensorStatus loss_status =
            cross_entropy_loss(logits, label, &loss, &gradient);
        profiler_add(PROF_EVAL_LOSS, profiler_now() - section_start);

        if (loss_status != TENSOR_OK) {
            ++result->failed_samples;
            tensor_free(image);
            tensor_free(logits);
            tensor_free(gradient);
            continue;
        }

        size_t predicted_class = 0;
        const float *logit_data = tensor_data(logits);
        for (size_t class_index = 1;
             class_index < tensor_shape(logits)[1];
             ++class_index) {
            if (logit_data[class_index] > logit_data[predicted_class]) {
                predicted_class = class_index;
            }
        }

        result->total_loss += loss;
        ++result->successful_samples;
        if (predicted_class == label) {
            ++result->correct_samples;
        }

        tensor_free(image);
        tensor_free(logits);
        tensor_free(gradient);
    }
}

static float average_loss(const EvaluationResult &result)
{
    return result.successful_samples == 0
        ? 0.0f
        : result.total_loss / static_cast<float>(result.successful_samples);
}

static float accuracy(const EvaluationResult &result)
{
    return result.successful_samples == 0
        ? 0.0f
        : 100.0f * static_cast<float>(result.correct_samples)
            / static_cast<float>(result.successful_samples);
}

int main(int argc, char **argv)
{
    const size_t epochs = argc > 1 ? strtoul(argv[1], nullptr, 10) : 1;
    const size_t max_samples = argc > 2 ? strtoul(argv[2], nullptr, 10) : 100;
    const char *weights_path = argc > 3 ? argv[3] : nullptr;
    const float learning_rate = 0.001f;
    Cifar10Dataset train_dataset("datasets/cifar10", "train", max_samples);
    Cifar10Dataset test_dataset("datasets/cifar10", "test", max_samples);
    VisionTransformer *model;

    if (epochs == 0) {
        cerr << "The number of epochs must be greater than zero\n";
        return EXIT_FAILURE;
    }

    if (train_dataset.size() == 0) {
        cerr << "The CIFAR-10 training dataset is empty\n";
        return EXIT_FAILURE;
    }

    model = vision_transformer_create(32, 32, 8, 3, 64, 4, 256, 2, 10);
    if (model == nullptr) {
        cerr << "Unable to create Vision Transformer\n";
        return EXIT_FAILURE;
    }

    cout << "Training samples: " << train_dataset.size() << '\n';
    cout << "Evaluation samples: " << test_dataset.size() << '\n';
    cout << "Epochs: " << epochs << '\n';
    cout << "OpenMP max threads: " << omp_get_max_threads() << '\n';
    cout << "Trainable parameters: full ViT (batch size = 1)\n";
    cout << "Learning rate: " << learning_rate << '\n';
    if (weights_path != nullptr) {
        cout << "Weights output: " << weights_path << '\n';
    }

    const double training_start = omp_get_wtime();
    profiler_reset();
    for (size_t epoch = 0; epoch < epochs; ++epoch) {
        const double epoch_start = omp_get_wtime();
        size_t successful_updates = 0;
        size_t failed_updates = 0;

        profiler_scope_set(PROF_SCOPE_TRAIN);
        const double loop_start = profiler_now();
        train_dataset.shuffle(static_cast<uint32_t>(epoch + 1));
        for (size_t index = 0; index < train_dataset.size(); ++index) {
            Tensor *image = nullptr;
            size_t label = 0;
            float loss = 0.0f;

            const double load_start = profiler_now();
            const bool loaded = train_dataset.get(index, &image, &label);
            profiler_add(PROF_DATA_LOAD, profiler_now() - load_start);

            if (!loaded
                || vision_transformer_train_step(
                       model, image, label, learning_rate, &loss) != TENSOR_OK) {
                ++failed_updates;
                tensor_free(image);
                continue;
            }

            ++successful_updates;
            tensor_free(image);
        }
        profiler_add(PROF_TRAIN_LOOP, profiler_now() - loop_start);
        profiler_scope_set(PROF_SCOPE_OFF);
        const double update_seconds = omp_get_wtime() - epoch_start;

        EvaluationResult train_result;
        EvaluationResult test_result;
        const double eval_start = profiler_now();
        evaluate_dataset(train_dataset, model, &train_result);
        const double train_eval_end = profiler_now();
        profiler_add(PROF_EVAL_TRAIN, train_eval_end - eval_start);
        evaluate_dataset(test_dataset, model, &test_result);
        profiler_add(PROF_EVAL_TEST, profiler_now() - train_eval_end);
        profiler_add(PROF_EVAL_TOTAL, profiler_now() - eval_start);

        const double epoch_seconds = omp_get_wtime() - epoch_start;
        cout << "Epoch " << (epoch + 1)
             << "/" << epochs
             << " - train loss: " << fixed << setprecision(6)
             << average_loss(train_result)
             << " - train accuracy: " << setprecision(2)
             << accuracy(train_result) << "%"
             << " - test loss: " << setprecision(6)
             << average_loss(test_result)
             << " - test accuracy: " << setprecision(2)
             << accuracy(test_result) << "%"
             << " - updates: " << successful_updates
             << " - failed: " << failed_updates
             << " - train eval failed: " << train_result.failed_samples
             << " - test eval failed: " << test_result.failed_samples
             << " - time: " << setprecision(6) << epoch_seconds << " s"
             << " - train updates/s: "
             << (update_seconds > 0.0
                     ? static_cast<double>(successful_updates) / update_seconds
                     : 0.0)
             << '\n';

        char report_title[64];
        snprintf(report_title, sizeof(report_title),
                 "Epoch %zu/%zu breakdown", epoch + 1, epochs);
        profiler_report(stdout, report_title, epoch_seconds);
        profiler_reset();
    }

    const double training_seconds = omp_get_wtime() - training_start;
    if (weights_path != nullptr) {
        const double save_start = profiler_now();
        const TensorStatus save_status =
            vision_transformer_save_weights(model, weights_path);
        profiler_add(PROF_SAVE_WEIGHTS, profiler_now() - save_start);
        if (save_status != TENSOR_OK) {
            cerr << "Unable to save weights to " << weights_path << ": "
                 << tensor_status_string(save_status) << '\n';
            vision_transformer_free(model);
            return EXIT_FAILURE;
        }
        cout << "Saved weights: " << weights_path
             << " (save time: " << fixed << setprecision(6)
             << profiler_stage_seconds(PROF_SAVE_WEIGHTS) << " s)\n";
    }

    cout << "Total training time: " << fixed << setprecision(6)
         << training_seconds << " s\n";
    vision_transformer_free(model);
    return EXIT_SUCCESS;
}
