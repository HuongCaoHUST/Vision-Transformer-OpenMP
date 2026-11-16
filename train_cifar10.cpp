#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>

#include <omp.h>

#include "cifar10_dataset.hpp"
#include "cross_entropy.h"
#include "profiler.h"
#include "resource_monitor.h"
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
    const int requested_threads = omp_get_max_threads();
    ResourceSnapshot run_begin;
    FILE *resource_csv = nullptr;
    FILE *resource_samples_csv = nullptr;
    const char *resource_csv_path = getenv("RESOURCE_CSV");
    const char *sample_ms_env = getenv("RESOURCE_SAMPLE_MS");

    if (resource_csv_path != nullptr && resource_csv_path[0] != '\0') {
        resource_csv = fopen(resource_csv_path, "w");
        if (resource_csv == nullptr) {
            cerr << "Unable to open resource CSV: " << resource_csv_path << '\n';
        }
    }

    if (sample_ms_env != nullptr && atof(sample_ms_env) > 0.0) {
        const char *sample_path = getenv("RESOURCE_SAMPLE_CSV");
        const char *print_env = getenv("RESOURCE_SAMPLE_PRINT");
        FILE *sample_log = (print_env != nullptr && strcmp(print_env, "0") == 0)
            ? nullptr
            : stdout;
        const char *default_sample_path = "runs/resource_samples.csv";

        if (sample_path == nullptr || sample_path[0] == '\0') {
            sample_path = default_sample_path;
        }
        resource_samples_csv = fopen(sample_path, "w");
        if (resource_samples_csv == nullptr) {
            cerr << "Unable to open resource sample CSV: " << sample_path << '\n';
        }
        if (resource_sampler_start(atof(sample_ms_env) / 1000.0,
                                   resource_samples_csv, sample_log) != 0) {
            cerr << "Unable to start the resource sampler\n";
        } else {
            cout << "Resource sampling every " << sample_ms_env << " ms";
            if (resource_samples_csv != nullptr) {
                cout << " -> " << sample_path;
            }
            cout << '\n';
        }
    }

    resource_snapshot(&run_begin);
    profiler_reset();
    for (size_t epoch = 0; epoch < epochs; ++epoch) {
        const double epoch_start = omp_get_wtime();
        ResourceSnapshot resource_begin;
        ResourceSnapshot resource_end;
        size_t successful_updates = 0;
        size_t failed_updates = 0;

        resource_snapshot(&resource_begin);
        profiler_scope_set(PROF_SCOPE_TRAIN);
        const double loop_start = profiler_now();
        const double loop_cpu_start = profiler_cpu_now();
        train_dataset.shuffle(static_cast<uint32_t>(epoch + 1));
        for (size_t index = 0; index < train_dataset.size(); ++index) {
            Tensor *image = nullptr;
            size_t label = 0;
            float loss = 0.0f;

            const double load_start = profiler_now();
            const double load_cpu_start = profiler_cpu_now();
            const bool loaded = train_dataset.get(index, &image, &label);
            profiler_add(PROF_DATA_LOAD, profiler_now() - load_start);
            profiler_add_cpu(PROF_DATA_LOAD, profiler_cpu_now() - load_cpu_start);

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
        profiler_add_cpu(PROF_TRAIN_LOOP, profiler_cpu_now() - loop_cpu_start);
        profiler_scope_set(PROF_SCOPE_OFF);
        const double update_seconds = omp_get_wtime() - epoch_start;

        EvaluationResult train_result;
        EvaluationResult test_result;
        const double eval_start = profiler_now();
        const double eval_cpu_start = profiler_cpu_now();
        evaluate_dataset(train_dataset, model, &train_result);
        const double train_eval_end = profiler_now();
        profiler_add(PROF_EVAL_TRAIN, train_eval_end - eval_start);
        evaluate_dataset(test_dataset, model, &test_result);
        profiler_add(PROF_EVAL_TEST, profiler_now() - train_eval_end);
        profiler_add(PROF_EVAL_TOTAL, profiler_now() - eval_start);
        profiler_add_cpu(PROF_EVAL_TOTAL, profiler_cpu_now() - eval_cpu_start);
        resource_snapshot(&resource_end);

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

        char resource_title[64];
        snprintf(resource_title, sizeof(resource_title),
                 "Resource usage: Epoch %zu/%zu", epoch + 1, epochs);
        resource_report(stdout, resource_title, &resource_begin, &resource_end,
                        requested_threads);
        if (resource_csv != nullptr) {
            resource_write_csv(resource_csv, epoch + 1, &resource_begin,
                               &resource_end, requested_threads);
            fflush(resource_csv);
        }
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

    ResourceSnapshot run_end;
    resource_snapshot(&run_end);
    resource_sampler_stop();
    resource_report(stdout, "Resource usage: whole run", &run_begin, &run_end,
                    requested_threads);
    if (resource_csv != nullptr) {
        fclose(resource_csv);
    }
    if (resource_samples_csv != nullptr) {
        fclose(resource_samples_csv);
    }

    vision_transformer_free(model);
    return EXIT_SUCCESS;
}
