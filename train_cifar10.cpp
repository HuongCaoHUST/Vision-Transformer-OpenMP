#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#include <sys/stat.h>
#include <unistd.h>

#include <omp.h>

#include "cifar10_dataset.hpp"
#include "cross_entropy.h"
#include "optimizer.hpp"
#include "profiler.h"
#include "resource_monitor.h"
#include "tensor.h"
#include "training_progress.hpp"
#include "vision_transformer.h"
#include "vit_model.hpp"

using namespace std;

/* Upper bound for the per-class counters; CIFAR-10 uses 10 classes. */
static constexpr size_t kMaxClasses = 64;

struct EvaluationResult {
    float total_loss = 0.0f;
    size_t successful_samples = 0;
    size_t failed_samples = 0;
    size_t correct_samples = 0;
    size_t num_classes = 0;
    size_t true_count[kMaxClasses] = {};
    size_t predicted_count[kMaxClasses] = {};
    size_t correct_count[kMaxClasses] = {};
};

/* Macro-averaged precision, recall and F1 over the classes seen in the split,
 * plus plain accuracy.  All values are percentages in [0, 100]. */
struct ClassificationMetrics {
    double accuracy = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double f1 = 0.0;
};

static string evaluation_postfix(const EvaluationResult &result)
{
    char buffer[96];
    const float loss = result.successful_samples == 0
        ? 0.0f
        : result.total_loss / static_cast<float>(result.successful_samples);
    const double accuracy = result.successful_samples == 0
        ? 0.0
        : 100.0 * static_cast<double>(result.correct_samples)
            / static_cast<double>(result.successful_samples);

    snprintf(buffer, sizeof(buffer), "loss %8.4f | acc %5.1f%%", loss, accuracy);
    return string(buffer);
}

static void evaluate_dataset(
    const Cifar10Dataset &dataset,
    const VisionTransformer *model,
    EvaluationResult *result,
    TrainingProgressBar *progress = nullptr)
{
    if (result == nullptr) {
        return;
    }

    *result = EvaluationResult{};
    for (size_t index = 0; index < dataset.size(); ++index) {
        if (progress != nullptr) {
            progress->update(index, evaluation_postfix(*result));
        }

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
        const size_t class_count = tensor_shape(logits)[1];
        const float *logit_data = tensor_data(logits);
        for (size_t class_index = 1;
             class_index < class_count;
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
        if (class_count <= kMaxClasses && label < class_count
            && predicted_class < class_count) {
            result->num_classes = class_count;
            ++result->true_count[label];
            ++result->predicted_count[predicted_class];
            if (predicted_class == label) {
                ++result->correct_count[label];
            }
        }

        tensor_free(image);
        tensor_free(logits);
        tensor_free(gradient);
    }

    if (progress != nullptr) {
        progress->update(dataset.size(), evaluation_postfix(*result));
    }
}

static float average_loss(const EvaluationResult &result)
{
    return result.successful_samples == 0
        ? 0.0f
        : result.total_loss / static_cast<float>(result.successful_samples);
}

static ClassificationMetrics classification_metrics(const EvaluationResult &result)
{
    ClassificationMetrics metrics;
    double precision_sum = 0.0;
    double recall_sum = 0.0;
    size_t classes_used = 0;

    if (result.successful_samples > 0) {
        metrics.accuracy = 100.0 * static_cast<double>(result.correct_samples)
            / static_cast<double>(result.successful_samples);
    }

    /*
     * Macro average over the classes that appear in this split, either as a
     * ground-truth label or as a prediction.  A class with no prediction (or
     * no support) contributes 0 to that side, which is the usual convention.
     */
    for (size_t class_index = 0; class_index < result.num_classes; ++class_index) {
        const size_t support = result.true_count[class_index];
        const size_t predicted = result.predicted_count[class_index];

        if (support + predicted == 0) {
            continue;
        }
        if (predicted > 0) {
            precision_sum += static_cast<double>(result.correct_count[class_index])
                / static_cast<double>(predicted);
        }
        if (support > 0) {
            recall_sum += static_cast<double>(result.correct_count[class_index])
                / static_cast<double>(support);
        }
        ++classes_used;
    }

    if (classes_used > 0) {
        metrics.precision = 100.0 * precision_sum
            / static_cast<double>(classes_used);
        metrics.recall = 100.0 * recall_sum
            / static_cast<double>(classes_used);
    }
    if (metrics.precision + metrics.recall > 0.0) {
        metrics.f1 = 2.0 * metrics.precision * metrics.recall
            / (metrics.precision + metrics.recall);
    }

    return metrics;
}

/*
 * Per-batch (per-update) logging, so a run can be followed step by step.
 * Batch size is 1, so one line is printed per sample unless BATCH_LOG_EVERY
 * throttles it.  BATCH_LOG=0|off disables it entirely.
 */
struct BatchLogConfig {
    bool enabled = true;
    size_t every = 1;
};

static BatchLogConfig read_batch_log_config(void)
{
    BatchLogConfig config;
    const char *enable_env = getenv("BATCH_LOG");
    const char *every_env = getenv("BATCH_LOG_EVERY");

    if (enable_env != nullptr
        && (enable_env[0] == '\0' || strcmp(enable_env, "0") == 0
            || strcmp(enable_env, "off") == 0)) {
        config.enabled = false;
    }

    if (every_env != nullptr) {
        const long parsed = strtol(every_env, nullptr, 10);
        if (parsed > 0) {
            config.every = static_cast<size_t>(parsed);
        }
    }

    return config;
}

/*
 * Resource reports are useful when profiling, but they clutter the terminal
 * while the interactive progress bar is active.  Hide them by default when
 * the progress bar is on; RESOURCE_REPORT=1/0 forces them on/off.
 */
static bool read_resource_report_enabled(bool progress_enabled)
{
    const char *env = getenv("RESOURCE_REPORT");
    if (env != nullptr && env[0] != '\0') {
        if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0
            || strcmp(env, "false") == 0) {
            return false;
        }
        if (strcmp(env, "1") == 0 || strcmp(env, "on") == 0
            || strcmp(env, "true") == 0) {
            return true;
        }
    }
    return !progress_enabled;
}

static FILE *open_metrics_csv(void)
{
    const char *path = getenv("METRICS_CSV");
    FILE *file;

    if (path != nullptr
        && (path[0] == '\0' || strcmp(path, "0") == 0
            || strcmp(path, "off") == 0)) {
        return nullptr;
    }

    if (path == nullptr) {
        mkdir("runs", 0755);
        path = "runs/metrics.csv";
    }

    file = fopen(path, "w");
    if (file == nullptr) {
        cerr << "Unable to open metrics CSV: " << path << '\n';
        return nullptr;
    }

    cout << "Metrics CSV: " << path << '\n';
    return file;
}

static void write_metrics_csv(
    FILE *file,
    size_t epoch,
    size_t epochs,
    int threads,
    const ClassificationMetrics &train_metrics,
    const ClassificationMetrics &test_metrics,
    const EvaluationResult &train_result,
    const EvaluationResult &test_result,
    float train_loss,
    float test_loss,
    size_t updates,
    size_t failed,
    double epoch_seconds)
{
    if (file == nullptr) {
        return;
    }

    if (ftell(file) == 0) {
        fputs("epoch,epochs,threads,train_loss,train_accuracy,train_precision,"
              "train_recall,train_f1,test_loss,test_accuracy,test_precision,"
              "test_recall,test_f1,updates,failed,train_samples,"
              "test_samples,epoch_seconds,updates_per_second\n",
              file);
    }

    fprintf(file,
            "%zu,%zu,%d,%.6f,%.2f,%.2f,%.2f,%.2f,%.6f,%.2f,%.2f,%.2f,%.2f,"
            "%zu,%zu,%zu,%zu,%.6f,%.2f\n",
            epoch,
            epochs,
            threads,
            train_loss,
            train_metrics.accuracy,
            train_metrics.precision,
            train_metrics.recall,
            train_metrics.f1,
            test_loss,
            test_metrics.accuracy,
            test_metrics.precision,
            test_metrics.recall,
            test_metrics.f1,
            updates,
            failed,
            train_result.successful_samples,
            test_result.successful_samples,
            epoch_seconds,
            epoch_seconds > 0.0
                ? static_cast<double>(updates) / epoch_seconds
                : 0.0);
    fflush(file);
}

static float schedule_lr(float base, size_t epoch, size_t epochs, size_t warmup)
{
    if (epochs <= 1) {
        return base;
    }
    if (warmup > 0 && epoch < warmup) {
        return base * (float)(epoch + 1) / (float)warmup;
    }
    if (epochs <= warmup + 1) {
        return base;
    }
    const double pi = 3.14159265358979323846;
    const double t = (double)(epoch - warmup) / (double)(epochs - warmup - 1);
    return (float)(0.5 * base * (1.0 + cos(pi * t)));
}

int main(int argc, char **argv)
{
    const size_t epochs = argc > 1 ? strtoul(argv[1], nullptr, 10) : 1;
    const size_t max_samples = argc > 2 ? strtoul(argv[2], nullptr, 10) : 100;
    const char *weights_path = argc > 3 ? argv[3] : nullptr;
    const float base_learning_rate = 0.001f;
    const OptimizerConfig opt_cfg = optimizer_config_from_env();
    const char *augment_env = getenv("DATA_AUGMENT");
    const bool data_augment = augment_env != nullptr
        && (strcmp(augment_env, "1") == 0 || strcmp(augment_env, "on") == 0
            || strcmp(augment_env, "true") == 0);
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

    const VitModelConfig model_cfg = vit_model_config();
    model = vision_transformer_create(32, 32, 8, 3, model_cfg.embed_dim,
                                      model_cfg.heads, model_cfg.mlp_hidden,
                                      model_cfg.blocks, 10);
    if (model == nullptr) {
        cerr << "Unable to create Vision Transformer\n";
        return EXIT_FAILURE;
    }

    cout << "Model: embed " << model_cfg.embed_dim << ", heads "
         << model_cfg.heads << ", MLP " << model_cfg.mlp_hidden << ", blocks "
         << model_cfg.blocks << '\n';
    cout << "Training samples: " << train_dataset.size() << '\n';
    cout << "Evaluation samples: " << test_dataset.size() << '\n';
    cout << "Epochs: " << epochs << '\n';
    cout << "OpenMP max threads: " << omp_get_max_threads() << '\n';
    cout << "Trainable parameters: full ViT (batch size = 1)\n";
    cout << "Learning rate: " << base_learning_rate << '\n';
    cout << "Optimizer: momentum " << opt_cfg.momentum
         << ", weight decay " << opt_cfg.weight_decay
         << ", warmup " << opt_cfg.warmup_epochs << " epochs\n";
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
    const bool progress_enabled = TrainingProgressBar::enabled_from_env();
    const bool resource_report_enabled =
        read_resource_report_enabled(progress_enabled);

    if (resource_csv_path != nullptr && resource_csv_path[0] != '\0') {
        resource_csv = fopen(resource_csv_path, "w");
        if (resource_csv == nullptr) {
            cerr << "Unable to open resource CSV: " << resource_csv_path << '\n';
        }
    }

    if (sample_ms_env != nullptr && atof(sample_ms_env) > 0.0) {
        const char *sample_path = getenv("RESOURCE_SAMPLE_CSV");
        const char *print_env = getenv("RESOURCE_SAMPLE_PRINT");
        bool print_samples = !progress_enabled;
        if (print_env != nullptr && print_env[0] != '\0') {
            print_samples = !(strcmp(print_env, "0") == 0
                              || strcmp(print_env, "off") == 0
                              || strcmp(print_env, "false") == 0);
        }
        FILE *sample_log = print_samples ? stdout : nullptr;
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
    FILE *metrics_csv = open_metrics_csv();
    const BatchLogConfig batch_log = read_batch_log_config();
    const bool batch_log_active =
        batch_log.enabled
        && (!progress_enabled || isatty(STDOUT_FILENO) == 0);

    if (progress_enabled) {
        cout << "Progress bar: enabled on stderr (PROGRESS_BAR=0 to disable)\n";
    } else if (batch_log.enabled) {
        cout << "Per-batch log: "
             << (batch_log.every <= 1 ? "every batch"
                                      : "every " + to_string(batch_log.every)
                                            + " batches")
             << " (BATCH_LOG=0 to disable)\n";
    }

    profiler_reset();
    for (size_t epoch = 0; epoch < epochs; ++epoch) {
        const double epoch_start = omp_get_wtime();
        const float epoch_lr = schedule_lr(
            base_learning_rate, epoch, epochs, (size_t)opt_cfg.warmup_epochs);
        ResourceSnapshot resource_begin;
        ResourceSnapshot resource_end;
        size_t successful_updates = 0;
        size_t failed_updates = 0;

        resource_snapshot(&resource_begin);
        profiler_scope_set(PROF_SCOPE_TRAIN);
        const double loop_start = profiler_now();
        const double loop_cpu_start = profiler_cpu_now();
        train_dataset.shuffle(static_cast<uint32_t>(epoch + 1));
        double epoch_loss_sum = 0.0;
        const double batch_log_start = omp_get_wtime();
        TrainingProgressBar train_progress(
            progress_enabled,
            "Epoch " + to_string(epoch + 1) + "/" + to_string(epochs) + " ",
            train_dataset.size());
        for (size_t index = 0; index < train_dataset.size(); ++index) {
            Tensor *image = nullptr;
            size_t label = 0;
            float loss = 0.0f;

            const double load_start = profiler_now();
            const double load_cpu_start = profiler_cpu_now();
            const bool loaded = train_dataset.get(index, &image, &label, data_augment);
            profiler_add(PROF_DATA_LOAD, profiler_now() - load_start);
            profiler_add_cpu(PROF_DATA_LOAD, profiler_cpu_now() - load_cpu_start);

            if (!loaded
                || vision_transformer_train_step(
                       model, image, label, epoch_lr, opt_cfg.momentum,
                       opt_cfg.weight_decay, &loss) != TENSOR_OK) {
                ++failed_updates;
                if (batch_log_active) {
                    cout << "Epoch " << (epoch + 1) << '/' << epochs
                         << " - batch " << (index + 1) << '/'
                         << train_dataset.size() << " - failed\n" << flush;
                } else if (train_progress.active()) {
                    train_progress.update(index + 1, "failed");
                }
                tensor_free(image);
                continue;
            }

            ++successful_updates;
            epoch_loss_sum += loss;
            if (batch_log_active
                && (successful_updates % batch_log.every == 0
                    || index + 1 == train_dataset.size())) {
                const double now = omp_get_wtime();
                const double elapsed = now - batch_log_start;

                cout << "Epoch " << (epoch + 1) << '/' << epochs
                     << " - batch " << (index + 1) << '/'
                     << train_dataset.size()
                     << " - loss: " << fixed << setprecision(6) << loss
                     << " - avg step loss: "
                     << (epoch_loss_sum
                             / static_cast<double>(successful_updates))
                     << " - lr: " << epoch_lr
                     << " - samples/s: " << setprecision(2)
                     << (elapsed > 0.0
                             ? static_cast<double>(successful_updates) / elapsed
                             : 0.0)
                     << " - elapsed: " << elapsed << " s"
                     << '\n' << flush;
                cout << setprecision(6);
            } else if (train_progress.active()) {
                const double now = omp_get_wtime();
                const double elapsed = now - batch_log_start;
                char postfix[160];

                snprintf(postfix, sizeof(postfix),
                         "loss %8.4f | avg %8.4f | lr %8.4f | %8.1f samples/s",
                         loss,
                         epoch_loss_sum
                             / static_cast<double>(successful_updates),
                         epoch_lr,
                         elapsed > 0.0
                             ? static_cast<double>(successful_updates) / elapsed
                             : 0.0);
                train_progress.update(index + 1, postfix);
            }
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
        TrainingProgressBar train_eval_progress(
            progress_enabled,
            "Epoch " + to_string(epoch + 1) + "/" + to_string(epochs)
                + " eval train ",
            train_dataset.size());
        evaluate_dataset(train_dataset, model, &train_result,
                         &train_eval_progress);
        const double train_eval_end = profiler_now();
        profiler_add(PROF_EVAL_TRAIN, train_eval_end - eval_start);
        TrainingProgressBar test_eval_progress(
            progress_enabled,
            "Epoch " + to_string(epoch + 1) + "/" + to_string(epochs)
                + " eval test ",
            test_dataset.size());
        evaluate_dataset(test_dataset, model, &test_result,
                         &test_eval_progress);
        profiler_add(PROF_EVAL_TEST, profiler_now() - train_eval_end);
        profiler_add(PROF_EVAL_TOTAL, profiler_now() - eval_start);
        profiler_add_cpu(PROF_EVAL_TOTAL, profiler_cpu_now() - eval_cpu_start);
        resource_snapshot(&resource_end);

        const double epoch_seconds = omp_get_wtime() - epoch_start;
        const ClassificationMetrics train_metrics =
            classification_metrics(train_result);
        const ClassificationMetrics test_metrics =
            classification_metrics(test_result);
        const float train_loss = average_loss(train_result);
        const float test_loss = average_loss(test_result);

        cout << "Epoch " << (epoch + 1)
             << "/" << epochs
             << " - train loss: " << fixed << setprecision(6) << train_loss
             << " - train accuracy: " << setprecision(2)
             << train_metrics.accuracy << "%"
             << " - train precision: " << train_metrics.precision << "%"
             << " - train recall: " << train_metrics.recall << "%"
             << " - train f1: " << train_metrics.f1 << "%"
             << " - test loss: " << setprecision(6) << test_loss
             << " - test accuracy: " << setprecision(2)
             << test_metrics.accuracy << "%"
             << " - test precision: " << test_metrics.precision << "%"
             << " - test recall: " << test_metrics.recall << "%"
             << " - test f1: " << test_metrics.f1 << "%"
             << " - updates: " << successful_updates
             << " - failed: " << failed_updates
             << " - train eval failed: " << train_result.failed_samples
             << " - test eval failed: " << test_result.failed_samples
             << " - time: " << setprecision(6) << epoch_seconds << " s"
             << " - train updates/s: "
             << (update_seconds > 0.0
                     ? static_cast<double>(successful_updates) / update_seconds
                     : 0.0)
             << '\n' << flush;

        write_metrics_csv(metrics_csv, epoch + 1, epochs, requested_threads,
                          train_metrics, test_metrics, train_result,
                          test_result, train_loss, test_loss,
                          successful_updates, failed_updates, epoch_seconds);

        char report_title[64];
        snprintf(report_title, sizeof(report_title),
                 "Epoch %zu/%zu breakdown", epoch + 1, epochs);
        profiler_report(stdout, report_title, epoch_seconds);

        if (resource_report_enabled) {
            char resource_title[64];
            snprintf(resource_title, sizeof(resource_title),
                     "Resource usage: Epoch %zu/%zu", epoch + 1, epochs);
            resource_report(stdout, resource_title, &resource_begin,
                            &resource_end, requested_threads);
        }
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
    if (resource_report_enabled) {
        resource_report(stdout, "Resource usage: whole run", &run_begin,
                        &run_end, requested_threads);
    }
    if (resource_csv != nullptr) {
        fclose(resource_csv);
    }
    if (resource_samples_csv != nullptr) {
        fclose(resource_samples_csv);
    }
    if (metrics_csv != nullptr) {
        fclose(metrics_csv);
    }

    vision_transformer_free(model);
    return EXIT_SUCCESS;
}
