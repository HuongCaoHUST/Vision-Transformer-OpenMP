/* clock_gettime / CLOCK_MONOTONIC are POSIX, not ISO C11. */
#define _POSIX_C_SOURCE 199309L

#include "profiler.h"

#include <string.h>
#include <time.h>

typedef struct {
    double seconds;
    double cpu_seconds;
    unsigned long long calls;
} StageCounter;

static StageCounter stage_counters[PROF_STAGE_COUNT];
static ProfilerScope current_scope = PROF_SCOPE_OFF;

double profiler_now(void)
{
    struct timespec timestamp;

    if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) {
        return 0.0;
    }

    return (double)timestamp.tv_sec + (double)timestamp.tv_nsec * 1e-9;
}

double profiler_cpu_now(void)
{
    struct timespec timestamp;

    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &timestamp) != 0) {
        return 0.0;
    }

    return (double)timestamp.tv_sec + (double)timestamp.tv_nsec * 1e-9;
}

void profiler_add(ProfileStage stage, double seconds)
{
    if ((unsigned)stage >= (unsigned)PROF_STAGE_COUNT || seconds < 0.0) {
        return;
    }

    stage_counters[stage].seconds += seconds;
    ++stage_counters[stage].calls;
}

void profiler_add_cpu(ProfileStage stage, double seconds)
{
    if ((unsigned)stage >= (unsigned)PROF_STAGE_COUNT || seconds < 0.0) {
        return;
    }

    stage_counters[stage].cpu_seconds += seconds;
}

void profiler_add_cpu_scoped(ProfileStage stage, double seconds)
{
    if (current_scope == PROF_SCOPE_TRAIN) {
        profiler_add_cpu(stage, seconds);
    }
}

void profiler_add_scoped(ProfileStage stage, double seconds)
{
    if (current_scope == PROF_SCOPE_TRAIN) {
        profiler_add(stage, seconds);
    }
}

void profiler_reset(void)
{
    memset(stage_counters, 0, sizeof(stage_counters));
}

void profiler_scope_set(ProfilerScope scope)
{
    current_scope = scope;
}

ProfilerScope profiler_scope_get(void)
{
    return current_scope;
}

double profiler_stage_seconds(ProfileStage stage)
{
    if ((unsigned)stage >= (unsigned)PROF_STAGE_COUNT) {
        return 0.0;
    }

    return stage_counters[stage].seconds;
}

unsigned long long profiler_stage_calls(ProfileStage stage)
{
    if ((unsigned)stage >= (unsigned)PROF_STAGE_COUNT) {
        return 0;
    }

    return stage_counters[stage].calls;
}

double profiler_stage_cpu_seconds(ProfileStage stage)
{
    if ((unsigned)stage >= (unsigned)PROF_STAGE_COUNT) {
        return 0.0;
    }

    return stage_counters[stage].cpu_seconds;
}

typedef struct {
    ProfileStage stage;
    int indent;
    const char *label;
} ReportEntry;

static const ReportEntry report_entries[] = {
    {PROF_TRAIN_LOOP, 0, "training loop (samples + data load)"},
    {PROF_DATA_LOAD, 1, "data load (cv::imread)"},
    {PROF_TRAIN_STEP, 1, "train step (forward + backward + update)"},
    {PROF_FWD_TOTAL, 2, "forward"},
    {PROF_FWD_PATCH, 3, "patch embedding"},
    {PROF_FWD_CLS, 3, "CLS token"},
    {PROF_FWD_POS, 3, "positional embedding"},
    {PROF_FWD_BLOCKS, 3, "encoder blocks"},
    {PROF_FWD_LN1, 4, "LayerNorm 1"},
    {PROF_FWD_MHA, 4, "self-attention"},
    {PROF_FWD_MHA_QKV, 5, "Q/K/V projection"},
    {PROF_FWD_MHA_ATTN, 5, "scores + softmax + context"},
    {PROF_FWD_MHA_OUT, 5, "output projection"},
    {PROF_FWD_RESIDUAL, 4, "residual add"},
    {PROF_FWD_LN2, 4, "LayerNorm 2"},
    {PROF_FWD_MLP, 4, "MLP"},
    {PROF_FWD_MLP_L1, 5, "linear 1"},
    {PROF_FWD_MLP_GELU, 5, "GELU"},
    {PROF_FWD_MLP_L2, 5, "linear 2"},
    {PROF_FWD_CLASSIFIER, 3, "classifier"},
    {PROF_LOSS, 2, "cross-entropy loss"},
    {PROF_BWD_TOTAL, 2, "backward + update"},
    {PROF_BWD_FEATURE_GRAD, 3, "dL/dCLS feature gradient"},
    {PROF_BWD_CLASSIFIER_UPDATE, 3, "classifier update"},
    {PROF_BWD_BLOCKS, 3, "encoder blocks"},
    {PROF_BWD_BLOCK_RECOMPUTE, 4, "forward recompute"},
    {PROF_BWD_MLP, 4, "MLP backward + update"},
    {PROF_BWD_MLP_RECOMPUTE, 5, "recompute hidden linear"},
    {PROF_BWD_MLP_INPUT_GRAD, 5, "hidden + input gradient"},
    {PROF_BWD_MLP_INPUT_UPDATE, 5, "input weight/bias update"},
    {PROF_BWD_MLP_OUTPUT_UPDATE, 5, "output weight/bias update"},
    {PROF_BWD_LN2, 4, "LayerNorm 2 backward"},
    {PROF_BWD_RESIDUAL, 4, "residual gradient add"},
    {PROF_BWD_MHA, 4, "self-attention backward + update"},
    {PROF_BWD_MHA_RECOMPUTE, 5, "recompute Q/K/V + attention"},
    {PROF_BWD_MHA_OUT, 5, "output projection backward"},
    {PROF_BWD_MHA_ATTN, 5, "attention backward"},
    {PROF_BWD_MHA_QKV, 5, "Q/K/V projection backward"},
    {PROF_BWD_MHA_UPDATE, 5, "parameter update"},
    {PROF_BWD_LN1, 4, "LayerNorm 1 backward"},
    {PROF_BWD_POS, 3, "positional embedding backward"},
    {PROF_BWD_CLS, 3, "CLS token backward"},
    {PROF_BWD_PATCH, 3, "patch embedding backward"},
    {PROF_EVAL_TOTAL, 0, "evaluation (train + test)"},
    {PROF_EVAL_DATA_LOAD, 1, "data load"},
    {PROF_EVAL_FORWARD, 1, "forward"},
    {PROF_EVAL_LOSS, 1, "loss"},
    {PROF_EVAL_TRAIN, 1, "train split"},
    {PROF_EVAL_TEST, 1, "test split"}
};

static void print_entry(
    FILE *out,
    const ReportEntry *entry,
    double wall_seconds)
{
    const StageCounter *counter = &stage_counters[entry->stage];
    double share;
    double milliseconds_per_call;
    int i;

    if (counter->calls == 0) {
        return;
    }

    share = wall_seconds > 0.0 ? 100.0 * counter->seconds / wall_seconds : 0.0;
    milliseconds_per_call =
        1000.0 * counter->seconds / (double)counter->calls;

    for (i = 0; i < entry->indent; ++i) {
        fputs("  ", out);
    }
    fprintf(out, "%-52s %10.4f %7.1f ", entry->label, counter->seconds, share);
    if (counter->cpu_seconds > 0.0 && counter->seconds > 0.0) {
        fprintf(out, "%6.2f", counter->cpu_seconds / counter->seconds);
    } else {
        fputs("     -", out);
    }
    fprintf(out, " %10.3f %10llu\n",
            milliseconds_per_call, counter->calls);
}

void profiler_report(FILE *out, const char *title, double wall_seconds)
{
    const double loop_seconds = stage_counters[PROF_TRAIN_LOOP].seconds;
    const double eval_seconds = stage_counters[PROF_EVAL_TOTAL].seconds;
    const double measured_seconds = loop_seconds + eval_seconds;
    double unaccounted_seconds = wall_seconds - measured_seconds;
    size_t i;

    if (unaccounted_seconds < 0.0) {
        unaccounted_seconds = 0.0;
    }

    if (out == NULL) {
        out = stdout;
    }

    fprintf(out, "\n=== %s ===\n", title == NULL ? "profile" : title);
    fprintf(out, "epoch wall        : %10.4f s\n", wall_seconds);
    fprintf(out, "measured (loop+ev): %10.4f s  (%.1f%%)\n",
            measured_seconds,
            wall_seconds > 0.0 ? 100.0 * measured_seconds / wall_seconds : 0.0);
    fprintf(out, "unaccounted       : %10.4f s\n", unaccounted_seconds);
    fputc('\n', out);
    fprintf(out, "%-52s %10s %7s %6s %10s %10s\n",
            "stage", "total(s)", "%wall", "cores", "ms/call", "calls");
    fputs("-----------------------------------------------------------------------------------------------\n",
          out);

    for (i = 0; i < sizeof(report_entries) / sizeof(report_entries[0]); ++i) {
        print_entry(out, &report_entries[i], wall_seconds);
    }

    fputs("-----------------------------------------------------------------------------------------------\n",
          out);
    fputs("note: layer rows are measured only in the training scope; evaluation is reported separately.\n",
          out);
    fputs("note: cores = process CPU time / wall time for that stage (2.0 means two cores busy).\n",
          out);
}
