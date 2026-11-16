#ifndef PROFILER_H
#define PROFILER_H

#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Stage-based wall-clock profiler.
 *
 * The counters are process-global and not thread-safe: use them while the
 * measured code runs serially, or add per-thread accumulators before timing
 * code that is parallelized with OpenMP.
 *
 * Low-level layer instrumentation (inside attention/MLP/encoder blocks) only
 * accumulates while the scope is PROF_SCOPE_TRAIN.  The evaluation passes run
 * with the scope off so that their cost is reported separately and does not
 * pollute the training forward/backward breakdown.
 */
typedef enum {
    PROF_DATA_LOAD = 0,
    PROF_TRAIN_LOOP,
    PROF_TRAIN_STEP,
    PROF_FWD_TOTAL,
    PROF_FWD_PATCH,
    PROF_FWD_CLS,
    PROF_FWD_POS,
    PROF_FWD_BLOCKS,
    PROF_FWD_LN1,
    PROF_FWD_MHA,
    PROF_FWD_MHA_QKV,
    PROF_FWD_MHA_ATTN,
    PROF_FWD_MHA_OUT,
    PROF_FWD_LN2,
    PROF_FWD_MLP,
    PROF_FWD_MLP_L1,
    PROF_FWD_MLP_GELU,
    PROF_FWD_MLP_L2,
    PROF_FWD_RESIDUAL,
    PROF_FWD_CLASSIFIER,
    PROF_LOSS,
    PROF_BWD_TOTAL,
    PROF_BWD_FEATURE_GRAD,
    PROF_BWD_CLASSIFIER_UPDATE,
    PROF_BWD_BLOCKS,
    PROF_BWD_BLOCK_RECOMPUTE,
    PROF_BWD_MLP,
    PROF_BWD_MLP_RECOMPUTE,
    PROF_BWD_MLP_INPUT_GRAD,
    PROF_BWD_MLP_INPUT_UPDATE,
    PROF_BWD_MLP_OUTPUT_UPDATE,
    PROF_BWD_LN2,
    PROF_BWD_MHA,
    PROF_BWD_MHA_RECOMPUTE,
    PROF_BWD_MHA_OUT,
    PROF_BWD_MHA_ATTN,
    PROF_BWD_MHA_QKV,
    PROF_BWD_MHA_UPDATE,
    PROF_BWD_LN1,
    PROF_BWD_RESIDUAL,
    PROF_BWD_POS,
    PROF_BWD_CLS,
    PROF_BWD_PATCH,
    PROF_EVAL_TOTAL,
    PROF_EVAL_TRAIN,
    PROF_EVAL_TEST,
    PROF_EVAL_DATA_LOAD,
    PROF_EVAL_FORWARD,
    PROF_EVAL_LOSS,
    PROF_SAVE_WEIGHTS,
    PROF_STAGE_COUNT
} ProfileStage;

typedef enum {
    PROF_SCOPE_OFF = 0,
    PROF_SCOPE_TRAIN,
    PROF_SCOPE_RECOMPUTE
} ProfilerScope;

/* Monotonic wall-clock timestamp in seconds. */
double profiler_now(void);

/* Process-wide CPU time in seconds, summed over all threads.  A delta of this
 * value divided by the matching wall-clock delta is the average number of
 * cores that were busy during the interval. */
double profiler_cpu_now(void);

/* Accumulate one measured interval for a stage, unconditionally. */
void profiler_add(ProfileStage stage, double seconds);

/* Same, but ignored unless the scope is PROF_SCOPE_TRAIN. */
void profiler_add_scoped(ProfileStage stage, double seconds);

/* Accumulate CPU seconds for a stage, next to the wall-clock interval. */
void profiler_add_cpu(ProfileStage stage, double seconds);
void profiler_add_cpu_scoped(ProfileStage stage, double seconds);

/* Clear all accumulated counters, usually at the start of an epoch. */
void profiler_reset(void);

void profiler_scope_set(ProfilerScope scope);
ProfilerScope profiler_scope_get(void);

double profiler_stage_seconds(ProfileStage stage);
unsigned long long profiler_stage_calls(ProfileStage stage);
double profiler_stage_cpu_seconds(ProfileStage stage);

/* Print a hierarchical breakdown; wall_seconds is the wall time of the epoch. */
void profiler_report(FILE *out, const char *title, double wall_seconds);

#ifdef __cplusplus
}
#endif

#endif /* PROFILER_H */
