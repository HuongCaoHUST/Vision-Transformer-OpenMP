#ifndef RESOURCE_MONITOR_H
#define RESOURCE_MONITOR_H

#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RESOURCE_MAX_CORES 256

/*
 * Snapshot of process and system resource counters, read from /proc and
 * getrusage().  Taking a snapshot is cheap (a few open/read/close calls), so
 * it can be taken at the start and end of every epoch.
 *
 * CPU time is process-wide: it is the sum of the CPU time of all threads,
 * expressed in seconds.  Dividing it by wall time gives the average number of
 * cores that were busy, which is the main measure of parallel efficiency.
 */
typedef struct {
    double wall;                        /* CLOCK_MONOTONIC, seconds */
    double cpu_seconds;                 /* user + system, all threads */
    unsigned long long minor_faults;
    unsigned long long major_faults;
    unsigned long long voluntary_switches;
    unsigned long long involuntary_switches;
    unsigned long long threads;
    double rss_bytes;                   /* current resident set size */
    double peak_rss_bytes;              /* high-water mark (VmHWM) */
    double virtual_bytes;               /* virtual size (VmSize) */
    unsigned core_count;                /* logical CPUs reported by /proc/stat */
    unsigned long long core_busy[RESOURCE_MAX_CORES];   /* jiffies, non-idle */
    unsigned long long core_total[RESOURCE_MAX_CORES];  /* jiffies, all */
} ResourceSnapshot;

/* Fill *snapshot with the current counters.  Never fails hard: on error the
 * missing fields stay at zero. */
void resource_snapshot(ResourceSnapshot *snapshot);

/*
 * Print a summary of the delta between two snapshots.  requested_threads is
 * the value of OMP_NUM_THREADS (or omp_get_max_threads()) and is only used to
 * express utilisation as a percentage of what was asked for.
 */
void resource_report(
    FILE *out,
    const char *title,
    const ResourceSnapshot *begin,
    const ResourceSnapshot *end,
    int requested_threads);

/*
 * Append one CSV row for the delta, writing a header if the file is empty.
 * Columns:
 *   epoch,threads,requested_threads,wall_s,cpu_s,cores_busy,util_pct,
 *   rss_mb,peak_rss_mb,vsz_mb,minor_faults,major_faults,
 *   vol_ctx_sw,invol_ctx_sw,core0_pct,core1_pct,...
 * The number of trailing core columns follows the machine's logical CPU count.
 */
void resource_write_csv(
    FILE *out,
    unsigned long long epoch,
    const ResourceSnapshot *begin,
    const ResourceSnapshot *end,
    int requested_threads);

/*
 * Background sampler: every interval_seconds a snapshot is taken, the delta
 * since the previous sample is written as one CSV row to csv (may be NULL) and
 * as one line to log (may be NULL, usually stdout).
 *
 * The sampling thread only reads /proc and getrusage(); it does not touch the
 * training data and does not change the math.  It does consume a few
 * microseconds per sample, and it competes for a CPU with the OpenMP pool, so
 * keep the interval at >= 100 ms when timing a 4-core machine.
 *
 * Returns 0 on success, -1 if the thread could not be created.
 */
int resource_sampler_start(double interval_seconds, FILE *csv, FILE *log);

/* Stop and join the sampler.  Safe to call when it was never started.
 * The FILE objects stay owned by the caller. */
void resource_sampler_stop(void);

#ifdef __cplusplus
}
#endif

#endif /* RESOURCE_MONITOR_H */
