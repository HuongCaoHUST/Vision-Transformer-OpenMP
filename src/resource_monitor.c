/* clock_gettime / pthread_condattr_setclock are POSIX, not ISO C11. */
#define _POSIX_C_SOURCE 200809L

#include "resource_monitor.h"

#include <errno.h>
#include <pthread.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double monotonic_now(void)
{
    struct timespec timestamp;

    if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) {
        return 0.0;
    }

    return (double)timestamp.tv_sec + (double)timestamp.tv_nsec * 1e-9;
}

/*
 * /proc/stat starts with "cpu  ..." (aggregate) followed by "cpu0", "cpu1", ...
 * Each core row is: user nice system idle iowait irq softirq steal.
 * A core is "busy" when it is not in idle or iowait.
 */
static void read_cpu_times(ResourceSnapshot *snapshot)
{
    FILE *file = fopen("/proc/stat", "r");
    char line[512];
    unsigned cores = 0;

    if (file == NULL) {
        return;
    }

    while (fgets(line, sizeof(line), file) != NULL) {
        unsigned index = 0;
        unsigned long long user = 0;
        unsigned long long nice = 0;
        unsigned long long system = 0;
        unsigned long long idle = 0;
        unsigned long long iowait = 0;
        unsigned long long irq = 0;
        unsigned long long softirq = 0;
        unsigned long long steal = 0;
        unsigned long long total;
        int matched;

        if (strncmp(line, "cpu", 3) != 0) {
            break; /* core rows are contiguous and come first */
        }
        if (line[3] == ' ') {
            continue; /* aggregate "cpu " row */
        }

        matched = sscanf(line, "cpu%u %llu %llu %llu %llu %llu %llu %llu %llu",
                         &index, &user, &nice, &system, &idle, &iowait,
                         &irq, &softirq, &steal);
        if (matched < 6 || index >= RESOURCE_MAX_CORES) {
            continue;
        }

        total = user + nice + system + idle + iowait + irq + softirq + steal;
        snapshot->core_busy[index] = total - (idle + iowait);
        snapshot->core_total[index] = total;
        if (index + 1 > cores) {
            cores = index + 1;
        }
    }

    fclose(file);
    snapshot->core_count = cores;
}

static void read_process_times(ResourceSnapshot *snapshot)
{
    struct rusage usage;

    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return;
    }

    snapshot->cpu_seconds =
        (double)usage.ru_utime.tv_sec + (double)usage.ru_utime.tv_usec * 1e-6
        + (double)usage.ru_stime.tv_sec + (double)usage.ru_stime.tv_usec * 1e-6;
    snapshot->minor_faults = (unsigned long long)usage.ru_minflt;
    snapshot->major_faults = (unsigned long long)usage.ru_majflt;
    snapshot->voluntary_switches = (unsigned long long)usage.ru_nvcsw;
    snapshot->involuntary_switches = (unsigned long long)usage.ru_nivcsw;
}

static void read_memory(ResourceSnapshot *snapshot)
{
    FILE *file = fopen("/proc/self/status", "r");
    char line[256];

    if (file == NULL) {
        return;
    }

    while (fgets(line, sizeof(line), file) != NULL) {
        char key[32];
        unsigned long value;

        if (sscanf(line, "%31[^:]: %lu", key, &value) != 2) {
            continue;
        }

        if (strcmp(key, "VmRSS") == 0) {
            snapshot->rss_bytes = 1024.0 * (double)value;
        } else if (strcmp(key, "VmHWM") == 0) {
            snapshot->peak_rss_bytes = 1024.0 * (double)value;
        } else if (strcmp(key, "VmSize") == 0) {
            snapshot->virtual_bytes = 1024.0 * (double)value;
        } else if (strcmp(key, "Threads") == 0) {
            snapshot->threads = (unsigned long long)value;
        }
    }

    fclose(file);
}

void resource_snapshot(ResourceSnapshot *snapshot)
{
    if (snapshot == NULL) {
        return;
    }

    memset(snapshot, 0, sizeof(*snapshot));
    snapshot->wall = monotonic_now();
    read_cpu_times(snapshot);
    read_process_times(snapshot);
    read_memory(snapshot);
}

static double busy_percent(
    const ResourceSnapshot *begin,
    const ResourceSnapshot *end,
    unsigned core)
{
    unsigned long long busy = end->core_busy[core] - begin->core_busy[core];
    unsigned long long total = end->core_total[core] - begin->core_total[core];

    return total == 0 ? 0.0 : 100.0 * (double)busy / (double)total;
}

void resource_report(
    FILE *out,
    const char *title,
    const ResourceSnapshot *begin,
    const ResourceSnapshot *end,
    int requested_threads)
{
    double wall;
    double cpu;
    double cores_busy;
    double system_busy = 0.0;
    double busiest = 0.0;
    double quietest = 100.0;
    unsigned busy_cores = 0;
    unsigned core;
    unsigned cores;

    if (out == NULL || begin == NULL || end == NULL) {
        return;
    }

    wall = end->wall - begin->wall;
    cpu = end->cpu_seconds - begin->cpu_seconds;
    cores_busy = wall > 0.0 ? cpu / wall : 0.0;
    cores = end->core_count < begin->core_count
        ? end->core_count
        : begin->core_count;

    fprintf(out, "\n=== %s ===\n", title == NULL ? "resource usage" : title);
    fprintf(out, "wall time           : %8.4f s\n", wall);
    fprintf(out, "process CPU (u+s)   : %8.4f s  -> %.2f cores busy on average\n",
            cpu, cores_busy);

    if (requested_threads > 0) {
        fprintf(out, "                      %6.1f%% of %d requested threads",
                100.0 * cores_busy / (double)requested_threads,
                requested_threads);
    } else {
        fputs("                      (OMP_NUM_THREADS not set)", out);
    }

    {
        unsigned long long busy_sum = 0;
        unsigned long long total_sum = 0;

        for (core = 0; core < cores; ++core) {
            busy_sum += end->core_busy[core] - begin->core_busy[core];
            total_sum += end->core_total[core] - begin->core_total[core];
        }
        system_busy = total_sum == 0
            ? 0.0
            : 100.0 * (double)busy_sum / (double)total_sum;

        {
            const long ticks = sysconf(_SC_CLK_TCK);
            const double system_cpu = ticks > 0
                ? (double)busy_sum / (double)ticks
                : 0.0;
            const double other_cores = wall > 0.0
                ? system_cpu / wall - cores_busy
                : 0.0;

            fprintf(out,
                    " | system busy %.1f%%\n"
                    "background/other    : %8.2f cores busy (measurement noise)\n",
                    system_busy,
                    other_cores > 0.0 ? other_cores : 0.0);
        }
    }

    fprintf(out,
            "memory              : RSS %.1f MB | peak %.1f MB | VSZ %.1f MB\n",
            end->rss_bytes / (1024.0 * 1024.0),
            end->peak_rss_bytes / (1024.0 * 1024.0),
            end->virtual_bytes / (1024.0 * 1024.0));
    fprintf(out,
            "faults / switches   : minor +%llu | major +%llu | vol ctx +%llu"
            " | invol ctx +%llu | threads %llu\n",
            end->minor_faults - begin->minor_faults,
            end->major_faults - begin->major_faults,
            end->voluntary_switches - begin->voluntary_switches,
            end->involuntary_switches - begin->involuntary_switches,
            end->threads);

    if (cores == 0) {
        return;
    }

    for (core = 0; core < cores; ++core) {
        double percent = busy_percent(begin, end, core);

        if (percent > busiest) {
            busiest = percent;
        }
        if (percent < quietest) {
            quietest = percent;
        }
        if (percent >= 50.0) {
            ++busy_cores;
        }
        if (core % 4 == 0) {
            fputs("per-core busy %      :", out);
        }
        fprintf(out, " cpu%-2u %5.1f%%", core, percent);
        if (core % 4 == 3 || core + 1 == cores) {
            fputc('\n', out);
        }
    }

    fprintf(out,
            "                      %u core(s) above 50%% | busiest %.1f%%"
            " | quietest %.1f%%\n",
            busy_cores, busiest, quietest);
    fputs("note: per-core % is system-wide (other processes included); compare"
          " with background/other above.\n", out);
}

void resource_write_csv(
    FILE *out,
    unsigned long long epoch,
    const ResourceSnapshot *begin,
    const ResourceSnapshot *end,
    int requested_threads)
{
    double wall;
    double cpu;
    double cores_busy;
    unsigned cores;
    unsigned core;

    if (out == NULL || begin == NULL || end == NULL) {
        return;
    }

    wall = end->wall - begin->wall;
    cpu = end->cpu_seconds - begin->cpu_seconds;
    cores_busy = wall > 0.0 ? cpu / wall : 0.0;
    cores = end->core_count < begin->core_count
        ? end->core_count
        : begin->core_count;

    if (ftell(out) == 0) {
        fputs("epoch,threads,requested_threads,wall_s,cpu_s,cores_busy,"
              "util_pct,rss_mb,peak_rss_mb,vsz_mb,minor_faults,major_faults,"
              "vol_ctx_sw,invol_ctx_sw",
              out);
        for (core = 0; core < cores; ++core) {
            fprintf(out, ",core%u_pct", core);
        }
        fputc('\n', out);
    }

    fprintf(out,
            "%llu,%llu,%d,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f,%.1f,%llu,%llu,%llu,%llu",
            epoch,
            end->threads,
            requested_threads,
            wall,
            cpu,
            cores_busy,
            requested_threads > 0
                ? 100.0 * cores_busy / (double)requested_threads
                : 0.0,
            end->rss_bytes / (1024.0 * 1024.0),
            end->peak_rss_bytes / (1024.0 * 1024.0),
            end->virtual_bytes / (1024.0 * 1024.0),
            end->minor_faults - begin->minor_faults,
            end->major_faults - begin->major_faults,
            end->voluntary_switches - begin->voluntary_switches,
            end->involuntary_switches - begin->involuntary_switches);

    for (core = 0; core < cores; ++core) {
        fprintf(out, ",%.1f", busy_percent(begin, end, core));
    }
    fputc('\n', out);
}

/* ------------------------------------------------------------------ */
/* Background sampler                                                  */
/* ------------------------------------------------------------------ */

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t wakeup;
    pthread_t thread;
    int running;
    int stop_requested;
    int message_initialised;
    double interval;
    double start_wall;
    FILE *csv;
    FILE *log;
    unsigned long long samples;
} SamplerState;

static SamplerState sampler;

static void timespec_add_seconds(struct timespec *timestamp, double seconds)
{
    long long nanoseconds = (long long)(seconds * 1e9);

    timestamp->tv_sec += (time_t)(nanoseconds / 1000000000LL);
    timestamp->tv_nsec += (long)(nanoseconds % 1000000000LL);
    if (timestamp->tv_nsec >= 1000000000L) {
        timestamp->tv_sec += 1;
        timestamp->tv_nsec -= 1000000000L;
    }
}

static void sampler_write_header(FILE *csv, unsigned cores)
{
    unsigned core;

    if (csv == NULL) {
        return;
    }

    fputs("t_s,cpu_s,cores_busy,rss_mb,peak_rss_mb,threads,"
          "vol_ctx_sw,invol_ctx_sw",
          csv);
    for (core = 0; core < cores; ++core) {
        fprintf(csv, ",core%u_pct", core);
    }
    fputc('\n', csv);
}

static void sampler_emit(
    const ResourceSnapshot *begin,
    const ResourceSnapshot *end)
{
    double wall = end->wall - begin->wall;
    double cpu = end->cpu_seconds - begin->cpu_seconds;
    double cores_busy = wall > 0.0 ? cpu / wall : 0.0;
    unsigned cores = end->core_count < begin->core_count
        ? end->core_count
        : begin->core_count;
    unsigned core;

    if (sampler.csv != NULL) {
        fprintf(sampler.csv, "%.2f,%.4f,%.2f,%.1f,%.1f,%llu,%llu,%llu",
                end->wall - sampler.start_wall,
                cpu,
                cores_busy,
                end->rss_bytes / (1024.0 * 1024.0),
                end->peak_rss_bytes / (1024.0 * 1024.0),
                end->threads,
                end->voluntary_switches - begin->voluntary_switches,
                end->involuntary_switches - begin->involuntary_switches);
        for (core = 0; core < cores; ++core) {
            fprintf(sampler.csv, ",%.1f", busy_percent(begin, end, core));
        }
        fputc('\n', sampler.csv);
        fflush(sampler.csv);
    }

    if (sampler.log != NULL) {
        fprintf(sampler.log, "[res %7.2fs] %4.2f cores | RSS %5.1f MB"
                " (peak %5.1f) | core%%",
                end->wall - sampler.start_wall,
                cores_busy,
                end->rss_bytes / (1024.0 * 1024.0),
                end->peak_rss_bytes / (1024.0 * 1024.0));
        for (core = 0; core < cores; ++core) {
            fprintf(sampler.log, " %3.0f", busy_percent(begin, end, core));
        }
        fputs("\n", sampler.log);
        fflush(sampler.log);
    }
}

static void *sampler_main(void *argument)
{
    ResourceSnapshot previous;
    struct timespec next;

    (void)argument;

    resource_snapshot(&previous);
    clock_gettime(CLOCK_MONOTONIC, &next);

    for (;;) {
        int stop;

        pthread_mutex_lock(&sampler.mutex);
        timespec_add_seconds(&next, sampler.interval);
        while (!sampler.stop_requested) {
            if (pthread_cond_timedwait(&sampler.wakeup, &sampler.mutex, &next)
                == ETIMEDOUT) {
                break;
            }
        }
        stop = sampler.stop_requested;
        pthread_mutex_unlock(&sampler.mutex);

        if (stop) {
            break;
        }

        {
            ResourceSnapshot current;

            resource_snapshot(&current);
            sampler_emit(&previous, &current);
            previous = current;
            ++sampler.samples;
        }
    }

    return NULL;
}

int resource_sampler_start(double interval_seconds, FILE *csv, FILE *log)
{
    pthread_condattr_t attributes;

    if (sampler.running || interval_seconds <= 0.0) {
        return -1;
    }

    memset(&sampler, 0, sizeof(sampler));
    sampler.interval = interval_seconds;
    sampler.csv = csv;
    sampler.log = log;
    sampler.start_wall = monotonic_now();

    if (pthread_mutex_init(&sampler.mutex, NULL) != 0) {
        return -1;
    }

    if (pthread_condattr_init(&attributes) != 0) {
        pthread_mutex_destroy(&sampler.mutex);
        return -1;
    }
    pthread_condattr_setclock(&attributes, CLOCK_MONOTONIC);
    if (pthread_cond_init(&sampler.wakeup, &attributes) != 0) {
        pthread_condattr_destroy(&attributes);
        pthread_mutex_destroy(&sampler.mutex);
        return -1;
    }
    pthread_condattr_destroy(&attributes);
    sampler.message_initialised = 1;

    {
        ResourceSnapshot initial;

        resource_snapshot(&initial);
        sampler_write_header(csv, initial.core_count);
    }

    if (pthread_create(&sampler.thread, NULL, sampler_main, NULL) != 0) {
        pthread_cond_destroy(&sampler.wakeup);
        pthread_mutex_destroy(&sampler.mutex);
        sampler.message_initialised = 0;
        return -1;
    }

    sampler.running = 1;
    return 0;
}

void resource_sampler_stop(void)
{
    if (!sampler.running) {
        return;
    }

    pthread_mutex_lock(&sampler.mutex);
    sampler.stop_requested = 1;
    pthread_cond_signal(&sampler.wakeup);
    pthread_mutex_unlock(&sampler.mutex);

    pthread_join(sampler.thread, NULL);

    if (sampler.message_initialised) {
        pthread_cond_destroy(&sampler.wakeup);
        sampler.message_initialised = 0;
    }
    pthread_mutex_destroy(&sampler.mutex);

    if (sampler.csv != NULL) {
        fflush(sampler.csv);
    }
    if (sampler.log != NULL) {
        fflush(sampler.log);
    }

    sampler.running = 0;
}
