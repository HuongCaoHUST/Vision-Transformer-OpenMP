#ifndef TRAINING_PROGRESS_HPP
#define TRAINING_PROGRESS_HPP

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include <unistd.h>

#include <indicators/indicators.hpp>

/*
 * Thin wrapper around indicators::ProgressBar used by the training programs.
 *
 * The bar is drawn on stderr so regular logs on stdout stay machine-readable.
 * By default it is enabled only when stderr is a terminal; set PROGRESS_BAR=1
 * (or on) to force it and PROGRESS_BAR=0 (or off) to disable it.
 */
class TrainingProgressBar {
public:
    static bool enabled_from_env()
    {
        const char *env = std::getenv("PROGRESS_BAR");
        if (env != nullptr && env[0] != '\0') {
            if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0
                || std::strcmp(env, "false") == 0) {
                return false;
            }
            if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0
                || std::strcmp(env, "true") == 0) {
                return true;
            }
        }
        return isatty(STDERR_FILENO) != 0;
    }

    TrainingProgressBar(bool enabled, const std::string &prefix, size_t total)
        : total_(total)
    {
        if (!enabled || total == 0) {
            return;
        }

        bar_ = std::make_unique<indicators::ProgressBar>(
            indicators::option::BarWidth{40},
            indicators::option::PrefixText{prefix},
            indicators::option::Start{"["},
            indicators::option::Fill{"="},
            indicators::option::Lead{">"},
            indicators::option::Remainder{" "},
            indicators::option::End{"]"},
            indicators::option::ForegroundColor{indicators::Color::green},
            indicators::option::ShowPercentage{true},
            indicators::option::ShowElapsedTime{true},
            indicators::option::ShowRemainingTime{true},
            indicators::option::MaxProgress{total},
            indicators::option::Stream{std::cerr});
    }

    ~TrainingProgressBar()
    {
        if (bar_ && !bar_->is_completed()) {
            std::cerr << '\n';
        }
    }

    TrainingProgressBar(const TrainingProgressBar &) = delete;
    TrainingProgressBar &operator=(const TrainingProgressBar &) = delete;

    bool active() const
    {
        return bar_ != nullptr;
    }

    void update(size_t completed, const std::string &postfix)
    {
        if (!bar_) {
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        if (completed < total_
            && (now - last_draw_) < std::chrono::milliseconds(100)) {
            return;
        }
        last_draw_ = now;

        bar_->set_option(indicators::option::PostfixText{postfix});
        bar_->set_progress(completed);
    }

    void update(size_t completed)
    {
        update(completed, std::string());
    }

private:
    std::unique_ptr<indicators::ProgressBar> bar_;
    size_t total_ = 0;
    std::chrono::steady_clock::time_point last_draw_ =
        std::chrono::steady_clock::time_point();
};

#endif
