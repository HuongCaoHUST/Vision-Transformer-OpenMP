#ifndef OPTIMIZER_HPP
#define OPTIMIZER_HPP

#include <cstdlib>

/*
 * Optimizer hyperparameters shared by all backends.  Read from environment:
 *
 *   MOMENTUM     (default 0.9)
 *   WEIGHT_DECAY (default 5e-4)
 *   WARMUP       (default 5 epochs)
 *
 * The update rule (SGD with momentum + L2 weight decay) is:
 *   v = momentum * v + (grad + weight_decay * param)
 *   param -= lr * v
 */
struct OptimizerConfig {
    float momentum;
    float weight_decay;
    int warmup_epochs;
};

inline OptimizerConfig optimizer_config_from_env(void)
{
    OptimizerConfig cfg;
    const char *env;

    cfg.momentum = 0.9f;
    cfg.weight_decay = 5e-4f;
    cfg.warmup_epochs = 5;

    env = std::getenv("MOMENTUM");
    if (env != nullptr && env[0] != '\0') {
        cfg.momentum = std::strtof(env, nullptr);
    }
    env = std::getenv("WEIGHT_DECAY");
    if (env != nullptr && env[0] != '\0') {
        cfg.weight_decay = std::strtof(env, nullptr);
    }
    env = std::getenv("WARMUP");
    if (env != nullptr && env[0] != '\0') {
        cfg.warmup_epochs = (int)std::strtol(env, nullptr, 10);
        if (cfg.warmup_epochs < 0) {
            cfg.warmup_epochs = 0;
        }
    }
    return cfg;
}

#endif /* OPTIMIZER_HPP */
