#pragma once
#include <vector>
#include <tuple>
#include <cstdint>

namespace mc {

// ── Parameters ────────────────────────────────────────────────────────────────
struct Params {
    double S0    = 1.0;
    double r     = 0.01;
    double sigma = 0.2;
    double T     = 1.0;
    double dt    = 0.01;    // time step
    long   n     = 100000;  // number of paths
    double K     = 1.0;     // strike
    uint64_t seed = 42;
};

// ── Result: estimate + 95% confidence half-width ──────────────────────────────
struct Result {
    double estimate;
    double half_width;   // 1.96 * std_err
    double variance;     // sample variance of the estimator
    std::vector<double> arithmetic_payoffs;  // raw payoffs for plotting
    std::vector<double> geometric_payoffs;   // raw payoffs for plotting
};

// ── 1. Naive Monte Carlo ──────────────────────────────────────────────────────
Result naive_mc(const Params& p);

// ── 2. Antithetic variates ────────────────────────────────────────────────────
Result antithetic_mc(const Params& p);

// ── 3. Control variate (geometric Asian) ─────────────────────────────────────
Result control_variate_mc(const Params& p);

// ── Utility: exact price of geometric Asian call ──────────────────────────────
double geometric_asian_price(const Params& p);

} // namespace mc
