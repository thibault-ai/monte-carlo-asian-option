#include "monte_carlo.hpp"
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace mc {

// ── Internal helpers ──────────────────────────────────────────────────────────

// Simulate one arithmetic-average path and return the payoff
// Z is a pre-drawn vector of N(0,1) increments of size M = T/dt
static inline double arithmetic_payoff(const Params& p,
                                       const std::vector<double>& Z) {
    const int    M   = static_cast<int>(std::round(p.T / p.dt));
    const double mu  = (p.r - 0.5 * p.sigma * p.sigma) * p.dt;
    const double vol = p.sigma * std::sqrt(p.dt);

    double S   = p.S0;
    double sum = 0.0;
    for (int i = 0; i < M; ++i) {
        S   *= std::exp(mu + vol * Z[i]);
        sum += S;
    }
    double avg = sum / M;
    return std::max(avg - p.K, 0.0);
}

// Same path but using -Z (antithetic counterpart)
static inline double arithmetic_payoff_anti(const Params& p,
                                            const std::vector<double>& Z) {
    const int    M   = static_cast<int>(std::round(p.T / p.dt));
    const double mu  = (p.r - 0.5 * p.sigma * p.sigma) * p.dt;
    const double vol = p.sigma * std::sqrt(p.dt);

    double S   = p.S0;
    double sum = 0.0;
    for (int i = 0; i < M; ++i) {
        S   *= std::exp(mu - vol * Z[i]);   // note: -Z[i]
        sum += S;
    }
    double avg = sum / M;
    return std::max(avg - p.K, 0.0);
}

// Geometric payoff for same Z (used in control variate)
// log(geo_avg) = (1/M) * sum log(S_t) = log(S0) + mu_log * T + sigma * (1/M)*sum(W_t_i)
// We accumulate log(S) along the path for efficiency.
static inline double geometric_payoff(const Params& p,
                                      const std::vector<double>& Z) {
    const int    M   = static_cast<int>(std::round(p.T / p.dt));
    const double mu  = (p.r - 0.5 * p.sigma * p.sigma) * p.dt;
    const double vol = p.sigma * std::sqrt(p.dt);

    double logS    = std::log(p.S0);
    double sum_log = 0.0;
    for (int i = 0; i < M; ++i) {
        logS    += mu + vol * Z[i];
        sum_log += logS;
    }
    double geo_avg = std::exp(sum_log / M);
    return std::max(geo_avg - p.K, 0.0);
}

// ── Exact price of geometric Asian call ───────────────────────────────────────
// Closed-form: E[e^{-rT} (geo_avg - K)^+]
// Using: log(geo_avg) ~ N(m, v^2) with
//   m  = log(S0) + (r - sigma^2/2) * T/2
//   v^2= sigma^2 * T / 3
double geometric_asian_price(const Params& p) {
    //const int M  = static_cast<int>(std::round(p.T / p.dt));
    // Adjust drift for discrete averaging
    const double m  = std::log(p.S0)
                    + (p.r - 0.5 * p.sigma * p.sigma) * p.T / 2.0;
                    //+ (p.r - 0.5 * p.sigma * p.sigma) * p.T * (M + 1.0) / (2.0 * M);
    const double v2 = p.sigma * p.sigma * p.T / 3.0; 
                    //* (M + 1.0) * (2.0 * M + 1.0)/ (6.0 * M * M);
    const double v  = std::sqrt(v2);

    // Black-Scholes-like formula for log-normal
    auto norm_cdf = [](double x) -> double {
        return 0.5 * std::erfc(-x / std::sqrt(2.0));
    };

    const double d1 = (m - std::log(p.K) + v2) / v;
    const double d2 = d1 - v;

    return std::exp(-p.r * p.T) *
           (std::exp(m + 0.5 * v2) * norm_cdf(d1) - p.K * norm_cdf(d2));
}

// ── Summary statistics helper ─────────────────────────────────────────────────
static Result summarise(const std::vector<double>& payoffs, double discount,
                        const std::vector<double>& arith = std::vector<double>(),
                        const std::vector<double>& geom = std::vector<double>()) {
    const long   n    = static_cast<long>(payoffs.size());
    const double mean = std::accumulate(payoffs.begin(), payoffs.end(), 0.0) / n;

    double var = 0.0;
    for (double x : payoffs) {
        double d = x - mean;
        var += d * d;
    }
    var /= (n - 1);

    const double std_err   = std::sqrt(var / n);
    const double half_width = 1.96 * std_err;

    return {discount * mean, discount * half_width, discount * discount * var, arith, geom};
}

// ── 1. Naive Monte Carlo ──────────────────────────────────────────────────────
Result naive_mc(const Params& p) {
    const int M = static_cast<int>(std::round(p.T / p.dt));
    std::mt19937_64           rng(p.seed);
    std::normal_distribution<> norm(0.0, 1.0);

    std::vector<double> Z(M), payoffs(p.n);
    for (long i = 0; i < p.n; ++i) {
        for (int j = 0; j < M; ++j) Z[j] = norm(rng);
        payoffs[i] = arithmetic_payoff(p, Z);
    }

    return summarise(payoffs, std::exp(-p.r * p.T));
}

// ── 2. Antithetic variates ────────────────────────────────────────────────────
// Each pair (Z, -Z) gives estimator Y = (f(Z) + f(-Z)) / 2
// Requires n/2 draws; we store n antithetic estimates.
Result antithetic_mc(const Params& p) {
    if (p.n % 2 != 0)
        throw std::invalid_argument("n must be even for antithetic variates");

    const int M = static_cast<int>(std::round(p.T / p.dt));
    std::mt19937_64           rng(p.seed);
    std::normal_distribution<> norm(0.0, 1.0);

    std::vector<double> Z(M), estimates(p.n / 2);
    for (long i = 0; i < p.n / 2; ++i) {
        for (int j = 0; j < M; ++j) Z[j] = norm(rng);
        double f1 = arithmetic_payoff(p, Z);
        double f2 = arithmetic_payoff_anti(p, Z);
        estimates[i] = 0.5 * (f1 + f2);
    }

    return summarise(estimates, std::exp(-p.r * p.T));
}

// ── 3. Control variate ───────────────────────────────────────────────────────
// Y_cv = f_arith - c* (f_geo - E[f_geo])
// Optimal c* = Cov(f_arith, f_geo) / Var(f_geo)
// We estimate c* from the same sample (two-pass, unbiased enough for n=1e5).
Result control_variate_mc(const Params& p) {
    const int M = static_cast<int>(std::round(p.T / p.dt));
    std::mt19937_64           rng(p.seed);
    std::normal_distribution<> norm(0.0, 1.0);

    const double mu_geo = geometric_asian_price(p) * std::exp(p.r * p.T); // undiscounted

    // First pass: collect raw payoffs
    std::vector<double> Z(M);
    std::vector<double> fa(p.n), fg(p.n);
    for (long i = 0; i < p.n; ++i) {
        for (int j = 0; j < M; ++j) Z[j] = norm(rng);
        fa[i] = arithmetic_payoff(p, Z);
        fg[i] = geometric_payoff(p, Z);
    }

    // Estimate optimal c*
    const double mean_a = std::accumulate(fa.begin(), fa.end(), 0.0) / p.n;
    const double mean_g = std::accumulate(fg.begin(), fg.end(), 0.0) / p.n;

    double cov = 0.0, var_g = 0.0;
    for (long i = 0; i < p.n; ++i) {
        cov   += (fa[i] - mean_a) * (fg[i] - mean_g);
        var_g += (fg[i] - mean_g) * (fg[i] - mean_g);
    }
    cov   /= (p.n - 1);
    var_g /= (p.n - 1);
    const double c_star = (var_g > 1e-15) ? cov / var_g : 0.0;

    // Controlled estimator
    std::vector<double> cv_estimates(p.n);
    for (long i = 0; i < p.n; ++i) {
        cv_estimates[i] = fa[i] - c_star * (fg[i] - mu_geo);
    }

    return summarise(cv_estimates, std::exp(-p.r * p.T), fa, fg);
}

} // namespace mc
