#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <random>
#include <iomanip>
#include <format>

const double T = 1.0;                         // expiry time for options and forwards
const double r = 0.03;                        // risk-free interest rate
const double h = 10.0;                        // heat rate (MMBtu/MWh)
const double F_P = 50.0, F_G = 3.0;           // forward price for power ($/MWh) and gas ($/MMBtu)
const double theta_P = 3.0, sigma_P = 1.0;    // OU reversion speed and volatility for power
const double theta_G = 1.0, sigma_G = 0.5;    // OU reversion speed and volatility for gas
const double rho = 0.6;                       // correlation of Brownian motions

// Variances and covariance of OU processes X_i(T) (computed at runtime)
double v_P;
double v_G;
double c_PG;

// Elements of the correlation matrix for X_i(T) (computed at runtime)
double L_11;
double L_21;
double L_22;

// Discount factor for time difference (computed at runtime)
double discount;

double var_OU(double theta, double sigma, double T) {
    return sigma * sigma * (1 - std::exp(-2 * theta * T)) / (2 * theta);
}

// Standard normal CDF (needed for Margrabe and Kirk)
double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

// Margrabe's formula (closed-form for K=0)
double margrabe(double T, double r, double h, double F_P, double F_G,
                double v_P, double v_G, double c) {
    double sqrt_w = std::sqrt(v_P + v_G - 2*c);
    double d_1 = 1 / sqrt_w * std::log(F_P / (h * F_G)) + sqrt_w / 2;
    double d_2 = d_1 - sqrt_w;
    return std::exp(-r*T) * (F_P * norm_cdf(d_1) - h * F_G * norm_cdf(d_2));
}

// Kirk's approximation (for K > 0)
double kirk(double T, double r, double h, double F_P, double F_G,
                double v_P, double v_G, double c, double K) {
    double B = h * F_G + K;
    double q = h * F_G / B;
    double sqrt_w = std::sqrt(v_P + q * q * v_G - 2 * q * c);
    double d_1 = 1 / sqrt_w * std::log(F_P / B) + sqrt_w / 2;
    double d_2 = d_1 - sqrt_w;
    return std::exp(-r*T) * (F_P * norm_cdf(d_1) - B * norm_cdf(d_2));
}

// Useful for finding mean + variance + covariance in C++.
// Implements the online algorithms detailed at
// https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Online
struct RunningCovariance {
    std::size_t n = 0;
    double mean_x = 0.0, mean_y = 0.0;
    double M2_x = 0.0, M2_y = 0.0;  // sum of squares of differences from mean
    double C_xy = 0.0;  // co-moment

    void add(double x, double y) {
        n++;
        double dx = x - mean_x;
        mean_x += dx / n;
        M2_x += dx * (x - mean_x);
        double dy = y - mean_y;
        mean_y += dy / n;
        M2_y += dy * (y - mean_y);
        C_xy += dx * (y - mean_y);
    }
    double var_x() const { return M2_x / (n-1); }
    double var_y() const { return M2_y / (n-1); }
    double cov() const { return C_xy / (n-1); }
    double corr() const { return C_xy / std::sqrt(M2_x * M2_y); }
};

struct MonteCarloResult {
    double price;
    double se;
    double antithetic_corr;
};

struct Payoffs { double V, C; };

Payoffs payoffs(double Z_1, double Z_2, double K) {
    double X_P = L_11 * Z_1;
    double X_G = L_21 * Z_1 + L_22 * Z_2;
    double S_P = F_P * std::exp(-0.5 * v_P + X_P);
    double S_G = F_G * std::exp(-0.5 * v_G + X_G);
    return {discount * std::max(S_P - h * S_G - K, 0.0),
            discount * std::max(S_P - h * S_G, 0.0)};
}

MonteCarloResult monte_carlo(int n, double K, std::mt19937& rng, bool antithetic, bool control) {
    int m = antithetic ? n/2 : n;
    std::normal_distribution<double> dist(0, 1);
    RunningCovariance stats{};
    RunningCovariance anti_stats{};
    double margrabe_result = margrabe(T, r, h, F_P, F_G, v_P, v_G, c_PG);
    double Z_1, Z_2, beta, price, se, antithetic_corr;

    for (int i = 0; i < m; i++) {
        Z_1 = dist(rng);
        Z_2 = dist(rng);
        Payoffs p1 = payoffs(Z_1, Z_2, K);
        if (antithetic) {
            Payoffs p2 = payoffs(-Z_1, -Z_2, K);
            stats.add(0.5 * (p1.V + p2.V), 0.5 * (p1.C + p2.C));
            anti_stats.add(p1.V, p2.V);
        } else {
            stats.add(p1.V, p1.C);
        }
    }
    antithetic_corr = antithetic ? anti_stats.corr() : -1;
    if (control) {
        beta = stats.cov() / stats.var_y();
        price = stats.mean_x - beta * (stats.mean_y - margrabe_result);
        se = std::sqrt(std::max(stats.var_x() - beta * stats.cov(), 0.0) / stats.n);
    } else {
        price = stats.mean_x;
        se = std::sqrt(std::max(stats.var_x(), 0.0) / stats.n);
    }
    return MonteCarloResult{price, se, antithetic_corr};
}

int main() {
    v_P = var_OU(theta_P, sigma_P, T);
    v_G = var_OU(theta_G, sigma_G, T);
    c_PG = rho * sigma_P * sigma_G * (1 - std::exp(-(theta_P + theta_G) * T)) / (theta_P + theta_G);
    L_11 = std::sqrt(v_P);
    L_21 = c_PG / L_11;
    L_22 = std::sqrt(v_G - c_PG*c_PG/v_P);
    discount = std::exp(-r*T);

    int n = 400000;
    double K = 5.0;

    MonteCarloResult mc_res;

    std::mt19937 rng(2026);
    std::cout << std::setprecision(6);
    std::cout << "Corr(X_P(T),X_G(T)) = " << c_PG / std::sqrt(v_P * v_G) << std::endl;
    std::cout << std::endl;

    std::cout << "Experiment 1: K=0" << std::endl;
    double margrabe_result = margrabe(T, r, h, F_P, F_G, v_P, v_G, c_PG);
    std::cout << "Margrabe: " << margrabe_result << std::endl;
    mc_res = monte_carlo(n, 0.0, rng, false, false);
    std::cout << "No variates: price=" << mc_res.price << "  se=" << mc_res.se << std::endl;
    mc_res = monte_carlo(n, 0.0, rng, true, false);
    std::cout << "Antithetic: price=" << mc_res.price << "  se=" << mc_res.se
        << "  antithetic_corr=" << mc_res.antithetic_corr << std::endl;
    mc_res = monte_carlo(n, 0.0, rng, false, true);
    std::cout << "Control: price=" << mc_res.price << "  se=" << mc_res.se << std::endl;
    std::cout << std::endl;

    std::cout << "Experiment 2: K=" << K << std::endl;
    double kirk_result = kirk(T, r, h, F_P, F_G, v_P, v_G, c_PG, K);
    std::cout << "Kirk: " << kirk_result << std::endl;
    mc_res = monte_carlo(n, K, rng, false, false);
    std::cout << "No variates: price=" << mc_res.price << "  se=" << mc_res.se << std::endl;
    mc_res = monte_carlo(n, K, rng, true, false);
    std::cout << "Antithetic: price=" << mc_res.price << "  se=" << mc_res.se
        << "  antithetic_corr=" << mc_res.antithetic_corr << std::endl;
    mc_res = monte_carlo(n, K, rng, false, true);
    std::cout << "Control: price=" << mc_res.price << "  se=" << mc_res.se << std::endl;
    mc_res = monte_carlo(n, K, rng, true, true);
    std::cout << "Antithetic and control: price=" << mc_res.price << "  se=" << mc_res.se
        << "  antithetic_corr=" << mc_res.antithetic_corr << std::endl;
    std::cout << std::endl;

    std::cout << "Experiment 3: Multi-seed for K=0" << std::endl;
    double total_seeds = 1000;  // a double so the ratio will compute as a decimal
    int seeds_inside_normal = 0;
    int seeds_inside_antithetic = 0;
    for (int i=0; i < total_seeds; i++) {
        std::mt19937 rng(i);
        mc_res = monte_carlo(n, 0.0, rng, false, false);
        if (std::abs(mc_res.price - margrabe_result) < 1.96 * mc_res.se) {
            seeds_inside_normal++;
        }
        mc_res = monte_carlo(n, 0.0, rng, true, false);
        if (std::abs(mc_res.price - margrabe_result) < 1.96 * mc_res.se) {
            seeds_inside_antithetic++;
        }
    }
    std::cout << "Proportion of normal trials inside 1.96 SE from true value: " << seeds_inside_normal / total_seeds << std::endl;
    std::cout << "Proportion of antithetic trials inside 1.96 SE from true value: " << seeds_inside_antithetic / total_seeds << std::endl;
    std::cout << std::endl;
}