import numpy as np
from scipy.stats import norm

# Parameters (illustrative, not calibrated to anything real)
T = 1.0                         # expiry time for options and forwards
r = 0.03                        # risk-free interest rate
h = 10.0                        # heat rate (MMBtu/MWh)
F_P, F_G = 50.0, 3.0            # forward price for power ($/MWh) and gas ($/MMBtu)
theta_P, sigma_P = 3.0, 1.0     # OU reversion speed and volatility for power
theta_G, sigma_G = 1.0, 0.5     # OU reversion speed and volatility for gas
rho = 0.6                       # correlation of Brownian motions

# Variances and covariance of OU processes X_i(T)
def var_OU(theta, sigma, T):
    return sigma ** 2 * (1 - np.exp(-2 * theta * T)) / (2 * theta)
v_P = var_OU(theta_P, sigma_P, T)
v_G = var_OU(theta_G, sigma_G, T)
c = rho * sigma_P * sigma_G * (1 - np.exp(-(theta_P + theta_G) * T)) / (theta_P + theta_G)

# Margrabe's formula (closed-form for K=0)
def margrabe(T, r, h, F_P, F_G, v_P, v_G, c):
    sqrt_w = np.sqrt(v_P + v_G - 2*c)
    d_1 = 1 / sqrt_w * np.log(F_P / (h * F_G)) + sqrt_w / 2
    d_2 = d_1 - sqrt_w
    return np.exp(-r*T) * (F_P * norm.cdf(d_1) - h * F_G * norm.cdf(d_2))

# Kirk's approximation (for K > 0)
def kirk(T, r, h, F_P, F_G, v_P, v_G, c, K):
    B = h * F_G + K
    q = h * F_G / B
    sqrt_w = np.sqrt(v_P + q ** 2 * v_G - 2 * q * c)
    d_1 = 1 / sqrt_w * np.log(F_P / B) + sqrt_w / 2
    d_2 = d_1 - sqrt_w
    return np.exp(-r*T) * (F_P * norm.cdf(d_1) - B * norm.cdf(d_2))

# Monte Carlo simulation
def monte_carlo(n, K, rng, antithetic=False, control=False, print_corr=True):
    m = n//2 if antithetic else n
    Z = rng.standard_normal((m,2))
    X = Z @ np.linalg.cholesky(np.array([[v_P, c], [c, v_G]])).T
    if antithetic:
        X = np.vstack([X, -X])
    S_P = F_P * np.exp(-1/2 * v_P + X[:,0])
    S_G = F_G * np.exp(-1/2 * v_G + X[:,1])
    
    discount = np.exp(-r*T)
    V = discount * np.maximum(S_P - h * S_G - K, 0)
    if control:
        C = discount * np.maximum(S_P - h * S_G, 0)
        if antithetic:
            if print_corr:
                print("Correlation between V and V':", np.corrcoef(V[:m], V[m:])[0,1])
            V = (V[:m] + V[m:]) / 2
            C = (C[:m] + C[m:]) / 2
        beta = np.cov(V, C)[0,1] / np.var(C, ddof=1)
        V = V - beta * (C - margrabe(T,r,h,F_P,F_G,v_P,v_G,c))
    elif antithetic:
        if print_corr:
            print("Correlation between V and V':", np.corrcoef(V[:m], V[m:])[0,1])
        V = (V[:m] + V[m:]) / 2
    return V.mean(), V.std(ddof=1) / np.sqrt(m)

if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    print(f"Corr(X_P(T),X_G(T)) = {c / np.sqrt(v_P * v_G):.4f}")
    print()
    print("Experiment 1: K=0")
    margrabe_result = margrabe(T,r,h,F_P,F_G,v_P,v_G,c)
    print("Margrabe:", margrabe_result)
    for kw in [dict(), dict(antithetic=True), dict(control=True)]:
        p, se = monte_carlo(400_000, 0, rng, **kw)
        print(kw, f"price={p:.4f}  se={se:.4f}")
    print()
    
    K = 5.0
    print(f"Experiment 2: K={K}")
    print("Kirk:", kirk(T,r,h,F_P,F_G,v_P,v_G,c,K))
    for kw in [dict(), dict(antithetic=True), dict(control=True),
            dict(antithetic=True,control=True)]:
        p, se = monte_carlo(400_000, K, rng, **kw)
        print(kw, f"price={p:.4f}  se={se:.4f}")
    print()
    
    print("Experiment 3: Multi-seed for K=0")
    total_seeds = 1000
    seeds_inside_normal = 0
    seeds_inside_antithetic = 0
    for s in range(total_seeds):
        rng = np.random.default_rng(s)
        p, se = monte_carlo(400_000, 0, rng)
        if abs(p - margrabe_result) < 1.96 * se:
            seeds_inside_normal += 1
        p, se = monte_carlo(400_000, 0, rng, antithetic=True, print_corr=False)
        if abs(p - margrabe_result) < 1.96 * se:
            seeds_inside_antithetic += 1
    print("Proportion of normal trials inside 1.96 SE from true value:", seeds_inside_normal / total_seeds)
    print("Proportion of antithetic trials inside 1.96 SE from true value:", seeds_inside_antithetic / total_seeds)
    print()