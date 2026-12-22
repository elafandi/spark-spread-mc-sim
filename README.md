# Spark Spread Option Pricing Simulation
This repository contains a simple project to price a simulated spark spread option. The goal of this project was threefold: to increase my familiarity with the energy markets; to practice using Monte Carlo simulations; and to brush up on my C++ (the latter is unfulfilled as yet, but I'm going to port it when I get the chance).

## Problem statement
A spark spread option is a financial derivative that gives its holder the right, but not the obligation, to buy a certain amount of electricity at the cost of the gas needed to produce it, plus a fixed strike. The present value of such an option is thus

```math
	V = e^{-rT} \max \lbrace 0, S_P(T) - h S_G(T) - K \rbrace,
```

where $r$ is the risk-free interest rate, $T$ is the maturity, $S_P$ is the price of power, $S_G$ is the price of gas, $h$ is the heat rate of the power plant's generation, and $K$ is the strike price. We seek to find $\mathrm{E}[V]$, which we take to be the fair price of the option.

For both power and gas, we model the log price as a seasonal curve plus an [Ornstein-Uhlenbeck process](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process). Thus for $i \in \lbrace P, G \rbrace$, we have

```math
\begin{align*}
\ln S_i(t) &= f_i(t) + X_i(t), \\
d X_i &= -\theta_i X_i \, dt + \sigma_i \, dW_i, \\
X_i(0) &= 0, \\
\mathrm{E}[S_i(T)] &= F_i,
\end{align*}
```

where $\theta_i$ and $\sigma_i$ are parameters, $W_i$ is the [Wiener process](https://en.wikipedia.org/wiki/Wiener_process), and $F_i$ is a given forward price (which we take as the market-implied expectation). We also assume a correlation $d \langle W_P, W_G \rangle = \rho \, dt$.

## Solving the SDE

To derive a closed-form expression for $X_i(T)$, we first take the differential of $e^{\theta_i t} X_i(t)$ and apply the product rule:

```math
d(e^{\theta_i t} X_i) = \theta_i e^{\theta_i t} X_i \, dt + e^{\theta_i t}(-\theta_i X_i \, dt + \sigma_i \, dW_i) = \sigma_i e^{\theta_i t} \, dW_i.
```

Integrating over time, and using the initial value $X_i(0)=0$, we have

```math
X_i(T) = \sigma_i \int_0^T e^{-\theta_i (T-s)} \, dW_i(s).
```

Thus $X_i$, as an $L^2$ limit of Gaussian sums, is itself Gaussian. The Wiener integral of a deterministic function has mean zero, so $\mathrm{E}[X_i(T)] = 0$. By [Itô isometry](https://en.wikipedia.org/wiki/It%C3%B4_isometry) and the fact that the integrand is deterministic,

```math
v_i := \mathrm{Var}(X_i(T)) = \mathrm{E}[X_i^2(T)] = \sigma_i^2 \int_0^T e^{-2\theta_i(T-s)} \, ds = \sigma_i^2 \frac{1- e^{-2 \theta_i T}}{2 \theta_i}.
```

To find $f_i(T)$, we calculate

```math
F_i = \mathrm{E}[S_i(T)] = \mathrm{E}[\exp(f_i(T) + X_i(T))] = \exp \left(f_i(T) + \frac 12 v_i \right)
```

and therefore $f_i(T) = \ln F_i - \frac 12 v_i$, which implies

```math
S_i(T) = F_i \exp \left( -\frac 12 v_i + X_i(T) \right).
```

## Finding the correlation coefficient

Let $W_G = \rho W_P + \sqrt{1 - \rho^2} W_\perp$ for an independent Wiener process $W_\perp$. Using the bilinear form of the Itô isometry, we have:

```math
\begin{align*}
c := \mathrm{Cov}(X_P(T), X_G(T))
&= \sigma_P \sigma_G \mathrm{E} \left[ \int_0^T e^{-\theta_P(T-s)} \, dW_P(s) \, \int_0^T e^{-\theta_G(T-s)} \rho \, dW_P(s) \right] \\
&= \rho \sigma_P \sigma_G \int_0^T e^{-(\theta_P + \theta_G)(T-s)} \, ds \\
&= \rho \sigma_P \sigma_G \frac{1 - e^{-(\theta_P + \theta_G)T}}{\theta_P + \theta_G} \\
\rho_T := \mathrm{Corr}(X_P(T), X_G(T)) &= \frac{c}{\sqrt{v_P v_G}}
\end{align*}
```

The $W_\perp$ term contributes zero because it is independent of $W_P$.

## Using Margrabe's formula

The model discussed above produces the same joint distribution of terminal prices as a pair of geometric Brownian motions with effective volatilities $\sqrt{v_P/T}$ and $\sqrt{v_G/T}$ and log-correlation $\rho_T$. [Margrabe's formula](https://en.wikipedia.org/wiki/Margrabe%27s_formula) can thus be used to price the spark-spread option when $K = 0$. We define

```math
  w := v_P + v_G - 2c.
```

By Margrabe's formula, the fair price for the spark spread option at time 0 is equal to

```math
  e^{-rT} F_P N(d_1) - e^{-rT} h F_G N(d_2),
```

where $N$ is the cumulative distribution function for a standard normal, and

```math
\begin{align*}
  d_1 &= \frac 1{\sqrt w} \ln \frac{F_P}{h F_G} + \frac 12 \sqrt w, \\
  d_2 &= d_1 - \sqrt w.
\end{align*}
```

## Using Kirk's approximation

When $K$ is nonzero but small relative to $hF_G$, we define

```math
  w_K := v_P + \left( \frac{hF_G}{hF_G + K} \right)^2 v_G - 2 \frac{hF_G}{hF_G + K} c.
```

Then Kirk's approximation implies the fair price for the spark spread option at time 0 is *approximately* equal to

```math
  e^{-rT} F_P N(d_1) - e^{-rT} (hF_G + K) N(d_2),
```

where $N$ is defined as before and

```math
\begin{align*}
  d_1 &= \frac 1{\sqrt{w_K}} \ln \frac{F_P}{h F_G + K} + \frac 12 \sqrt{w_K}, \\
  d_2 &= d_1 - \sqrt{w_K}.
\end{align*}
```

When $K=0$, this formula reduces to the Margrabe case, and the approximation becomes exact.

## Monte Carlo simulation

To simulate Gaussian RVs $X_P \sim \mathcal N(0, v_P)$ and $X_G \sim \mathcal N(0, v_G)$ with $\mathrm{Cov}(X_P,X_G) = c$, we first sample two standard normal variables $Z_1$ and $Z_2$, then calculate

```math
	\begin{bmatrix}
		X_P \\ X_G
	\end{bmatrix}
	=
	\begin{bmatrix}
		\sqrt{v_P} & 0 \\
		c / \sqrt{v_P} & \sqrt{v_G - c^2 / v_P}
	\end{bmatrix}
	\begin{bmatrix}
		Z_1 \\ Z_2
	\end{bmatrix}.
```

We then use $X_P$ and $X_G$ to find $S_P$ and $S_G$, and use those in turn to find the option value $V$. We then do this $n$ times, take the sample mean of $V$, and take the standard error of the sample mean.

## Control variates

To reduce the variance of the sample mean, we can use the [control variates method](https://en.wikipedia.org/wiki/Control_variates) by comparing the sampled variables against correlated variables with a known expectation: in this case, the present value of a zero-strike option,

```math
	C = e^{-rT} \max \lbrace 0, S_P(T) - hS_G(T) \rbrace,
```

whose expectation we can calculate with Margrabe. We define

```math
	\beta = \frac{\mathrm{Cov}(V,C)}{\mathrm{Var}(C)}.
```

The residual value

```math
	V^* = V - \beta (C - \mathrm{E}[C])
```

will have the same expectation as $V$, and will have variance

```math
	\mathrm{Var}(V^*) = \mathrm{Var}(V) (1 - \mathrm{Corr}(V,C)^2).
```

Estimating $\beta$ from the sample variance and covariance introduces a bias of order $1/n$.

## Antithetic variates

We can also reduce the variance of the sample mean via the [antithetic variates method](https://en.wikipedia.org/wiki/Antithetic_variates). Because $X_P$ and $X_G$ are jointly Gaussian with mean zero, $V(X_P,X_G)$ has the same distribution as $V' := V(-X_P,-X_G)$. Thus

```math
	\mathrm{Var} \left( \frac{V + V'}2 \right) = \frac 12 \mathrm{Var}(V) [1 + \mathrm{Corr}(V,V')].
```

When $n$ samples are taken without using antithetic variates, the variance of the sample mean is $\frac 1n \mathrm{Var}(V)$. When $n/2$ pairs of samples are instead taken with antithetic variates, the variance of the sample mean is $\frac 1n \mathrm{Var}(V) [1 + \mathrm{Corr}(V,V')]$.

## Antithetic and control variates

These two types of variates can be stacked as follows: We take $C' := C(-X_P,-X_G)$ and define

```math
	\beta_A = \frac{\mathrm{Cov} \left( \frac{V + V'}2, \frac{C + C'}2 \right)}{\mathrm{Var} \left( \frac{C + C'}2 \right)},
```

then subsequently define

```math
	V_A^* = \frac{V + V'}2 - \beta_A \left( \frac{C + C'}2 - \mathrm{E}[C] \right).
```

Note that to select the optimal $\beta_A$, the antithetic variates technique has to be applied *before* the control variates technique. A previous version of this project erroneously calculated $\beta_A$ experimentally from the stacked vectors $[V, V']$ and $[C, C']$. Under this construction, the "antithetic pairs" $V - \beta_A (C - \mathrm{E}[C])$ and $V' - \beta_A (C' - \mathrm{E}[C'])$ were positively correlated, resulting in a *decrease* of precision compared to using the control variate alone. This mistake has been fixed in the latest version of the code.

## Results

The following sample parameters were used: $T = 1.0$, $r = 0.03$, $h = 10.0$, $F_P = 50.0$, $F_G = 3.0$, $\theta_P = 3.0$, $\sigma_P = 1.0$, $\theta_G = 1.0$, $\sigma_G = 0.5$, $\rho = 0.6$. These parameters are purely arbitrary and not calibrated to any real-world figures.

400,000 trials were run in each Monte Carlo simulation. When antithetic variates were used in a simulation, the observed correlation between $V$ and $V'$ is noted. Experiments 1 and 2 use a single generator seeded with 2026. The results from both the Python and C++ implementations are given; they differ in their last digits due to using different pseudorandom generators.

### Experiment 1: $K = 0$

The first experiment was taken with $K=0$, which has a precise solution via Margrabe's formula: $E[V] = 19.8605$.

| Variate used (Python) | Price | Standard error | Correlation between antithetic pairs |
| --- | --- | --- | --- |
| None | 19.8230 | 0.0267 | n/a |
| Antithetic | 19.8678 | 0.0132 | -0.7585 |
| Control | 19.8605 | 0.0000 | n/a |

| Variate used (C++) | Price | Standard error | Correlation between antithetic pairs |
| --- | --- | --- | --- |
| None | 19.8354 | 0.0266 | n/a |
| Antithetic | 19.8618 | 0.0131 | -0.7595 |
| Control | 19.8605 | 0.0000 | n/a |

Both the unmodified and antithetic simulations produce results within two standard errors of the true value. The control variate was used to test the accuracy of the implementation: $C=V$ when $K=0$, so zero variance is expected.

### Experiment 2: $K = 5$

The second experiment was taken with $K=5$, which has an approximate solution via Kirk's formula: $E[V] \approx 15.6456$.

| Variate(s) used (Python) | Price | Standard error | Correlation between antithetic pairs |
| --- | --- | --- | --- |
| None | 15.6563 | 0.0256 | n/a |
| Antithetic | 15.6745 | 0.0144 | -0.6871 |
| Control | 15.6485 | 0.0021 | n/a |
| Antithetic and control | 15.6488 | 0.0019 | -0.6891 |

| Variate(s) used (C++) | Price | Standard error | Correlation between antithetic pairs |
| --- | --- | --- | --- |
| None | 15.6623 | 0.0256 | n/a |
| Antithetic | 15.6375 | 0.0142 | -0.6921 |
| Control | 15.6487 | 0.0021 | n/a |
| Antithetic and control | 15.6494 | 0.0019 | -0.6863 |

We note that taking control variates results in a much more dramatic drop in standard error compared to taking antithetic variates; and that taking antithetic variates still results in a modest decrease in standard error when control variates are already used.

All of these implementations produce results within two standard errors of the Kirk approximation; however, the Python trial with the antithetic variate and the C++ trial with both variates sit right on this boundary, and all four estimates using the control variate are above Kirk by 0.003 to 0.004. Since the trials are independent, this suggests an error in the Kirk approximation.

### Experiment 3: Consistency with multiple seeds

$K$ is set to zero again for the third trial, which runs simulations for 1000 different random seeds both with and without antithetic variates. The expected proportion of trials within 1.96 standard errors from the true value was 95% ± 0.7%.

| Variate used | Python trials inside 1.96 SE from true value | C++ trials inside 1.96 SE from true value |
| --- | --- | --- |
| None | 0.950 | 0.947 |
| Antithetic | 0.948 | 0.953 |

## Future expansions

Some directions I want to take to expand this project, listed in order of priority:
* I want to sweep over several values of $K$ to measure Kirk's approximation error as $K$ grows relative to $hF_G$.
* I could parallelize the Monte Carlo simulation, assigning child processes to run their own trials and combining their results in the parent process.
* It could be interesting to cross-check these results with a finite element analysis of the PDEs, comparing the two approaches on accuracy and cost.
* I could find the delta and vega of this option (the value's sensitivity to the forward prices and volatility parameters).
