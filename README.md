# Monte-Carlo Exotic Option Pricer & Heston Stochastic Volatility

A modular, vectorized Python pricing engine for European, Asian, and Barrier options under the **Black-Scholes** and **Heston** stochastic volatility models. Built with `numpy`, `scipy`, and `matplotlib`, the library integrates variance reduction techniques, semi-analytical benchmarks, implied volatility inversion, and Monte-Carlo Greeks.

---

## 1. Mathematical Framework

### Risk-Neutral Dynamics

Under a risk-neutral probability measure $`\mathbb{Q}`$ with constant risk-free rate $`r`$ and continuous dividend yield $`q`$:

**Black-Scholes Model (exact log-normal discretization):**

```math
dS_t = S_t\big((r - q)\,dt + \sigma\,dW_t\big), \qquad S_{t_{n+1}} = S_{t_n}\exp\left(\left(r - q - \frac{1}{2}\sigma^2\right)h + \sigma\sqrt{h}\,Z_{n+1}\right).
```

**Heston Stochastic Volatility Model:**

```math
\begin{cases}
dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dB_t, \\
dS_t = S_t\big((r - q)\,dt + \sqrt{v_t}\,dW_t\big),
\end{cases}
\qquad d\langle W, B \rangle_t = \rho\,dt,
```

where $`\kappa > 0`$ is the mean-reversion speed, $`\theta > 0`$ the long-term variance, $`\xi \ge 0`$ the volatility of variance, and $`\rho \in [-1, 1]`$ the spot-variance correlation. The variance process is strictly positive almost surely under the Feller condition $`2\kappa\theta \ge \xi^2`$ and is discretized via **full-truncation** ($`v_t^+ = \max(v_t, 0)`$) or **reflection** ($`\vert{}v_t\vert{}`$) log-Euler schemes. European vanilla benchmark prices are computed semi-analytically via Fourier inversion of the affine log-spot characteristic function $`\Phi_T(z) = \mathbb{E}[e^{iz\ln S_T}]`$.

### Payoff Functionals

On a uniform monitoring grid $`\pi = \{0 = t_0 < t_1 < \dots < t_N = T\}`$ with $`g(x) = (x - K)^+`$ (call) or $`(K - x)^+`$ (put):

* **European:** $`\xi_{\mathrm{eur}} = g(S_T)`$.
* **Asian (fixed strike):** $`\xi_{\mathrm{asian}} = g(\bar{A}_N)`$ (arithmetic) or $`g(\bar{G}_N)`$ (geometric).
* **Barrier (discrete monitoring):** e.g. Down-and-Out $`\xi_{\mathrm{DAO}} = g(S_T)\,\mathbf{1}_{\{\min_{0 \le n \le N} S_{t_n} > B\}}`$, as well as Up-and-Out, Down-and-In, and Up-and-In.

### Variance Reduction & Sensitivities

* **Variance Reduction:** Antithetic Variates, Control Variates with optimal empirical weight $`\hat{\lambda}_M = -\mathrm{Cov}_M(X, Y)/\mathrm{Var}_M(Y)`$ (using martingale or analytical Black-Scholes benchmarks), and Randomized Quasi-Monte-Carlo via scrambled Sobol sequences (`scipy.stats.qmc.Sobol`).
* **Greeks ($`\Delta, \Gamma, \mathcal{V}`$):** Central Finite Differences with Common Random Numbers (CRN) for all models and payoffs, plus unbiased **Pathwise** and **Likelihood Ratio Method (LRM)** estimators for Black-Scholes vanillas.

---

## 2. Key Numerical Results

All experiments and benchmark tables are reproducible via [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

### Convergence & Variance Reduction
Comparison of standard error decay across $`M \in [2^{10}, 2^{16}]`$ paths for Standard MC, Antithetic Variates, Control Variates, and Randomized Sobol QMC.

![Monte-Carlo Convergence and Variance Reduction](images/convergence_variance_reduction.png)

### Heston Implied Volatility Skew & Smile
Implied volatility $`\Sigma_0(T, K)`$ inverted from OTM Heston prices (Newton-Raphson with Brent fallback) across correlation $`\rho`$ (skew) and vol-of-vol $`\xi`$ (curvature), validated against Monte-Carlo estimates.

![Heston Implied Volatility Skew and Smile](images/heston_implied_volatility_skew.png)

### Model Risk on Barrier Options (Heston vs. ATM-Matched Black-Scholes)
Price comparison for a Down-and-Out Call ($`S_0 = K = 100`$, $`T = 1`$) where Black-Scholes is calibrated to the exact Heston ATM implied volatility $`\sigma_{\mathrm{ATM}} = \Sigma_0^{\mathrm{he}}(T, S_0)`$. Even when both models agree on the ATM vanilla option, negative spot-variance correlation ($`\rho < 0`$) increases the probability of hitting the lower barrier and induces a material pricing spread.

![Down-and-Out Call: Heston vs Black-Scholes](images/barrier_bs_vs_heston.png)

---

## 3. Repository Structure

```text
monte-carlo-exotic-pricer/
├── README.md
├── requirements.txt
├── src/
│   ├── black_scholes.py   # Analytical BS prices, Greeks, and implied volatility solver
│   ├── models.py          # Vectorized BS & Heston simulators + Heston Fourier pricer
│   ├── payoffs.py         # Vectorized European, Asian, and Barrier payoff functionals
│   ├── pricer.py          # Monte-Carlo engine (Standard, Antithetic, Control Variate, Sobol QMC)
│   └── greeks.py          # CRN Finite Differences, Pathwise, and Likelihood Ratio Greeks
├── tests/                 # Automated unit tests (pytest)
├── notebooks/
│   └── analysis.ipynb     # Reproducible numerical experiments and benchmarks
└── images/                # Exported figures displayed in this README
```

---

## 4. Installation & Usage

```bash
git clone [https://github.com/d-roizman/monte-carlo-exotic-pricer.git](https://github.com/d-roizman/monte-carlo-exotic-pricer.git)
cd monte-carlo-exotic-pricer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Test Suite

```bash
pytest -v
```

### Quick Example

```python
from src.models import HestonParams
from src.pricer import price_heston
from src.greeks import greeks_heston

params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.7)

res = price_heston(
    S0=100.0, K=100.0, T=1.0, r=0.03, params=params,
    n_paths=100_000, n_steps=100,
    option_kind="barrier", barrier=85.0, barrier_type="down-and-out",
    method="control_variate", seed=42,
)
print(f"Price: {res.price:.4f} +/- {1.96 * res.std_error:.4f} (95% CI)")

greeks = greeks_heston(
    S0=100.0, K=100.0, T=1.0, r=0.03, params=params,
    n_paths=60_000, n_steps=80,
    option_kind="barrier", barrier=85.0, barrier_type="down-and-out",
    seed=42,
)
print({k: round(v.value, 5) for k, v in greeks.items()})
```
