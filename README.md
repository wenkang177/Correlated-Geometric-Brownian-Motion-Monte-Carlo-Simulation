# Correlated Geometric Brownian Motion (GBM) Simulation

## 📌 Research Question
How can we overcome overfitting when backtesting a designed portfolio or trading strategy across different market conditions?

---

## 🧠 Methodology

To evaluate portfolio robustness across a wide range of market scenarios without relying solely on historical path-dependency, I implemented a **Monte Carlo simulation** using **Correlated Geometric Brownian Motion (GBM)**. This approach models asset price trajectories while preserving the historical correlation structure between different market sectors, allowing us to estimate expected risk and return metrics (CAGR, Sharpe Ratio, Maximum Drawdown, and Value at Risk).

### 1. Geometric Brownian Motion (GBM)
Asset prices are simulated over time using the standard GBM stochastic differential equation solution:

$$S_t = S_0 \exp\left(\left(\mu - \frac{\sigma^2}{2}\right)t + \sigma Z_t\right)$$

Where:
* $S_t$ = Asset price at time $t$
* $S_0$ = Initial asset price
* $\mu$ = Expected return (drift)
* $\sigma$ = Volatility (standard deviation of returns)
* $Z_t$ = Random shock component

### 2. Correlated Random Shocks via Cholesky Decomposition
To ensure the simulated instruments follow realistic, correlated price movements, I applied **Cholesky decomposition** to the historical covariance/correlation matrix $C$:

$$C = L L^T$$

Using the lower triangular matrix $L$ and a vector of independent standard normal random variables $Z \sim \mathcal{N}(0, 1)$, we generate correlated random shocks $Z_c$:

$$Z_c = L Z$$

**Mathematical Proof of Correlation Preservation:**
1. **Zero Mean:** 
   $$\mathbb{E}[L Z] = L \mathbb{E}[Z] = 0 \quad (\because \mathbb{E}[Z] = 0)$$
2. **Covariance Structure:** 
   $$\text{Cov}(L Z) = L \text{Cov}(Z) L^T = L I L^T = L L^T = C$$

Thus, the generated random shocks $Z_c$ accurately preserve the historical correlation structure $C$ across simulated assets.

---

## ⚙️ Implementation Details

* **Data Extraction:** Historical adjusted closing prices were fetched using the `yfinance` Python library.
* **Portfolio Composition:** Equal-weighted allocation across major US sector ETFs (`XLK`, `XLF`, `XLV`, `XLP`, `XLE`). *(Note: Please verify the 6th ticker if an additional ETF was included).*
* **Simulation Parameters:**
  * **Iterations:** $10,000$ Monte Carlo paths
  * **Historical Calibration Period:** `2006-01-02` to `2025-01-02`
  * **Initial Capital:** $\$100,000$
  * **Rebalancing Rule:** A $\pm 0.05$ ($5\%$) weight tolerance band was implemented to minimize frequent rebalancing and reduce simulated transaction drag.

---

## 📊 Simulation Results

### Key Expected Metrics (15.04-Year Horizon)
* **Simulation Time Horizon:** $15.04$ years
* **Expected CAGR:** $10.22\%$
* **Expected Sharpe Ratio:** $0.52$
* **Expected $\text{VaR}_{90}$:** $24.75\%$
* **Expected ROI:** $331.86\%$

### Summary Statistics (Lump-Sum Simulation — 10,000 Runs)

| Statistic | CAGR (%) | ROI (%) | $\text{VaR}_{\alpha}$ (%) | Max Drawdown (%) | Sharpe Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Count** | 9,999 | 9,999 | 9,999 | 9,999 | 9,999 |
| **Mean** | 10.29% | 411.20% | 24.75% | -29.45% | 0.52 |
| **Std Dev** | 4.27% | 329.25% | 0.67% | 7.90% | 0.26 |
| **Min** | -4.15% | -47.17% | 22.32% | -72.67% | -0.42 |
| **25% (Q1)** | 7.38% | 191.79% | 24.29% | -33.78% | 0.35 |
| **50% (Median)**| 10.22% | 331.86% | 24.75% | -28.16% | 0.52 |
| **75% (Q3)** | 13.00% | 528.68% | 25.21% | -23.81% | 0.69 |
| **Max** | 29.03% | 4,517.71% | 27.02% | -12.29% | 1.54 |

### Visualizations

* **CAGR vs. Sharpe Ratio Distribution:**  
  ![CAGR vs Sharpe Ratio](path/to/cagr_vs_sharpe.png)

* **ROI vs. Maximum Drawdown Distribution:**  
  ![ROI vs Max Drawdown](path/to/roi_vs_max_drawdown.png)

---

## ⚠️ Limitations & Assumptions

1. **Constant Correlation Assumption:** This model assumes that correlations between sector ETFs remain static over time. In reality, asset correlations tend to spike toward $1.0$ during severe market crashes (tail-risk contagion), which standard GBM with a constant correlation matrix may underestimate.
2. **Distributional Estimates:** Because metrics are derived from simulated probability distributions (assuming log-normal returns), they represent *expected values* rather than deterministic guarantees and do not capture fat-tailed (leptokurtic) market events or volatility clustering.
