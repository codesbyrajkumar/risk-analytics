# RiskAnalytics — High-Performance Financial Risk Engine

![RiskAnalytics CI](https://github.com/codesbyrajkumar/risk-analytics/actions/workflows/ci.yml/badge.svg)

A modular C++20 quantitative risk engine built with **Eigen**, **OpenMP**, **GoogleTest**, and **Google Benchmark**. Computes Historical, Parametric (Variance-Covariance), and Parallel Monte Carlo Value at Risk (VaR) and Expected Shortfall (ES / CVaR) under both **Gaussian** and **fat-tailed Multivariate Student-$t$** distributions, alongside Euler risk decomposition, stress testing, and rolling-window Kupiec POF & Christoffersen Conditional Coverage backtesting, paired with an interactive Streamlit/Plotly dashboard.

## Core Capabilities
- **Market Data & Portfolio Engine**: Strict CSV validation (missing/non-positive values, date monotonicity), provenance tagging (`Historical` vs. `Synthetic`), weight/market-value construction, and column alignment.
- **Statistical Engine**: Simple and log returns, unbiased sample covariance ($\text{ddof} = 1$), zero-volatility-safe correlation, eigenvalue diagnostics, and spectral PSD regularization.
- **Three VaR / ES Methodologies**:
  - Historical VaR & ES ($O(N)$ `std::nth_element` quantile selection)
  - Parametric Variance-Covariance VaR & ES (Acklam $\Phi^{-1}$, $h$-day scaling)
  - Correlated Monte Carlo VaR & ES (Cholesky decomposition with PSD fallback, blocked Eigen GEMM, OpenMP thread-local RNGs with bit-for-bit thread-count determinism, supporting both **Gaussian** and variance-normalized **Multivariate Student-$t$** shocks)
- **Risk Decomposition & Stress Testing**: Exact Euler Marginal/Component/Percentage VaR and Volatility contributions, hypothetical shock vectors, named shocks, and historical crisis drawdown windows.
- **Out-of-Sample VaR Backtesting**: Strictly causal rolling-window backtesting ($[t-W, t-1] \to t$) with **Kupiec Proportion of Failures (POF)**, **Christoffersen Markov Independence (IND)**, and **Joint Conditional Coverage (CC)** tests.
- **Reporting & Visualization**: CLI with terminal summaries, structured CSV exports, Matplotlib chart generator, Yahoo Finance real-data fetcher, and a 5-tab interactive Streamlit dashboard managed with `uv`.

## Real-Market Validation (`SPY`, `QQQ`, `EFA`, `TLT`, `GLD`)

Evaluated on **753 daily adjusted closing prices (752 returns)** for a `$1,000,000` cross-asset portfolio (`30% SPY, 25% QQQ, 15% EFA, 20% TLT, 10% GLD`, 200,000 Monte Carlo scenarios, 1-day horizon):

| Metric | Historical ($) | Gaussian Parametric ($) | Student-$t$ MC ($\nu = 5$) ($) | Gaussian Error vs. Hist | Student-$t$ Error vs. Hist |
|---|---:|---:|---:|---:|---:|
| **95% VaR** | $12,760.71 | $13,331.14 | **$12,684.49** | +4.5% | **-0.6%** |
| **95% ES** | $18,835.39 | $16,858.51 | **$18,417.52** | -10.5% | **-2.2%** |
| **99% VaR** | $24,671.06 | $19,083.99 | **$21,436.49** | -22.6% | **-13.1%** |
| **99% ES** | $30,689.65 | $21,944.55 | **$28,722.44** | -28.5% | **-6.4%** |

- **Fat-Tail Capture**: Switching from Gaussian to variance-normalized Multivariate Student-$t$ ($\nu = 5$) reduced 99% Expected Shortfall underestimation against realized historical tail losses from **-28.5%** to **-6.4%** while tightening 95% VaR error from **+4.5%** to **-0.6%**.
- **Rolling 250-Day Backtest (502 Out-of-Sample Days, 95% VaR)**:
  - **Historical**: 31 exceptions (`6.18%`) | Kupiec POF `p = 0.2431` `[PASS]` | Christoffersen IND `p = 0.9501` | CC `p = 0.5049` `[PASS]`
  - **Parametric**: 28 exceptions (`5.58%`) | Kupiec POF `p = 0.5595` `[PASS]` | Christoffersen IND `p = 0.7227` | CC `p = 0.7920` `[PASS]`

## Actual Performance Benchmarks

Measured on **AMD Ryzen 5 3450U (4 hardware threads exposed in Ubuntu WSL, GCC `-O3 -march=native`)** with verified bit-for-bit identical 99% VaR across serial and parallel runs.

### 1. OpenMP Scaling Report (`risk_analytics_bench_report`, 1,000,000 Scenarios, 5 Runs Median)

| Scenarios | Assets | Threads | Median Time (ms) | Throughput (scenarios/s) | Speedup | Parallel Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 5 | 1 | 173.27 | 5,771,489 | 1.00x | 100.0% |
| 1,000,000 | 5 | 2 | 113.80 | 8,787,580 | 1.52x | 76.1% |
| 1,000,000 | 5 | 4 | **82.74** | **12,086,205** | **2.09x** | 52.4% |
| 1,000,000 | 20 | 1 | 855.16 | 1,169,370 | 1.00x | 100.0% |
| 1,000,000 | 20 | 2 | 330.74 | 3,023,548 | 2.59x | 129.3% |
| 1,000,000 | 20 | 4 | **237.47** | **4,211,110** | **3.60x** | **90.0%** |
| 1,000,000 | 50 | 1 | 1,926.40 | 519,103 | 1.00x | 100.0% |
| 1,000,000 | 50 | 2 | 941.58 | 1,062,046 | 2.05x | 102.3% |
| 1,000,000 | 50 | 4 | **586.63** | **1,704,659** | **3.28x** | **82.1%** |

### 2. Google Benchmark Suite (`risk_analytics_benchmarks`, 10-Asset Portfolio, Wall-Clock Time)

| Scenarios | Assets | Threads | Real Time (ms) | Throughput (scenarios/s) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 10 | 1 | 4.30 | 2,328,280 | 1.00x |
| 10,000 | 10 | 2 | 4.78 | 2,091,710 | 0.90x |
| 10,000 | 10 | 4 | **2.15** | **4,649,600** | **2.00x** |
| 100,000 | 10 | 1 | 35.20 | 2,843,310 | 1.00x |
| 100,000 | 10 | 2 | 20.80 | 4,807,880 | 1.69x |
| 100,000 | 10 | 4 | **12.10** | **8,265,720** | **2.91x** |
| 1,000,000 | 10 | 1 | 398.00 | 2,515,010 | 1.00x |
| 1,000,000 | 10 | 2 | 163.00 | 6,128,180 | 2.44x |
| 1,000,000 | 10 | 4 | **124.00** | **8,080,030** | **3.21x** |

Peak Google Benchmark throughput reached **13.27M scenarios/s** (`7.54 ms` on `100,000` scenarios, 5 assets, 4 threads vs. `15.6 ms` serial).

## Build, Test & Run

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j
ctest --test-dir build-release --output-on-failure

./build-release/risk_analytics_cli --scenarios 200000 --distribution student-t --df 5 --threads 4 --output-dir data/reports
./build-release/risk_analytics_bench_report data/benchmark_results.csv
./build-release/risk_analytics_benchmarks --benchmark_min_time=0.2s