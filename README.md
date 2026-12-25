# RiskAnalytics — High-Performance Financial Risk Engine

A modular C++20 quantitative risk engine built with **Eigen**, **OpenMP**, **GoogleTest**, and **Google Benchmark**. Computes Historical, Parametric, and Parallel Monte Carlo Value at Risk (VaR) and Expected Shortfall (ES / CVaR), Euler risk decomposition, stress tests, and rolling Kupiec backtests, paired with a Streamlit/Plotly interactive dashboard.

## Core Capabilities
- **Market Data & Portfolio Engine**: Strict CSV validation (missing/non-positive values, date monotonicity), provenance tagging (`Historical` vs. `Synthetic`), weight/market-value construction, and column alignment.
- **Statistical Engine**: Simple and log returns, unbiased sample covariance, zero-volatility-safe correlation, eigenvalue diagnostics, and spectral PSD regularization.
- **Three VaR / ES Methodologies**:
  - Historical VaR & ES ($O(N)$ `std::nth_element` quantile selection)
  - Parametric Variance-Covariance VaR & ES (Acklam $\Phi^{-1}$, $h$-day scaling)
  - Correlated Monte Carlo VaR & ES (Cholesky decomposition with PSD fallback, blocked Eigen GEMM, OpenMP thread-local RNGs with bit-for-bit thread-count determinism)
- **Risk Decomposition, Stress Testing & Backtesting**: Marginal/Component/Percentage VaR & Volatility contributions, hypothetical and historical crisis stress tests, and no-look-ahead rolling VaR backtesting with Kupiec POF test.
- **Reporting & Visualization**: CLI with terminal summaries, structured CSV exports, Matplotlib chart generator, and interactive Streamlit dashboard.

## Actual Benchmark Results (AMD Ryzen 5 3450U, 4 Threads, WSL Ubuntu, GCC `-O3 -march=native`)

Measured across 5 timed runs per configuration (after warmup) with verified bit-for-bit identical 99% VaR between serial and parallel runs:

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

## Build, Test & Run

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j
ctest --test-dir build-release --output-on-failure

./build-release/risk_analytics_cli --scenarios 200000 --threads 4 --output-dir data/reports
./build-release/risk_analytics_bench_report data/benchmark_results.csv