#include "risk_analytics/monte_carlo.hpp"

#include <Eigen/Dense>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <vector>

namespace {

struct BenchmarkPortfolio {
    Eigen::VectorXd mean;
    Eigen::MatrixXd cov;
    Eigen::VectorXd weights;
};

BenchmarkPortfolio make_benchmark_portfolio(Eigen::Index num_assets) {
    BenchmarkPortfolio p;
    p.mean = Eigen::VectorXd::Constant(num_assets, 0.0003);
    p.weights = Eigen::VectorXd::Constant(num_assets, 1.0 / static_cast<double>(num_assets));

    p.cov = Eigen::MatrixXd::Constant(num_assets, num_assets, 0.00006);
    for (Eigen::Index i = 0; i < num_assets; ++i) {
        p.cov(i, i) = 0.00025 + 0.000005 * static_cast<double>(i % 10);
    }
    return p;
}

void BM_MonteCarloRisk(benchmark::State& state) {
    const std::size_t scenarios = static_cast<std::size_t>(state.range(0));
    const Eigen::Index num_assets = static_cast<Eigen::Index>(state.range(1));
    const int num_threads = static_cast<int>(state.range(2));

    const BenchmarkPortfolio portfolio = make_benchmark_portfolio(num_assets);
    const std::vector<double> levels{0.95, 0.99};

    risk_analytics::MonteCarloConfig cfg;
    cfg.num_scenarios = scenarios;
    cfg.horizon_days = 1;
    cfg.seed = 20261226ULL;
    cfg.num_threads = num_threads;

    for (auto _ : state) {
        const auto result = risk_analytics::run_monte_carlo_simulation(
            portfolio.mean,
            portfolio.cov,
            portfolio.weights,
            1000000.0,
            levels,
            cfg);
        benchmark::DoNotOptimize(result.risk_measures.data());
    }

    state.counters["Scenarios/s"] = benchmark::Counter(
        static_cast<double>(scenarios),
        benchmark::Counter::kIsIterationInvariantRate);
    state.counters["Threads"] = static_cast<double>(num_threads);
}

BENCHMARK(BM_MonteCarloRisk)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond)
    ->Args({10000, 10, 1})
    ->Args({10000, 10, 2})
    ->Args({10000, 10, 4})
    ->Args({100000, 10, 1})
    ->Args({100000, 10, 2})
    ->Args({100000, 10, 4})
    ->Args({1000000, 10, 1})
    ->Args({1000000, 10, 2})
    ->Args({1000000, 10, 4})
    ->Args({100000, 5, 1})
    ->Args({100000, 5, 4})
    ->Args({100000, 20, 1})
    ->Args({100000, 20, 4})
    ->Args({100000, 50, 1})
    ->Args({100000, 50, 4});

}