#include "risk_analytics/monte_carlo.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct PortfolioFixture {
    Eigen::VectorXd mean;
    Eigen::MatrixXd cov;
    Eigen::VectorXd weights;
};

struct BenchmarkRow {
    std::size_t scenarios{0};
    std::size_t assets{0};
    int threads{1};
    double median_ms{0.0};
    double mean_ms{0.0};
    double throughput_scenarios_per_sec{0.0};
    double speedup{1.0};
    double efficiency_pct{100.0};
    double var99_amount{0.0};
};

PortfolioFixture create_fixture(std::size_t num_assets) {
    const Eigen::Index n = static_cast<Eigen::Index>(num_assets);
    PortfolioFixture f;
    f.mean = Eigen::VectorXd::Constant(n, 0.0003);
    f.weights = Eigen::VectorXd::Constant(n, 1.0 / static_cast<double>(num_assets));
    f.cov = Eigen::MatrixXd::Constant(n, n, 0.00006);
    for (Eigen::Index i = 0; i < n; ++i) {
        f.cov(i, i) = 0.00025 + 0.000005 * static_cast<double>(i % 10);
    }
    return f;
}

double compute_median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n % 2u == 1u) {
        return values[n / 2u];
    }
    return 0.5 * (values[n / 2u - 1u] + values[n / 2u]);
}

}

int main(int argc, char** argv) {
    const std::filesystem::path output_csv =
        (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("data/benchmark_results.csv");
    constexpr int kRepetitions = 5;
    const int max_threads = std::max(1, omp_get_max_threads());

    std::vector<int> thread_counts{1};
    if (max_threads >= 2) {
        thread_counts.push_back(2);
    }
    if (max_threads >= 4) {
        thread_counts.push_back(4);
    }
    if (max_threads > 4) {
        thread_counts.push_back(max_threads);
    }

    const std::vector<std::size_t> scenario_counts{10000u, 100000u, 1000000u};
    const std::vector<std::size_t> asset_counts{5u, 20u, 50u};
    const std::vector<double> levels{0.95, 0.99};

    std::vector<BenchmarkRow> rows;

    std::cout << "RiskAnalytics OpenMP Scaling Benchmark (5 runs per config, median reported)\n";
    std::cout << "OpenMP max threads detected: " << max_threads << "\n\n";
    std::cout << std::left
              << std::setw(12) << "Scenarios"
              << std::setw(8) << "Assets"
              << std::setw(9) << "Threads"
              << std::setw(13) << "Median (ms)"
              << std::setw(13) << "Mean (ms)"
              << std::setw(16) << "Throughput/s"
              << std::setw(10) << "Speedup"
              << std::setw(12) << "Eff (%)"
              << "VaR99 ($)\n";
    std::cout << std::string(105, '-') << '\n';

    for (const std::size_t assets : asset_counts) {
        const PortfolioFixture fixture = create_fixture(assets);

        for (const std::size_t scenarios : scenario_counts) {
            double serial_median_ms = 0.0;
            double serial_var99 = 0.0;

            for (const int threads : thread_counts) {
                risk_analytics::MonteCarloConfig cfg;
                cfg.num_scenarios = scenarios;
                cfg.horizon_days = 1;
                cfg.seed = 20261226ULL;
                cfg.num_threads = threads;

                const auto warmup = risk_analytics::run_monte_carlo_simulation(
                    fixture.mean, fixture.cov, fixture.weights, 1000000.0, levels, cfg);
                const double var99 = warmup.risk_measures[1].var_amount;

                std::vector<double> elapsed_ms;
                elapsed_ms.reserve(kRepetitions);

                for (int rep = 0; rep < kRepetitions; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto res = risk_analytics::run_monte_carlo_simulation(
                        fixture.mean, fixture.cov, fixture.weights, 1000000.0, levels, cfg);
                    const auto t1 = std::chrono::steady_clock::now();

                    if (std::abs(res.risk_measures[1].var_amount - var99) > 1e-9) {
                        throw std::runtime_error("Non-deterministic VaR detected across benchmark runs");
                    }

                    const double ms =
                        std::chrono::duration<double, std::milli>(t1 - t0).count();
                    elapsed_ms.push_back(ms);
                }

                const double median_ms = compute_median(elapsed_ms);
                const double mean_ms =
                    std::accumulate(elapsed_ms.begin(), elapsed_ms.end(), 0.0) /
                    static_cast<double>(elapsed_ms.size());

                if (threads == 1) {
                    serial_median_ms = median_ms;
                    serial_var99 = var99;
                } else if (std::abs(var99 - serial_var99) > 1e-9) {
                    throw std::runtime_error("Parallel benchmark VaR diverged from serial baseline");
                }

                const double throughput =
                    static_cast<double>(scenarios) / (median_ms / 1000.0);
                const double speedup = serial_median_ms / median_ms;
                const double efficiency_pct =
                    (speedup / static_cast<double>(threads)) * 100.0;

                BenchmarkRow row;
                row.scenarios = scenarios;
                row.assets = assets;
                row.threads = threads;
                row.median_ms = median_ms;
                row.mean_ms = mean_ms;
                row.throughput_scenarios_per_sec = throughput;
                row.speedup = speedup;
                row.efficiency_pct = efficiency_pct;
                row.var99_amount = var99;
                rows.push_back(row);

                std::cout << std::left
                          << std::setw(12) << row.scenarios
                          << std::setw(8) << row.assets
                          << std::setw(9) << row.threads
                          << std::fixed << std::setprecision(2)
                          << std::setw(13) << row.median_ms
                          << std::setw(13) << row.mean_ms
                          << std::setprecision(0)
                          << std::setw(16) << row.throughput_scenarios_per_sec
                          << std::setprecision(2)
                          << std::setw(10) << row.speedup
                          << std::setw(12) << row.efficiency_pct
                          << std::setprecision(2) << row.var99_amount << '\n';
            }
        }
    }

    if (output_csv.has_parent_path()) {
        std::filesystem::create_directories(output_csv.parent_path());
    }

    std::ofstream out(output_csv);
    if (!out.is_open()) {
        std::cerr << "Failed to write benchmark CSV to " << output_csv << '\n';
        return 1;
    }

    out << "scenarios,assets,threads,median_ms,mean_ms,throughput_scenarios_per_sec,speedup,efficiency_pct,var99_amount\n";
    out << std::fixed;
    for (const auto& r : rows) {
        out << r.scenarios << ','
            << r.assets << ','
            << r.threads << ','
            << std::setprecision(4) << r.median_ms << ','
            << std::setprecision(4) << r.mean_ms << ','
            << std::setprecision(2) << r.throughput_scenarios_per_sec << ','
            << std::setprecision(4) << r.speedup << ','
            << std::setprecision(2) << r.efficiency_pct << ','
            << std::setprecision(2) << r.var99_amount << '\n';
    }

    std::cout << "\nSaved benchmark results to " << output_csv << '\n';
    return 0;
}