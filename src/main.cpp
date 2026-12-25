#include "risk_analytics/backtesting.hpp"
#include "risk_analytics/csv_loader.hpp"
#include "risk_analytics/monte_carlo.hpp"
#include "risk_analytics/portfolio.hpp"
#include "risk_analytics/report.hpp"
#include "risk_analytics/risk_decomposition.hpp"
#include "risk_analytics/risk_metrics.hpp"
#include "risk_analytics/statistics.hpp"
#include "risk_analytics/stress_testing.hpp"
#include "risk_analytics/version.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CliOptions {
    std::filesystem::path csv_path{"data/sample_synthetic_prices.csv"};
    std::filesystem::path output_dir{"data/reports"};
    std::vector<double> weights;
    double portfolio_value{1000000.0};
    std::size_t scenarios{100000u};
    int horizon_days{1};
    int threads{0};
    std::uint64_t seed{20261226ULL};
    std::size_t rolling_window{120u};
    risk_analytics::ReturnType return_type{risk_analytics::ReturnType::Simple};
    risk_analytics::DataSourceType source_type{risk_analytics::DataSourceType::Synthetic};
    risk_analytics::SimulationDistribution distribution{risk_analytics::SimulationDistribution::Gaussian};
    double student_t_df{5.0};
    bool generate_sample_data{false};
    bool show_help{false};
};

void print_usage() {
    std::cout
        << "RiskAnalytics v" << risk_analytics::engine_version() << " - High-Performance Financial Risk Engine\n\n"
        << "Usage: risk_analytics_cli [options]\n\n"
        << "Options:\n"
        << "  --csv <path>                   Input historical/synthetic prices CSV\n"
        << "  --weights <w1,w2,...>          Comma-separated portfolio weights (default: equal weight)\n"
        << "  --portfolio-value <val>        Total portfolio value in USD (default: 1000000)\n"
        << "  --scenarios <N>                Monte Carlo scenario count (default: 100000)\n"
        << "  --horizon <days>               Risk horizon in trading days (default: 1)\n"
        << "  --threads <T>                  OpenMP threads, 0 = auto (default: 0)\n"
        << "  --seed <S>                     Deterministic RNG seed (default: 20261226)\n"
        << "  --window <W>                   Rolling backtest window (default: 120)\n"
        << "  --return-type <simple|log>     Return convention (default: simple)\n"
        << "  --source-type <historical|synthetic> Data provenance label (default: synthetic)\n"
        << "  --distribution <gaussian|student-t> Monte Carlo distribution (default: gaussian)\n"
        << "  --df <nu>                      Student-t degrees of freedom > 2 (default: 5.0)\n"
        << "  --output-dir <dir>             Directory for CSV reports (default: data/reports)\n"
        << "  --generate-sample-data         Generate 520-day correlated synthetic CSV and exit\n"
        << "  --help                         Show this help message\n";
}

std::vector<double> parse_weights(const std::string& raw) {
    std::vector<double> out;
    std::istringstream ss(raw);
    std::string token;
    while (std::getline(ss, token, ',')) {
        out.push_back(std::stod(token));
    }
    return out;
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for option " + flag);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            opts.show_help = true;
        } else if (arg == "--csv") {
            opts.csv_path = require_val(arg);
        } else if (arg == "--weights") {
            opts.weights = parse_weights(require_val(arg));
        } else if (arg == "--portfolio-value") {
            opts.portfolio_value = std::stod(require_val(arg));
        } else if (arg == "--scenarios") {
            opts.scenarios = static_cast<std::size_t>(std::stoull(require_val(arg)));
        } else if (arg == "--horizon") {
            opts.horizon_days = std::stoi(require_val(arg));
        } else if (arg == "--threads") {
            opts.threads = std::stoi(require_val(arg));
        } else if (arg == "--seed") {
            opts.seed = std::stoull(require_val(arg));
        } else if (arg == "--window") {
            opts.rolling_window = static_cast<std::size_t>(std::stoull(require_val(arg)));
        } else if (arg == "--return-type") {
            const std::string val = require_val(arg);
            if (val == "simple") {
                opts.return_type = risk_analytics::ReturnType::Simple;
            } else if (val == "log") {
                opts.return_type = risk_analytics::ReturnType::Log;
            } else {
                throw std::invalid_argument("Invalid --return-type: " + val);
            }
        } else if (arg == "--source-type") {
            const std::string val = require_val(arg);
            if (val == "historical") {
                opts.source_type = risk_analytics::DataSourceType::Historical;
            } else if (val == "synthetic") {
                opts.source_type = risk_analytics::DataSourceType::Synthetic;
            } else {
                throw std::invalid_argument("Invalid --source-type: " + val);
            }
        } else if (arg == "--distribution") {
            const std::string val = require_val(arg);
            if (val == "gaussian") {
                opts.distribution = risk_analytics::SimulationDistribution::Gaussian;
            } else if (val == "student-t") {
                opts.distribution = risk_analytics::SimulationDistribution::StudentT;
            } else {
                throw std::invalid_argument("Invalid --distribution: " + val);
            }
        } else if (arg == "--df") {
            opts.student_t_df = std::stod(require_val(arg));
        } else if (arg == "--output-dir") {
            opts.output_dir = require_val(arg);
        } else if (arg == "--generate-sample-data") {
            opts.generate_sample_data = true;
        } else {
            throw std::invalid_argument("Unknown CLI argument: " + arg);
        }
    }
    return opts;
}

void generate_synthetic_market_csv(const std::filesystem::path& output_path, std::uint64_t seed) {
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }

    Eigen::VectorXd mu(5);
    mu << 0.00035, 0.00050, 0.00025, 0.00010, 0.00020;

    Eigen::MatrixXd cov(5, 5);
    cov << 0.000144, 0.000170, 0.000115, -0.000015, 0.000010,
           0.000170, 0.000324, 0.000140, -0.000020, 0.000012,
           0.000115, 0.000140, 0.000196, -0.000010, 0.000018,
          -0.000015, -0.000020, -0.000010, 0.000025, 0.000015,
           0.000010, 0.000012, 0.000018, 0.000015, 0.000081;

    const auto chol = risk_analytics::compute_cholesky_factor(cov);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    Eigen::VectorXd prices(5);
    prices << 100.0, 150.0, 80.0, 105.0, 180.0;

    std::ofstream out(output_path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot create synthetic CSV at " + output_path.string());
    }

    out << "Date,EQ_US,EQ_TECH,EQ_INTL,BOND_IG,GOLD\n";
    out << std::fixed << std::setprecision(4);

    int year = 2024;
    int month = 1;
    int day = 2;
    auto next_date = [&]() {
        std::ostringstream ds;
        ds << std::setw(4) << std::setfill('0') << year << '-'
           << std::setw(2) << std::setfill('0') << month << '-'
           << std::setw(2) << std::setfill('0') << day;
        ++day;
        if (day > 28) {
            day = 1;
            ++month;
            if (month > 12) {
                month = 1;
                ++year;
            }
        }
        return ds.str();
    };

    for (int t = 0; t < 520; ++t) {
        out << next_date();
        for (Eigen::Index j = 0; j < 5; ++j) {
            out << ',' << prices(j);
        }
        out << '\n';

        Eigen::VectorXd z(5);
        for (Eigen::Index j = 0; j < 5; ++j) {
            z(j) = normal(rng);
        }
        Eigen::VectorXd ret = mu + chol.lower_factor * z;
        if (t >= 260 && t <= 269) {
            ret(0) -= 0.025;
            ret(1) -= 0.035;
            ret(2) -= 0.022;
            ret(3) += 0.006;
            ret(4) += 0.005;
        }
        for (Eigen::Index j = 0; j < 5; ++j) {
            prices(j) *= std::max(0.5, 1.0 + ret(j));
        }
    }
}

}

int main(int argc, char** argv) {
    try {
        const CliOptions opts = parse_args(argc, argv);
        if (opts.show_help) {
            print_usage();
            return 0;
        }

        if (opts.generate_sample_data) {
            generate_synthetic_market_csv(opts.csv_path, opts.seed);
            std::cout << "Generated synthetic 5-asset market data CSV at: " << opts.csv_path << '\n';
            return 0;
        }

        if (!std::filesystem::exists(opts.csv_path) &&
            opts.csv_path == std::filesystem::path("data/sample_synthetic_prices.csv")) {
            generate_synthetic_market_csv(opts.csv_path, opts.seed);
            std::cout << "Auto-generated synthetic sample dataset at: " << opts.csv_path << '\n';
        }

        const risk_analytics::MarketData data =
            risk_analytics::load_market_data_csv(opts.csv_path, opts.source_type);

        Eigen::VectorXd weights(static_cast<Eigen::Index>(data.num_assets()));
        if (opts.weights.empty()) {
            weights.setConstant(1.0 / static_cast<double>(data.num_assets()));
        } else {
            if (opts.weights.size() != data.num_assets()) {
                throw std::invalid_argument("Number of --weights entries does not match CSV assets");
            }
            for (std::size_t i = 0; i < opts.weights.size(); ++i) {
                weights(static_cast<Eigen::Index>(i)) = opts.weights[i];
            }
        }

        const risk_analytics::Portfolio portfolio =
            risk_analytics::Portfolio::from_weights(data.asset_names, weights, opts.portfolio_value);
        const risk_analytics::MarketData aligned = portfolio.extract_aligned_market_data(data);

        const Eigen::MatrixXd asset_returns =
            risk_analytics::compute_asset_returns(aligned.prices, opts.return_type);
        const Eigen::VectorXd portfolio_returns =
            risk_analytics::compute_portfolio_returns(asset_returns, portfolio.weights());
        const risk_analytics::StatisticalSummary stats =
            risk_analytics::compute_statistics(asset_returns);

        const std::vector<std::string> return_dates(aligned.dates.begin() + 1, aligned.dates.end());

        risk_analytics::FullRiskReport report;
        report.source_type = aligned.source_type;
        report.return_type = opts.return_type;
        report.num_price_observations = aligned.num_observations();
        report.num_return_observations = return_dates.size();
        report.portfolio_value = portfolio.total_market_value();
        report.portfolio_expected_return =
            risk_analytics::compute_portfolio_expected_return(stats.mean_returns, portfolio.weights());
        report.portfolio_volatility =
            risk_analytics::compute_portfolio_volatility(stats.covariance_matrix, portfolio.weights());
        report.horizon_days = opts.horizon_days;
        report.statistics = stats;

        report.historical_95 = risk_analytics::compute_historical_var_es(
            portfolio_returns, 0.95, portfolio.total_market_value(), opts.horizon_days);
        report.historical_99 = risk_analytics::compute_historical_var_es(
            portfolio_returns, 0.99, portfolio.total_market_value(), opts.horizon_days);
        report.parametric_95 = risk_analytics::compute_parametric_var_es(
            stats.mean_returns, stats.covariance_matrix, portfolio.weights(),
            0.95, portfolio.total_market_value(), opts.horizon_days);
        report.parametric_99 = risk_analytics::compute_parametric_var_es(
            stats.mean_returns, stats.covariance_matrix, portfolio.weights(),
            0.99, portfolio.total_market_value(), opts.horizon_days);

        risk_analytics::MonteCarloConfig mc_cfg;
        mc_cfg.num_scenarios = opts.scenarios;
        mc_cfg.horizon_days = opts.horizon_days;
        mc_cfg.seed = opts.seed;
        mc_cfg.num_threads = opts.threads;
        mc_cfg.store_simulated_returns = true;
        mc_cfg.distribution = opts.distribution;
        mc_cfg.student_t_df = opts.student_t_df;

        report.monte_carlo = risk_analytics::run_monte_carlo_simulation(
            stats.mean_returns,
            stats.covariance_matrix,
            portfolio.weights(),
            portfolio.total_market_value(),
            {0.95, 0.99},
            mc_cfg);

        report.decomposition_95 = risk_analytics::compute_risk_decomposition(
            portfolio.asset_names(),
            stats.mean_returns,
            stats.covariance_matrix,
            portfolio.weights(),
            portfolio.total_market_value(),
            0.95,
            opts.horizon_days);

        const Eigen::VectorXd crash_shocks =
            Eigen::VectorXd::Constant(static_cast<Eigen::Index>(portfolio.size()), -0.15);
        report.stress_tests.push_back(
            risk_analytics::run_hypothetical_stress_test(portfolio, {"Uniform -15% Crash", crash_shocks}));

        Eigen::VectorXd vol_shocks = -3.0 * stats.asset_volatilities;
        report.stress_tests.push_back(
            risk_analytics::run_hypothetical_stress_test(portfolio, {"3-Sigma Downside Shock", vol_shocks}));

        const std::size_t hist_window = std::min<std::size_t>(10u, return_dates.size());
        report.stress_tests.push_back(
            risk_analytics::find_worst_historical_window(
                portfolio, return_dates, asset_returns, hist_window, "Worst 10-Day Historical", opts.return_type));

        const std::size_t effective_window =
            std::min(opts.rolling_window, std::max<std::size_t>(2u, return_dates.size() / 2u));
        report.backtest_historical_95 = risk_analytics::run_rolling_var_backtest(
            return_dates, portfolio_returns, effective_window, 0.95, risk_analytics::BacktestMethod::Historical);
        report.backtest_parametric_95 = risk_analytics::run_rolling_var_backtest(
            return_dates, portfolio_returns, effective_window, 0.95, risk_analytics::BacktestMethod::Parametric);

        risk_analytics::print_terminal_report(std::cout, report, portfolio);
        risk_analytics::export_reports_to_directory(opts.output_dir, report, portfolio);
        std::cout << "\nExported CSV reports to: " << opts.output_dir << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}