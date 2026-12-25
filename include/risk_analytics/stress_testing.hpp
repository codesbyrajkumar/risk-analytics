#pragma once

#include "risk_analytics/portfolio.hpp"
#include "risk_analytics/types.hpp"

#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace risk_analytics {

struct HypotheticalScenario {
    std::string name;
    Eigen::VectorXd asset_shocks;
};

struct NamedShockScenario {
    std::string name;
    std::unordered_map<std::string, double> shocks_by_asset;
};

struct HistoricalScenario {
    std::string name;
    std::string start_date;
    std::string end_date;
};

struct StressTestResult {
    std::string scenario_name;
    bool is_historical{false};
    std::string start_date;
    std::string end_date;
    std::size_t num_days{1};
    double portfolio_return{0.0};
    double pnl_amount{0.0};
    double loss_amount{0.0};
    double stressed_portfolio_value{0.0};
    double worst_single_day_loss_return{0.0};
    double max_drawdown{0.0};
    Eigen::VectorXd asset_pnl_contributions;
};

[[nodiscard]] StressTestResult run_hypothetical_stress_test(
    const Portfolio& portfolio,
    const HypotheticalScenario& scenario);

[[nodiscard]] StressTestResult run_named_stress_test(
    const Portfolio& portfolio,
    const NamedShockScenario& scenario);

[[nodiscard]] StressTestResult run_historical_stress_test(
    const Portfolio& portfolio,
    const std::vector<std::string>& return_dates,
    const Eigen::MatrixXd& asset_returns,
    const HistoricalScenario& scenario,
    ReturnType return_type = ReturnType::Simple);

[[nodiscard]] StressTestResult find_worst_historical_window(
    const Portfolio& portfolio,
    const std::vector<std::string>& return_dates,
    const Eigen::MatrixXd& asset_returns,
    std::size_t window_days,
    const std::string& scenario_name = "Worst Historical Window",
    ReturnType return_type = ReturnType::Simple);

}