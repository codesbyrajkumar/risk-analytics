#include "risk_analytics/stress_testing.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace risk_analytics {

namespace {

double to_simple_return(double raw_return, ReturnType return_type) noexcept {
    if (return_type == ReturnType::Log) {
        return std::expm1(raw_return);
    }
    return raw_return;
}

StressTestResult evaluate_historical_slice(
    const Portfolio& portfolio,
    const std::vector<std::string>& return_dates,
    const Eigen::MatrixXd& asset_returns,
    std::size_t start_idx,
    std::size_t end_idx,
    const std::string& scenario_name,
    ReturnType return_type) {
    const Eigen::Index num_assets = static_cast<Eigen::Index>(portfolio.size());
    const Eigen::VectorXd& weights = portfolio.weights();
    const double initial_value = portfolio.total_market_value();

    Eigen::VectorXd asset_growth = Eigen::VectorXd::Ones(num_assets);
    double wealth = 1.0;
    double peak_wealth = 1.0;
    double max_drawdown = 0.0;
    double worst_day_loss = 0.0;

    for (std::size_t t = start_idx; t <= end_idx; ++t) {
        const Eigen::Index row = static_cast<Eigen::Index>(t);
        double day_portfolio_return = 0.0;

        for (Eigen::Index j = 0; j < num_assets; ++j) {
            const double r_simple = to_simple_return(asset_returns(row, j), return_type);
            asset_growth(j) *= (1.0 + r_simple);
            day_portfolio_return += weights(j) * r_simple;
        }

        const double day_loss = -day_portfolio_return;
        if (day_loss > worst_day_loss) {
            worst_day_loss = day_loss;
        }

        wealth *= (1.0 + day_portfolio_return);
        if (wealth > peak_wealth) {
            peak_wealth = wealth;
        }
        const double drawdown = (peak_wealth - wealth) / peak_wealth;
        if (drawdown > max_drawdown) {
            max_drawdown = drawdown;
        }
    }

    const Eigen::VectorXd cumulative_asset_returns = asset_growth.array() - 1.0;
    const double cumulative_portfolio_return = wealth - 1.0;
    const double pnl_amount = initial_value * cumulative_portfolio_return;

    StressTestResult result;
    result.scenario_name = scenario_name;
    result.is_historical = true;
    result.start_date = return_dates[start_idx];
    result.end_date = return_dates[end_idx];
    result.num_days = end_idx - start_idx + 1u;
    result.portfolio_return = cumulative_portfolio_return;
    result.pnl_amount = pnl_amount;
    result.loss_amount = -pnl_amount;
    result.stressed_portfolio_value = initial_value + pnl_amount;
    result.worst_single_day_loss_return = worst_day_loss;
    result.max_drawdown = max_drawdown;
    result.asset_pnl_contributions =
        portfolio.market_values().cwiseProduct(cumulative_asset_returns);
    return result;
}

}

StressTestResult run_hypothetical_stress_test(
    const Portfolio& portfolio,
    const HypotheticalScenario& scenario) {
    if (scenario.name.empty()) {
        throw std::invalid_argument("Stress scenario name cannot be empty");
    }
    if (static_cast<std::size_t>(scenario.asset_shocks.size()) != portfolio.size()) {
        throw std::invalid_argument("Asset shocks dimension does not match portfolio size");
    }
    if (!scenario.asset_shocks.allFinite()) {
        throw std::invalid_argument("Asset shocks must all be finite");
    }

    const double port_return = portfolio.weights().dot(scenario.asset_shocks);
    const double initial_value = portfolio.total_market_value();
    const double pnl_amount = initial_value * port_return;

    StressTestResult result;
    result.scenario_name = scenario.name;
    result.is_historical = false;
    result.num_days = 1u;
    result.portfolio_return = port_return;
    result.pnl_amount = pnl_amount;
    result.loss_amount = -pnl_amount;
    result.stressed_portfolio_value = initial_value + pnl_amount;
    result.worst_single_day_loss_return = std::max(0.0, -port_return);
    result.max_drawdown = std::max(0.0, -port_return);
    result.asset_pnl_contributions =
        portfolio.market_values().cwiseProduct(scenario.asset_shocks);
    return result;
}

StressTestResult run_named_stress_test(
    const Portfolio& portfolio,
    const NamedShockScenario& scenario) {
    if (scenario.name.empty()) {
        throw std::invalid_argument("Named stress scenario name cannot be empty");
    }

    std::unordered_map<std::string, Eigen::Index> index_by_asset;
    const auto& names = portfolio.asset_names();
    for (std::size_t i = 0; i < names.size(); ++i) {
        index_by_asset.emplace(names[i], static_cast<Eigen::Index>(i));
    }

    Eigen::VectorXd shocks = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(portfolio.size()));
    for (const auto& [asset, shock] : scenario.shocks_by_asset) {
        const auto it = index_by_asset.find(asset);
        if (it == index_by_asset.end()) {
            throw std::invalid_argument("Unknown asset '" + asset + "' in named stress scenario");
        }
        if (!std::isfinite(shock)) {
            throw std::invalid_argument("Non-finite shock value for asset '" + asset + "'");
        }
        shocks(it->second) = shock;
    }

    HypotheticalScenario vector_scenario;
    vector_scenario.name = scenario.name;
    vector_scenario.asset_shocks = std::move(shocks);
    return run_hypothetical_stress_test(portfolio, vector_scenario);
}

StressTestResult run_historical_stress_test(
    const Portfolio& portfolio,
    const std::vector<std::string>& return_dates,
    const Eigen::MatrixXd& asset_returns,
    const HistoricalScenario& scenario,
    ReturnType return_type) {
    if (scenario.name.empty()) {
        throw std::invalid_argument("Historical scenario name cannot be empty");
    }
    if (static_cast<std::size_t>(asset_returns.rows()) != return_dates.size() ||
        static_cast<std::size_t>(asset_returns.cols()) != portfolio.size()) {
        throw std::invalid_argument("Historical stress test dimensions do not match portfolio or dates");
    }
    if (!asset_returns.allFinite()) {
        throw std::invalid_argument("Asset returns contain non-finite values");
    }
    if (scenario.start_date > scenario.end_date) {
        throw std::invalid_argument("Historical scenario start_date must be on or before end_date");
    }

    std::size_t start_idx = return_dates.size();
    std::size_t end_idx = return_dates.size();
    for (std::size_t i = 0; i < return_dates.size(); ++i) {
        if (return_dates[i] >= scenario.start_date && return_dates[i] <= scenario.end_date) {
            if (start_idx == return_dates.size()) {
                start_idx = i;
            }
            end_idx = i;
        }
    }

    if (start_idx == return_dates.size()) {
        throw std::invalid_argument("No historical observations found within scenario date range");
    }

    return evaluate_historical_slice(
        portfolio,
        return_dates,
        asset_returns,
        start_idx,
        end_idx,
        scenario.name,
        return_type);
}

StressTestResult find_worst_historical_window(
    const Portfolio& portfolio,
    const std::vector<std::string>& return_dates,
    const Eigen::MatrixXd& asset_returns,
    std::size_t window_days,
    const std::string& scenario_name,
    ReturnType return_type) {
    if (window_days == 0u || window_days > return_dates.size()) {
        throw std::invalid_argument("Invalid window_days for worst historical window search");
    }
    if (static_cast<std::size_t>(asset_returns.rows()) != return_dates.size() ||
        static_cast<std::size_t>(asset_returns.cols()) != portfolio.size()) {
        throw std::invalid_argument("Dimensions mismatch in find_worst_historical_window");
    }
    if (!asset_returns.allFinite()) {
        throw std::invalid_argument("Asset returns contain non-finite values");
    }

    const Eigen::Index num_rows = asset_returns.rows();
    const Eigen::Index num_assets = asset_returns.cols();
    const Eigen::VectorXd& weights = portfolio.weights();

    std::vector<double> port_simple_returns(static_cast<std::size_t>(num_rows), 0.0);
    for (Eigen::Index r = 0; r < num_rows; ++r) {
        double day_ret = 0.0;
        for (Eigen::Index c = 0; c < num_assets; ++c) {
            day_ret += weights(c) * to_simple_return(asset_returns(r, c), return_type);
        }
        port_simple_returns[static_cast<std::size_t>(r)] = day_ret;
    }

    std::size_t worst_start = 0u;
    double worst_return = 1e9;
    const std::size_t num_windows = return_dates.size() - window_days + 1u;

    for (std::size_t start = 0; start < num_windows; ++start) {
        double wealth = 1.0;
        for (std::size_t offset = 0; offset < window_days; ++offset) {
            wealth *= (1.0 + port_simple_returns[start + offset]);
        }
        const double cum_ret = wealth - 1.0;
        if (cum_ret < worst_return) {
            worst_return = cum_ret;
            worst_start = start;
        }
    }

    return evaluate_historical_slice(
        portfolio,
        return_dates,
        asset_returns,
        worst_start,
        worst_start + window_days - 1u,
        scenario_name,
        return_type);
}

}