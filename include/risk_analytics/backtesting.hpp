#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <vector>

namespace risk_analytics {

enum class BacktestMethod {
    Historical,
    Parametric
};

struct KupiecTestResult {
    std::size_t num_observations{0};
    std::size_t num_exceptions{0};
    double expected_exception_rate{0.0};
    double observed_exception_rate{0.0};
    double lr_statistic{0.0};
    double p_value{1.0};
    bool reject_null_at_5pct{false};
};

struct ChristoffersenTestResult {
    std::size_t n00{0};
    std::size_t n01{0};
    std::size_t n10{0};
    std::size_t n11{0};
    double pi0{0.0};
    double pi1{0.0};
    double pi{0.0};
    double lr_independence{0.0};
    double p_value_independence{1.0};
    bool reject_independence_at_5pct{false};
    double lr_conditional_coverage{0.0};
    double p_value_conditional_coverage{1.0};
    bool reject_conditional_coverage_at_5pct{false};
};

struct BacktestPoint {
    std::string date;
    double realized_return{0.0};
    double realized_loss{0.0};
    double predicted_var_return{0.0};
    bool is_exception{false};
};

struct BacktestResult {
    BacktestMethod method{BacktestMethod::Historical};
    double confidence_level{0.95};
    std::size_t rolling_window{250};
    KupiecTestResult kupiec;
    ChristoffersenTestResult christoffersen;
    std::vector<BacktestPoint> timeline;
};

[[nodiscard]] KupiecTestResult compute_kupiec_pof_test(
    std::size_t num_observations,
    std::size_t num_exceptions,
    double confidence_level);

[[nodiscard]] ChristoffersenTestResult compute_christoffersen_test(
    const std::vector<bool>& exceptions,
    double confidence_level);

[[nodiscard]] BacktestResult run_rolling_var_backtest(
    const std::vector<std::string>& return_dates,
    const Eigen::VectorXd& portfolio_returns,
    std::size_t rolling_window,
    double confidence_level,
    BacktestMethod method);

}