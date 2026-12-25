#include "risk_analytics/backtesting.hpp"

#include "risk_analytics/risk_metrics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace risk_analytics {

KupiecTestResult compute_kupiec_pof_test(
    std::size_t num_observations,
    std::size_t num_exceptions,
    double confidence_level) {
    if (num_observations == 0u) {
        throw std::invalid_argument("Kupiec test requires at least one observation");
    }
    if (num_exceptions > num_observations) {
        throw std::invalid_argument("Number of exceptions cannot exceed number of observations");
    }
    if (!std::isfinite(confidence_level) || confidence_level <= 0.0 || confidence_level >= 1.0) {
        throw std::invalid_argument("Confidence level must be strictly between 0 and 1");
    }

    const double n = static_cast<double>(num_observations);
    const double x = static_cast<double>(num_exceptions);
    const double p = 1.0 - confidence_level;
    const double p_hat = x / n;

    double lr = 0.0;
    if (num_exceptions == 0u) {
        lr = -2.0 * n * std::log(1.0 - p);
    } else if (num_exceptions == num_observations) {
        lr = -2.0 * n * std::log(p);
    } else {
        const double log_l0 = (n - x) * std::log(1.0 - p) + x * std::log(p);
        const double log_l1 = (n - x) * std::log(1.0 - p_hat) + x * std::log(p_hat);
        lr = -2.0 * (log_l0 - log_l1);
    }

    lr = std::max(0.0, lr);
    const double p_value = std::erfc(std::sqrt(lr * 0.5));

    KupiecTestResult result;
    result.num_observations = num_observations;
    result.num_exceptions = num_exceptions;
    result.expected_exception_rate = p;
    result.observed_exception_rate = p_hat;
    result.lr_statistic = lr;
    result.p_value = p_value;
    result.reject_null_at_5pct = (p_value < 0.05);
    return result;
}

BacktestResult run_rolling_var_backtest(
    const std::vector<std::string>& return_dates,
    const Eigen::VectorXd& portfolio_returns,
    std::size_t rolling_window,
    double confidence_level,
    BacktestMethod method) {
    if (static_cast<std::size_t>(portfolio_returns.size()) != return_dates.size()) {
        throw std::invalid_argument("Return dates size does not match portfolio returns length");
    }
    if (!portfolio_returns.allFinite()) {
        throw std::invalid_argument("Portfolio returns contain non-finite values");
    }
    if (rolling_window < 2u) {
        throw std::invalid_argument("Rolling window must be at least 2 observations");
    }
    if (return_dates.size() <= rolling_window) {
        throw std::invalid_argument("Portfolio returns length must exceed rolling window");
    }

    const std::size_t total_len = return_dates.size();
    const std::size_t num_tests = total_len - rolling_window;
    std::vector<BacktestPoint> timeline;
    timeline.reserve(num_tests);

    std::size_t exceptions = 0u;
    const Eigen::Index window_len = static_cast<Eigen::Index>(rolling_window);

    for (std::size_t t = rolling_window; t < total_len; ++t) {
        const Eigen::Index window_start = static_cast<Eigen::Index>(t - rolling_window);
        const Eigen::VectorXd window_slice = portfolio_returns.segment(window_start, window_len);

        double predicted_var = 0.0;
        if (method == BacktestMethod::Historical) {
            predicted_var = compute_historical_var_es(
                window_slice, confidence_level, 1.0, 1).var_return;
        } else {
            const double mean = window_slice.mean();
            const Eigen::VectorXd centered = window_slice.array() - mean;
            const double variance =
                centered.squaredNorm() / static_cast<double>(rolling_window - 1u);
            const double vol = std::sqrt(std::max(0.0, variance));
            predicted_var = compute_parametric_var_es(
                mean, vol, confidence_level, 1.0, 1).var_return;
        }

        const double realized_ret = portfolio_returns(static_cast<Eigen::Index>(t));
        const double realized_loss = -realized_ret;
        const bool is_exc = (realized_loss > predicted_var);
        if (is_exc) {
            ++exceptions;
        }

        BacktestPoint point;
        point.date = return_dates[t];
        point.realized_return = realized_ret;
        point.realized_loss = realized_loss;
        point.predicted_var_return = predicted_var;
        point.is_exception = is_exc;
        timeline.push_back(std::move(point));
    }

    BacktestResult result;
    result.method = method;
    result.confidence_level = confidence_level;
    result.rolling_window = rolling_window;
    result.kupiec = compute_kupiec_pof_test(num_tests, exceptions, confidence_level);
    result.timeline = std::move(timeline);
    return result;
}

}