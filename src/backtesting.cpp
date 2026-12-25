#include "risk_analytics/backtesting.hpp"

#include "risk_analytics/risk_metrics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace risk_analytics {

namespace {

double safe_term(std::size_t count, double prob) noexcept {
    if (count == 0u) {
        return 0.0;
    }
    return static_cast<double>(count) * std::log(prob);
}

}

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

ChristoffersenTestResult compute_christoffersen_test(
    const std::vector<bool>& exceptions,
    double confidence_level) {
    if (exceptions.size() < 2u) {
        throw std::invalid_argument("Christoffersen test requires at least 2 observations");
    }
    if (!std::isfinite(confidence_level) || confidence_level <= 0.0 || confidence_level >= 1.0) {
        throw std::invalid_argument("Confidence level must be strictly between 0 and 1");
    }

    std::size_t total_exceptions = exceptions[0] ? 1u : 0u;
    std::size_t n00 = 0u;
    std::size_t n01 = 0u;
    std::size_t n10 = 0u;
    std::size_t n11 = 0u;

    for (std::size_t t = 1u; t < exceptions.size(); ++t) {
        const bool prev = exceptions[t - 1u];
        const bool curr = exceptions[t];
        if (curr) {
            ++total_exceptions;
        }
        if (!prev && !curr) {
            ++n00;
        } else if (!prev && curr) {
            ++n01;
        } else if (prev && !curr) {
            ++n10;
        } else {
            ++n11;
        }
    }

    const std::size_t total_transitions = n00 + n01 + n10 + n11;
    const double pi0 = (n00 + n01 > 0u) ? static_cast<double>(n01) / static_cast<double>(n00 + n01) : 0.0;
    const double pi1 = (n10 + n11 > 0u) ? static_cast<double>(n11) / static_cast<double>(n10 + n11) : 0.0;
    const double pi = static_cast<double>(n01 + n11) / static_cast<double>(total_transitions);

    const double log_l0 = safe_term(n00 + n10, 1.0 - pi) + safe_term(n01 + n11, pi);
    const double log_l1 = safe_term(n00, 1.0 - pi0) + safe_term(n01, pi0) +
                          safe_term(n10, 1.0 - pi1) + safe_term(n11, pi1);

    const double lr_ind = std::max(0.0, -2.0 * (log_l0 - log_l1));
    const double p_ind = std::erfc(std::sqrt(lr_ind * 0.5));

    const KupiecTestResult kupiec = compute_kupiec_pof_test(
        exceptions.size(),
        total_exceptions,
        confidence_level);

    const double lr_cc = std::max(0.0, kupiec.lr_statistic + lr_ind);
    const double p_cc = std::exp(-0.5 * lr_cc);

    ChristoffersenTestResult result;
    result.n00 = n00;
    result.n01 = n01;
    result.n10 = n10;
    result.n11 = n11;
    result.pi0 = pi0;
    result.pi1 = pi1;
    result.pi = pi;
    result.lr_independence = lr_ind;
    result.p_value_independence = p_ind;
    result.reject_independence_at_5pct = (p_ind < 0.05);
    result.lr_conditional_coverage = lr_cc;
    result.p_value_conditional_coverage = p_cc;
    result.reject_conditional_coverage_at_5pct = (p_cc < 0.05);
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
    std::vector<bool> exception_flags;
    exception_flags.reserve(num_tests);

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
        exception_flags.push_back(is_exc);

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
    if (exception_flags.size() >= 2u) {
        result.christoffersen = compute_christoffersen_test(exception_flags, confidence_level);
    }
    result.timeline = std::move(timeline);
    return result;
}

}