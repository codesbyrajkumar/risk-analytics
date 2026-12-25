#include "risk_analytics/risk_metrics.hpp"

#include "risk_analytics/statistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace risk_analytics {

namespace {

constexpr double kInvSqrtTwoPi = 0.39894228040143267794;

void validate_risk_inputs(double confidence_level, double portfolio_value, int horizon_days) {
    if (!std::isfinite(confidence_level) || confidence_level <= 0.0 || confidence_level >= 1.0) {
        throw std::invalid_argument("Confidence level must be finite and strictly between 0 and 1");
    }
    if (!std::isfinite(portfolio_value) || portfolio_value <= 0.0) {
        throw std::invalid_argument("Portfolio value must be finite and strictly positive");
    }
    if (horizon_days < 1) {
        throw std::invalid_argument("Horizon days must be at least 1");
    }
}

}

double standard_normal_pdf(double x) noexcept {
    return kInvSqrtTwoPi * std::exp(-0.5 * x * x);
}

double inverse_standard_normal_cdf(double probability) {
    if (!std::isfinite(probability) || probability <= 0.0 || probability >= 1.0) {
        throw std::invalid_argument("Probability must be finite and strictly between 0 and 1");
    }

    constexpr double a1 = -3.969683028665376e+01;
    constexpr double a2 = 2.209460984245205e+02;
    constexpr double a3 = -2.759285104469687e+02;
    constexpr double a4 = 1.383577518672690e+02;
    constexpr double a5 = -3.066479806614716e+01;
    constexpr double a6 = 2.506628277459239e+00;

    constexpr double b1 = -5.447609879822406e+01;
    constexpr double b2 = 1.615858368580409e+02;
    constexpr double b3 = -1.556989798598866e+02;
    constexpr double b4 = 6.680131188771972e+01;
    constexpr double b5 = -1.328068155288572e+01;

    constexpr double c1 = -7.784894002430293e-03;
    constexpr double c2 = -3.223964580411365e-01;
    constexpr double c3 = -2.400758277161838e+00;
    constexpr double c4 = -2.549732539343734e+00;
    constexpr double c5 = 4.374664141464968e+00;
    constexpr double c6 = 2.938163982698783e+00;

    constexpr double d1 = 7.784695709041462e-03;
    constexpr double d2 = 3.224671290700398e-01;
    constexpr double d3 = 2.445134137142996e+00;
    constexpr double d4 = 3.754408661907416e+00;

    constexpr double p_low = 0.02425;
    constexpr double p_high = 1.0 - p_low;

    if (probability < p_low) {
        const double q = std::sqrt(-2.0 * std::log(probability));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }

    if (probability <= p_high) {
        const double q = probability - 0.5;
        const double r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }

    const double q = std::sqrt(-2.0 * std::log(1.0 - probability));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

RiskMeasure compute_empirical_var_es(
    const Eigen::VectorXd& returns,
    double confidence_level,
    double portfolio_value,
    int horizon_days) {
    validate_risk_inputs(confidence_level, portfolio_value, horizon_days);

    if (returns.size() == 0) {
        throw std::invalid_argument("Returns vector cannot be empty");
    }
    if (!returns.allFinite()) {
        throw std::invalid_argument("Returns vector contains non-finite values");
    }

    const std::size_t n = static_cast<std::size_t>(returns.size());
    std::vector<double> losses(n);
    for (std::size_t i = 0; i < n; ++i) {
        losses[i] = -returns(static_cast<Eigen::Index>(i));
    }

    const double raw_index = std::ceil(confidence_level * static_cast<double>(n));
    std::size_t k = (raw_index > 1.0) ? static_cast<std::size_t>(raw_index) - 1u : 0u;
    if (k >= n) {
        k = n - 1u;
    }

    const auto nth_it = losses.begin() + static_cast<std::ptrdiff_t>(k);
    std::nth_element(losses.begin(), nth_it, losses.end());

    const double var_1d = *nth_it;
    const double tail_sum = std::accumulate(nth_it, losses.end(), 0.0);
    const double es_1d = tail_sum / static_cast<double>(n - k);

    const double horizon_scale = std::sqrt(static_cast<double>(horizon_days));

    RiskMeasure result;
    result.confidence_level = confidence_level;
    result.horizon_days = horizon_days;
    result.var_return = var_1d * horizon_scale;
    result.var_amount = result.var_return * portfolio_value;
    result.es_return = es_1d * horizon_scale;
    result.es_amount = result.es_return * portfolio_value;
    return result;
}

RiskMeasure compute_historical_var_es(
    const Eigen::VectorXd& portfolio_returns,
    double confidence_level,
    double portfolio_value,
    int horizon_days) {
    return compute_empirical_var_es(portfolio_returns, confidence_level, portfolio_value, horizon_days);
}

RiskMeasure compute_parametric_var_es(
    double expected_return,
    double volatility,
    double confidence_level,
    double portfolio_value,
    int horizon_days) {
    validate_risk_inputs(confidence_level, portfolio_value, horizon_days);

    if (!std::isfinite(expected_return) || !std::isfinite(volatility) || volatility < 0.0) {
        throw std::invalid_argument("Expected return must be finite and volatility must be non-negative");
    }

    const double z = inverse_standard_normal_cdf(confidence_level);
    const double pdf_z = standard_normal_pdf(z);
    const double h = static_cast<double>(horizon_days);
    const double sqrt_h = std::sqrt(h);

    const double horizon_mean = expected_return * h;
    const double horizon_vol = volatility * sqrt_h;

    const double var_ret = -horizon_mean + z * horizon_vol;
    const double es_ret = -horizon_mean + (pdf_z / (1.0 - confidence_level)) * horizon_vol;

    RiskMeasure result;
    result.confidence_level = confidence_level;
    result.horizon_days = horizon_days;
    result.var_return = var_ret;
    result.var_amount = var_ret * portfolio_value;
    result.es_return = es_ret;
    result.es_amount = es_ret * portfolio_value;
    return result;
}

RiskMeasure compute_parametric_var_es(
    const Eigen::VectorXd& mean_returns,
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights,
    double confidence_level,
    double portfolio_value,
    int horizon_days) {
    const double expected_return = compute_portfolio_expected_return(mean_returns, weights);
    const double volatility = compute_portfolio_volatility(covariance_matrix, weights);
    return compute_parametric_var_es(
        expected_return,
        volatility,
        confidence_level,
        portfolio_value,
        horizon_days);
}

}