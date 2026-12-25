#include "risk_analytics/risk_decomposition.hpp"

#include "risk_analytics/risk_metrics.hpp"
#include "risk_analytics/statistics.hpp"

#include <cmath>
#include <stdexcept>

namespace risk_analytics {

namespace {

constexpr double kZeroThreshold = 1e-15;

}

RiskDecompositionResult compute_risk_decomposition(
    const std::vector<std::string>& asset_names,
    const Eigen::VectorXd& mean_returns,
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights,
    double portfolio_value,
    double confidence_level,
    int horizon_days) {
    const Eigen::Index n = weights.size();
    if (n == 0 || static_cast<Eigen::Index>(asset_names.size()) != n ||
        mean_returns.size() != n || covariance_matrix.rows() != n ||
        covariance_matrix.cols() != n) {
        throw std::invalid_argument("Dimension mismatch in compute_risk_decomposition");
    }
    if (!mean_returns.allFinite() || !covariance_matrix.allFinite() || !weights.allFinite()) {
        throw std::invalid_argument("Non-finite inputs in compute_risk_decomposition");
    }

    const RiskMeasure param_var = compute_parametric_var_es(
        mean_returns,
        covariance_matrix,
        weights,
        confidence_level,
        portfolio_value,
        horizon_days);

    const double portfolio_vol = compute_portfolio_volatility(covariance_matrix, weights);
    const double z = inverse_standard_normal_cdf(confidence_level);
    const double h = static_cast<double>(horizon_days);
    const double sqrt_h = std::sqrt(h);

    Eigen::VectorXd mrc_vol = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd crc_vol = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd prc_vol = Eigen::VectorXd::Zero(n);

    if (portfolio_vol > kZeroThreshold) {
        mrc_vol = (covariance_matrix * weights) / portfolio_vol;
        crc_vol = weights.cwiseProduct(mrc_vol);
        prc_vol = crc_vol / portfolio_vol;
    }

    const Eigen::VectorXd mrc_var_ret = -h * mean_returns + (z * sqrt_h) * mrc_vol;
    const Eigen::VectorXd crc_var_ret = weights.cwiseProduct(mrc_var_ret);
    const Eigen::VectorXd crc_var_amt = crc_var_ret * portfolio_value;

    Eigen::VectorXd prc_var = Eigen::VectorXd::Zero(n);
    if (std::abs(param_var.var_return) > kZeroThreshold) {
        prc_var = crc_var_ret / param_var.var_return;
    }

    RiskDecompositionResult result;
    result.asset_names = asset_names;
    result.portfolio_volatility = portfolio_vol;
    result.parametric_var_return = param_var.var_return;
    result.parametric_var_amount = param_var.var_amount;
    result.confidence_level = confidence_level;
    result.horizon_days = horizon_days;
    result.marginal_volatility_contribution = std::move(mrc_vol);
    result.component_volatility_contribution = std::move(crc_vol);
    result.percentage_volatility_contribution = std::move(prc_vol);
    result.marginal_var_return_contribution = mrc_var_ret;
    result.component_var_return_contribution = crc_var_ret;
    result.component_var_amount_contribution = crc_var_amt;
    result.percentage_var_contribution = std::move(prc_var);
    return result;
}

}