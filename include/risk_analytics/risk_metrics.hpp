#pragma once

#include <Eigen/Dense>

namespace risk_analytics {

struct RiskMeasure {
    double confidence_level{0.95};
    int horizon_days{1};
    double var_return{0.0};
    double var_amount{0.0};
    double es_return{0.0};
    double es_amount{0.0};
};

[[nodiscard]] double standard_normal_pdf(double x) noexcept;

[[nodiscard]] double inverse_standard_normal_cdf(double probability);

[[nodiscard]] RiskMeasure compute_empirical_var_es(
    const Eigen::VectorXd& returns,
    double confidence_level,
    double portfolio_value,
    int horizon_days = 1);

[[nodiscard]] RiskMeasure compute_historical_var_es(
    const Eigen::VectorXd& portfolio_returns,
    double confidence_level,
    double portfolio_value,
    int horizon_days = 1);

[[nodiscard]] RiskMeasure compute_parametric_var_es(
    double expected_return,
    double volatility,
    double confidence_level,
    double portfolio_value,
    int horizon_days = 1);

[[nodiscard]] RiskMeasure compute_parametric_var_es(
    const Eigen::VectorXd& mean_returns,
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights,
    double confidence_level,
    double portfolio_value,
    int horizon_days = 1);

}