#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace risk_analytics {

struct RiskDecompositionResult {
    std::vector<std::string> asset_names;
    double portfolio_volatility{0.0};
    double parametric_var_return{0.0};
    double parametric_var_amount{0.0};
    double confidence_level{0.95};
    int horizon_days{1};
    Eigen::VectorXd marginal_volatility_contribution;
    Eigen::VectorXd component_volatility_contribution;
    Eigen::VectorXd percentage_volatility_contribution;
    Eigen::VectorXd marginal_var_return_contribution;
    Eigen::VectorXd component_var_return_contribution;
    Eigen::VectorXd component_var_amount_contribution;
    Eigen::VectorXd percentage_var_contribution;
};

[[nodiscard]] RiskDecompositionResult compute_risk_decomposition(
    const std::vector<std::string>& asset_names,
    const Eigen::VectorXd& mean_returns,
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights,
    double portfolio_value,
    double confidence_level = 0.95,
    int horizon_days = 1);

}