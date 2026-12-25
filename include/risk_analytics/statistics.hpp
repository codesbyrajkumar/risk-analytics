#pragma once

#include "risk_analytics/portfolio.hpp"
#include "risk_analytics/types.hpp"

#include <Eigen/Dense>

namespace risk_analytics {

[[nodiscard]] Eigen::MatrixXd compute_asset_returns(
    const Eigen::MatrixXd& prices,
    ReturnType return_type = ReturnType::Simple);

[[nodiscard]] Eigen::VectorXd compute_portfolio_returns(
    const Eigen::MatrixXd& asset_returns,
    const Eigen::VectorXd& weights);

[[nodiscard]] Eigen::VectorXd compute_mean_returns(const Eigen::MatrixXd& asset_returns);

[[nodiscard]] Eigen::MatrixXd compute_covariance_matrix(const Eigen::MatrixXd& asset_returns);

[[nodiscard]] Eigen::VectorXd compute_asset_volatilities(const Eigen::MatrixXd& covariance_matrix);

[[nodiscard]] Eigen::MatrixXd compute_correlation_matrix(
    const Eigen::MatrixXd& covariance_matrix,
    bool* has_zero_volatility_assets = nullptr);

[[nodiscard]] CovarianceDiagnostics diagnose_covariance(
    const Eigen::MatrixXd& covariance_matrix,
    double tolerance = 1e-12);

[[nodiscard]] Eigen::MatrixXd regularize_covariance(
    const Eigen::MatrixXd& covariance_matrix,
    double min_eigenvalue = 1e-10);

[[nodiscard]] StatisticalSummary compute_statistics(const Eigen::MatrixXd& asset_returns);

[[nodiscard]] double compute_portfolio_expected_return(
    const Eigen::VectorXd& mean_returns,
    const Eigen::VectorXd& weights);

[[nodiscard]] double compute_portfolio_variance(
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights);

[[nodiscard]] double compute_portfolio_volatility(
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights);

}