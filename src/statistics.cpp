#include "risk_analytics/statistics.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace risk_analytics {

namespace {

constexpr double kZeroVolThreshold = 1e-15;

void validate_returns_matrix(const Eigen::MatrixXd& asset_returns, Eigen::Index min_rows) {
    if (asset_returns.rows() < min_rows || asset_returns.cols() < 1) {
        throw std::invalid_argument("Insufficient observations or assets in returns matrix");
    }
    if (!asset_returns.allFinite()) {
        throw std::invalid_argument("Returns matrix contains non-finite values");
    }
}

void validate_square_matrix(const Eigen::MatrixXd& mat) {
    if (mat.rows() == 0 || mat.rows() != mat.cols()) {
        throw std::invalid_argument("Matrix must be non-empty and square");
    }
    if (!mat.allFinite()) {
        throw std::invalid_argument("Matrix contains non-finite values");
    }
}

}

Eigen::MatrixXd compute_asset_returns(const Eigen::MatrixXd& prices, ReturnType return_type) {
    if (prices.rows() < 2 || prices.cols() < 1) {
        throw std::invalid_argument("Price matrix must have at least 2 rows and 1 column");
    }
    if (!prices.allFinite() || (prices.array() <= 0.0).any()) {
        throw std::invalid_argument("Price matrix must contain strictly positive finite values");
    }

    const Eigen::Index num_returns = prices.rows() - 1;
    const auto prev = prices.topRows(num_returns).array();
    const auto curr = prices.bottomRows(num_returns).array();

    if (return_type == ReturnType::Simple) {
        return ((curr - prev) / prev).matrix();
    }
    return (curr / prev).log().matrix();
}

Eigen::VectorXd compute_portfolio_returns(
    const Eigen::MatrixXd& asset_returns,
    const Eigen::VectorXd& weights) {
    validate_returns_matrix(asset_returns, 1);
    if (weights.size() != asset_returns.cols()) {
        throw std::invalid_argument("Weights dimension does not match number of assets");
    }
    if (!weights.allFinite()) {
        throw std::invalid_argument("Weights contain non-finite values");
    }
    return asset_returns * weights;
}

Eigen::VectorXd compute_mean_returns(const Eigen::MatrixXd& asset_returns) {
    validate_returns_matrix(asset_returns, 1);
    return asset_returns.colwise().mean().transpose();
}

Eigen::MatrixXd compute_covariance_matrix(const Eigen::MatrixXd& asset_returns) {
    validate_returns_matrix(asset_returns, 2);

    const Eigen::RowVectorXd mean = asset_returns.colwise().mean();
    const Eigen::MatrixXd centered = asset_returns.rowwise() - mean;
    const double denom = static_cast<double>(asset_returns.rows() - 1);

    Eigen::MatrixXd cov = (centered.transpose() * centered) / denom;
    cov = 0.5 * (cov + cov.transpose());
    return cov;
}

Eigen::VectorXd compute_asset_volatilities(const Eigen::MatrixXd& covariance_matrix) {
    validate_square_matrix(covariance_matrix);

    const Eigen::VectorXd diag = covariance_matrix.diagonal();
    Eigen::VectorXd vols(diag.size());
    for (Eigen::Index i = 0; i < diag.size(); ++i) {
        if (diag(i) < -1e-12) {
            throw std::invalid_argument("Covariance matrix has significantly negative diagonal variance");
        }
        vols(i) = std::sqrt(std::max(0.0, diag(i)));
    }
    return vols;
}

Eigen::MatrixXd compute_correlation_matrix(
    const Eigen::MatrixXd& covariance_matrix,
    bool* has_zero_volatility_assets) {
    validate_square_matrix(covariance_matrix);

    const Eigen::VectorXd vols = compute_asset_volatilities(covariance_matrix);
    const Eigen::Index n = covariance_matrix.rows();
    Eigen::MatrixXd corr = Eigen::MatrixXd::Identity(n, n);
    bool zero_vol_detected = false;

    for (Eigen::Index i = 0; i < n; ++i) {
        if (vols(i) <= kZeroVolThreshold) {
            zero_vol_detected = true;
            continue;
        }
        for (Eigen::Index j = i + 1; j < n; ++j) {
            if (vols(j) <= kZeroVolThreshold) {
                zero_vol_detected = true;
                continue;
            }
            const double raw = covariance_matrix(i, j) / (vols(i) * vols(j));
            const double clamped = std::clamp(raw, -1.0, 1.0);
            corr(i, j) = clamped;
            corr(j, i) = clamped;
        }
    }

    if (has_zero_volatility_assets != nullptr) {
        *has_zero_volatility_assets = zero_vol_detected;
    }

    return corr;
}

CovarianceDiagnostics diagnose_covariance(const Eigen::MatrixXd& covariance_matrix, double tolerance) {
    validate_square_matrix(covariance_matrix);

    CovarianceDiagnostics diag;
    const double asymmetry = (covariance_matrix - covariance_matrix.transpose()).cwiseAbs().maxCoeff();
    diag.is_symmetric = asymmetry <= tolerance;

    const Eigen::MatrixXd sym = 0.5 * (covariance_matrix + covariance_matrix.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(sym);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigenvalue decomposition failed while diagnosing covariance matrix");
    }

    const Eigen::VectorXd eigenvalues = solver.eigenvalues();
    diag.min_eigenvalue = eigenvalues.minCoeff();
    diag.max_eigenvalue = eigenvalues.maxCoeff();
    diag.is_positive_definite = diag.is_symmetric && (diag.min_eigenvalue > tolerance);
    diag.is_positive_semidefinite = diag.is_symmetric && (diag.min_eigenvalue >= -tolerance);

    if (diag.min_eigenvalue > tolerance) {
        diag.condition_number = diag.max_eigenvalue / diag.min_eigenvalue;
    } else {
        diag.condition_number = std::numeric_limits<double>::infinity();
    }

    return diag;
}

Eigen::MatrixXd regularize_covariance(const Eigen::MatrixXd& covariance_matrix, double min_eigenvalue) {
    validate_square_matrix(covariance_matrix);
    if (!std::isfinite(min_eigenvalue) || min_eigenvalue <= 0.0) {
        throw std::invalid_argument("Regularization min_eigenvalue must be strictly positive");
    }

    const Eigen::MatrixXd sym = 0.5 * (covariance_matrix + covariance_matrix.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(sym);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigenvalue decomposition failed during covariance regularization");
    }

    const Eigen::VectorXd clipped = solver.eigenvalues().cwiseMax(min_eigenvalue);
    Eigen::MatrixXd regularized =
        solver.eigenvectors() * clipped.asDiagonal() * solver.eigenvectors().transpose();
    regularized = 0.5 * (regularized + regularized.transpose());
    return regularized;
}

StatisticalSummary compute_statistics(const Eigen::MatrixXd& asset_returns) {
    StatisticalSummary summary;
    summary.mean_returns = compute_mean_returns(asset_returns);
    summary.covariance_matrix = compute_covariance_matrix(asset_returns);
    summary.asset_volatilities = compute_asset_volatilities(summary.covariance_matrix);
    summary.correlation_matrix = compute_correlation_matrix(
        summary.covariance_matrix,
        &summary.has_zero_volatility_assets);
    summary.covariance_diagnostics = diagnose_covariance(summary.covariance_matrix);
    return summary;
}

double compute_portfolio_expected_return(
    const Eigen::VectorXd& mean_returns,
    const Eigen::VectorXd& weights) {
    if (mean_returns.size() == 0 || mean_returns.size() != weights.size()) {
        throw std::invalid_argument("Dimension mismatch in portfolio expected return");
    }
    if (!mean_returns.allFinite() || !weights.allFinite()) {
        throw std::invalid_argument("Non-finite inputs in portfolio expected return");
    }
    return weights.dot(mean_returns);
}

double compute_portfolio_variance(
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights) {
    validate_square_matrix(covariance_matrix);
    if (weights.size() != covariance_matrix.rows()) {
        throw std::invalid_argument("Dimension mismatch in portfolio variance");
    }
    if (!weights.allFinite()) {
        throw std::invalid_argument("Non-finite weights in portfolio variance");
    }
    const double variance = weights.transpose() * covariance_matrix * weights;
    if (variance < -1e-12) {
        throw std::invalid_argument("Portfolio variance is significantly negative (invalid covariance)");
    }
    return std::max(0.0, variance);
}

double compute_portfolio_volatility(
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights) {
    return std::sqrt(compute_portfolio_variance(covariance_matrix, weights));
}

}