#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <vector>

namespace risk_analytics {

enum class DataSourceType {
    Historical,
    Synthetic
};

enum class ReturnType {
    Simple,
    Log
};

struct MarketData {
    std::vector<std::string> dates;
    std::vector<std::string> asset_names;
    Eigen::MatrixXd prices;
    DataSourceType source_type{DataSourceType::Historical};

    [[nodiscard]] std::size_t num_observations() const noexcept {
        return dates.size();
    }

    [[nodiscard]] std::size_t num_assets() const noexcept {
        return asset_names.size();
    }
};

struct CovarianceDiagnostics {
    bool is_symmetric{false};
    bool is_positive_definite{false};
    bool is_positive_semidefinite{false};
    double min_eigenvalue{0.0};
    double max_eigenvalue{0.0};
    double condition_number{0.0};
};

struct StatisticalSummary {
    Eigen::VectorXd mean_returns;
    Eigen::VectorXd asset_volatilities;
    Eigen::MatrixXd covariance_matrix;
    Eigen::MatrixXd correlation_matrix;
    CovarianceDiagnostics covariance_diagnostics;
    bool has_zero_volatility_assets{false};
};

}