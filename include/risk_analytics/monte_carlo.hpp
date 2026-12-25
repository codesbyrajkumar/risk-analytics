#pragma once

#include "risk_analytics/risk_metrics.hpp"

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace risk_analytics {

enum class SimulationDistribution {
    Gaussian,
    StudentT
};

struct CholeskyResult {
    Eigen::MatrixXd lower_factor;
    bool was_regularized{false};
    double min_eigenvalue_before{0.0};
};

struct MonteCarloConfig {
    std::size_t num_scenarios{100000};
    int horizon_days{1};
    std::uint64_t seed{42};
    int num_threads{0};
    double cholesky_regularization_floor{1e-10};
    bool store_simulated_returns{false};
    SimulationDistribution distribution{SimulationDistribution::Gaussian};
    double student_t_df{5.0};
};

struct MonteCarloResult {
    std::size_t num_scenarios{0};
    int horizon_days{1};
    std::uint64_t seed{0};
    int threads_used{1};
    bool covariance_regularized{false};
    SimulationDistribution distribution{SimulationDistribution::Gaussian};
    double student_t_df{0.0};
    double simulated_mean_return{0.0};
    double simulated_volatility{0.0};
    std::vector<RiskMeasure> risk_measures;
    Eigen::VectorXd simulated_returns;
};

[[nodiscard]] CholeskyResult compute_cholesky_factor(
    const Eigen::MatrixXd& covariance_matrix,
    double regularization_floor = 1e-10);

[[nodiscard]] MonteCarloResult run_monte_carlo_simulation(
    const Eigen::VectorXd& mean_returns,
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights,
    double portfolio_value,
    const std::vector<double>& confidence_levels,
    const MonteCarloConfig& config = {});

}