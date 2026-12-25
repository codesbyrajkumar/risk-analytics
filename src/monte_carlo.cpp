#include "risk_analytics/monte_carlo.hpp"

#include "risk_analytics/statistics.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <random>
#include <stdexcept>

namespace risk_analytics {

namespace {

constexpr std::size_t kChunkSize = 4096;
constexpr double kIndefiniteTolerance = -1e-6;

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::uint64_t derive_chunk_seed(std::uint64_t base_seed, std::uint64_t chunk_index) noexcept {
    return splitmix64(base_seed ^ splitmix64(chunk_index + 1ULL));
}

}

CholeskyResult compute_cholesky_factor(
    const Eigen::MatrixXd& covariance_matrix,
    double regularization_floor) {
    if (covariance_matrix.rows() == 0 || covariance_matrix.rows() != covariance_matrix.cols()) {
        throw std::invalid_argument("Covariance matrix must be non-empty and square");
    }
    if (!covariance_matrix.allFinite()) {
        throw std::invalid_argument("Covariance matrix contains non-finite values");
    }
    if (!std::isfinite(regularization_floor) || regularization_floor <= 0.0) {
        throw std::invalid_argument("Cholesky regularization floor must be strictly positive");
    }

    const Eigen::MatrixXd sym = 0.5 * (covariance_matrix + covariance_matrix.transpose());
    const CovarianceDiagnostics diag = diagnose_covariance(sym);

    if (diag.min_eigenvalue < kIndefiniteTolerance) {
        throw std::invalid_argument("Covariance matrix is significantly indefinite and cannot be factored");
    }

    CholeskyResult result;
    result.min_eigenvalue_before = diag.min_eigenvalue;

    const Eigen::LLT<Eigen::MatrixXd> direct_llt(sym);
    if (direct_llt.info() == Eigen::Success && diag.min_eigenvalue > 0.0) {
        result.lower_factor = direct_llt.matrixL();
        result.was_regularized = false;
        return result;
    }

    const Eigen::MatrixXd regularized = regularize_covariance(sym, regularization_floor);
    const Eigen::LLT<Eigen::MatrixXd> reg_llt(regularized);
    if (reg_llt.info() != Eigen::Success) {
        throw std::runtime_error("Cholesky decomposition failed even after spectral regularization");
    }

    result.lower_factor = reg_llt.matrixL();
    result.was_regularized = true;
    return result;
}

MonteCarloResult run_monte_carlo_simulation(
    const Eigen::VectorXd& mean_returns,
    const Eigen::MatrixXd& covariance_matrix,
    const Eigen::VectorXd& weights,
    double portfolio_value,
    const std::vector<double>& confidence_levels,
    const MonteCarloConfig& config) {
    if (config.num_scenarios == 0) {
        throw std::invalid_argument("Monte Carlo num_scenarios must be at least 1");
    }
    if (config.horizon_days < 1) {
        throw std::invalid_argument("Monte Carlo horizon_days must be at least 1");
    }
    if (!std::isfinite(portfolio_value) || portfolio_value <= 0.0) {
        throw std::invalid_argument("Portfolio value must be finite and strictly positive");
    }
    if (confidence_levels.empty()) {
        throw std::invalid_argument("At least one confidence level must be provided");
    }
    if (mean_returns.size() == 0 || mean_returns.size() != weights.size() ||
        covariance_matrix.rows() != mean_returns.size() ||
        covariance_matrix.cols() != mean_returns.size()) {
        throw std::invalid_argument("Dimension mismatch among mean_returns, covariance_matrix, and weights");
    }
    if (!mean_returns.allFinite() || !weights.allFinite()) {
        throw std::invalid_argument("Mean returns and weights must be finite");
    }
    if (config.distribution == SimulationDistribution::StudentT &&
        (!std::isfinite(config.student_t_df) || config.student_t_df <= 2.0)) {
        throw std::invalid_argument("Student-t degrees of freedom must be finite and strictly greater than 2");
    }

    const CholeskyResult cholesky = compute_cholesky_factor(
        covariance_matrix,
        config.cholesky_regularization_floor);

    const Eigen::Index num_assets = mean_returns.size();
    const double h = static_cast<double>(config.horizon_days);
    const double sqrt_h = std::sqrt(h);

    const Eigen::RowVectorXd scaled_mean = (mean_returns * h).transpose();
    const Eigen::MatrixXd scaled_lower_t = (cholesky.lower_factor * sqrt_h).transpose();

    const bool use_student_t = (config.distribution == SimulationDistribution::StudentT);
    const double df = config.student_t_df;
    const double df_minus_2 = df - 2.0;

    const int max_threads = std::max(1, omp_get_max_threads());
    const int threads_used = (config.num_threads > 0) ? config.num_threads : max_threads;

    Eigen::VectorXd simulated_returns(static_cast<Eigen::Index>(config.num_scenarios));
    const std::int64_t num_chunks =
        static_cast<std::int64_t>((config.num_scenarios + kChunkSize - 1u) / kChunkSize);

#pragma omp parallel if (threads_used > 1) num_threads(threads_used)
    {
        Eigen::MatrixXd z_block(static_cast<Eigen::Index>(kChunkSize), num_assets);
        Eigen::MatrixXd asset_returns_block(static_cast<Eigen::Index>(kChunkSize), num_assets);

#pragma omp for schedule(static)
        for (std::int64_t chunk = 0; chunk < num_chunks; ++chunk) {
            const std::size_t start = static_cast<std::size_t>(chunk) * kChunkSize;
            const std::size_t count = std::min(kChunkSize, config.num_scenarios - start);
            const Eigen::Index block_rows = static_cast<Eigen::Index>(count);

            std::mt19937_64 rng(derive_chunk_seed(config.seed, static_cast<std::uint64_t>(chunk)));
            std::normal_distribution<double> normal(0.0, 1.0);
            std::chi_squared_distribution<double> chi_sq(use_student_t ? df : 3.0);

            for (Eigen::Index r = 0; r < block_rows; ++r) {
                const double scale = use_student_t ? std::sqrt(df_minus_2 / chi_sq(rng)) : 1.0;
                for (Eigen::Index c = 0; c < num_assets; ++c) {
                    z_block(r, c) = normal(rng) * scale;
                }
            }

            asset_returns_block.topRows(block_rows).noalias() =
                z_block.topRows(block_rows) * scaled_lower_t;
            asset_returns_block.topRows(block_rows).rowwise() += scaled_mean;

            simulated_returns.segment(static_cast<Eigen::Index>(start), block_rows).noalias() =
                asset_returns_block.topRows(block_rows) * weights;
        }
    }

    const double mean_sim = simulated_returns.mean();
    double vol_sim = 0.0;
    if (simulated_returns.size() > 1) {
        const Eigen::VectorXd centered = simulated_returns.array() - mean_sim;
        const double var_sim =
            centered.squaredNorm() / static_cast<double>(simulated_returns.size() - 1);
        vol_sim = std::sqrt(std::max(0.0, var_sim));
    }

    MonteCarloResult result;
    result.num_scenarios = config.num_scenarios;
    result.horizon_days = config.horizon_days;
    result.seed = config.seed;
    result.threads_used = threads_used;
    result.covariance_regularized = cholesky.was_regularized;
    result.distribution = config.distribution;
    result.student_t_df = use_student_t ? df : 0.0;
    result.simulated_mean_return = mean_sim;
    result.simulated_volatility = vol_sim;

    result.risk_measures.reserve(confidence_levels.size());
    for (const double alpha : confidence_levels) {
        RiskMeasure measure = compute_empirical_var_es(simulated_returns, alpha, portfolio_value, 1);
        measure.horizon_days = config.horizon_days;
        result.risk_measures.push_back(measure);
    }

    if (config.store_simulated_returns) {
        result.simulated_returns = std::move(simulated_returns);
    }

    return result;
}

}