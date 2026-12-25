#include "risk_analytics/monte_carlo.hpp"
#include "risk_analytics/risk_metrics.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {

using namespace risk_analytics;

TEST(CholeskyTest, FactorsValidPositiveDefiniteMatrix) {
    Eigen::Matrix3d cov;
    cov << 0.0004, 0.0001, 0.00005,
           0.0001, 0.0009, 0.00015,
           0.00005, 0.00015, 0.000625;

    const CholeskyResult res = compute_cholesky_factor(cov);
    EXPECT_FALSE(res.was_regularized);
    EXPECT_GT(res.min_eigenvalue_before, 0.0);

    const Eigen::MatrixXd reconstructed = res.lower_factor * res.lower_factor.transpose();
    EXPECT_TRUE(reconstructed.isApprox(cov, 1e-12));
}

TEST(CholeskyTest, RegularizesSingularPositiveSemidefiniteMatrix) {
    Eigen::Matrix2d singular;
    singular << 0.0004, 0.0002,
                0.0002, 0.0001;

    const CholeskyResult res = compute_cholesky_factor(singular, 1e-9);
    EXPECT_TRUE(res.was_regularized);
    EXPECT_NEAR(res.min_eigenvalue_before, 0.0, 1e-12);

    const Eigen::MatrixXd reconstructed = res.lower_factor * res.lower_factor.transpose();
    EXPECT_NEAR((reconstructed - singular).norm(), 1e-9, 1e-12);
}

TEST(CholeskyTest, RejectsSignificantlyIndefiniteMatrix) {
    Eigen::Matrix2d indefinite;
    indefinite << 0.01, 0.05,
                  0.05, 0.01;
    EXPECT_THROW(static_cast<void>(compute_cholesky_factor(indefinite)), std::invalid_argument);
}

TEST(MonteCarloTest, ConvergesToAnalyticalParametricVarAndEs) {
    Eigen::Vector3d mean;
    mean << 0.0004, 0.0006, 0.0003;

    Eigen::Matrix3d cov;
    cov << 0.0004, 0.00015, 0.00008,
           0.00015, 0.0009, 0.00012,
           0.00008, 0.00012, 0.000225;

    Eigen::Vector3d weights;
    weights << 0.4, 0.35, 0.25;

    const double portfolio_value = 1000000.0;
    const std::vector<double> levels{0.95, 0.99};

    MonteCarloConfig cfg;
    cfg.num_scenarios = 200000;
    cfg.horizon_days = 10;
    cfg.seed = 20261226ULL;
    cfg.num_threads = 4;

    const MonteCarloResult mc = run_monte_carlo_simulation(
        mean, cov, weights, portfolio_value, levels, cfg);

    ASSERT_EQ(mc.risk_measures.size(), 2u);
    EXPECT_FALSE(mc.covariance_regularized);
    EXPECT_EQ(mc.risk_measures[0].horizon_days, 10);

    const RiskMeasure p95 = compute_parametric_var_es(mean, cov, weights, 0.95, portfolio_value, 10);
    const RiskMeasure p99 = compute_parametric_var_es(mean, cov, weights, 0.99, portfolio_value, 10);

    EXPECT_NEAR(mc.risk_measures[0].var_return, p95.var_return, p95.var_return * 0.015);
    EXPECT_NEAR(mc.risk_measures[0].es_return, p95.es_return, p95.es_return * 0.015);
    EXPECT_NEAR(mc.risk_measures[1].var_return, p99.var_return, p99.var_return * 0.02);
    EXPECT_NEAR(mc.risk_measures[1].es_return, p99.es_return, p99.es_return * 0.025);
    EXPECT_GE(mc.risk_measures[1].es_return, mc.risk_measures[1].var_return);
}

TEST(MonteCarloTest, SerialAndParallelProduceIdenticalResults) {
    Eigen::Vector2d mean;
    mean << 0.0005, 0.0002;

    Eigen::Matrix2d cov;
    cov << 0.0004, 0.0001,
           0.0001, 0.000225;

    Eigen::Vector2d weights;
    weights << 0.6, 0.4;

    MonteCarloConfig serial_cfg;
    serial_cfg.num_scenarios = 25000;
    serial_cfg.horizon_days = 1;
    serial_cfg.seed = 123456789ULL;
    serial_cfg.num_threads = 1;
    serial_cfg.store_simulated_returns = true;

    MonteCarloConfig parallel_cfg = serial_cfg;
    parallel_cfg.num_threads = 4;

    const MonteCarloResult serial = run_monte_carlo_simulation(
        mean, cov, weights, 500000.0, {0.95, 0.99}, serial_cfg);
    const MonteCarloResult parallel = run_monte_carlo_simulation(
        mean, cov, weights, 500000.0, {0.95, 0.99}, parallel_cfg);

    EXPECT_EQ(serial.threads_used, 1);
    EXPECT_EQ(parallel.threads_used, 4);
    EXPECT_DOUBLE_EQ(serial.simulated_mean_return, parallel.simulated_mean_return);
    EXPECT_DOUBLE_EQ(serial.simulated_volatility, parallel.simulated_volatility);
    EXPECT_DOUBLE_EQ(serial.risk_measures[0].var_return, parallel.risk_measures[0].var_return);
    EXPECT_DOUBLE_EQ(serial.risk_measures[0].es_return, parallel.risk_measures[0].es_return);
    EXPECT_DOUBLE_EQ(serial.risk_measures[1].var_return, parallel.risk_measures[1].var_return);
    EXPECT_DOUBLE_EQ(serial.risk_measures[1].es_return, parallel.risk_measures[1].es_return);
    ASSERT_EQ(serial.simulated_returns.size(), parallel.simulated_returns.size());
    EXPECT_TRUE(serial.simulated_returns.isApprox(parallel.simulated_returns, 0.0));
}

TEST(MonteCarloTest, DifferentSeedsProduceDistinctSamples) {
    Eigen::Vector2d mean;
    mean << 0.0, 0.0;
    Eigen::Matrix2d cov = Eigen::Matrix2d::Identity() * 0.0004;
    Eigen::Vector2d weights;
    weights << 0.5, 0.5;

    MonteCarloConfig cfg1;
    cfg1.num_scenarios = 10000;
    cfg1.seed = 11ULL;
    cfg1.num_threads = 2;

    MonteCarloConfig cfg2 = cfg1;
    cfg2.seed = 99ULL;

    const MonteCarloResult r1 = run_monte_carlo_simulation(mean, cov, weights, 100000.0, {0.95}, cfg1);
    const MonteCarloResult r2 = run_monte_carlo_simulation(mean, cov, weights, 100000.0, {0.95}, cfg2);

    EXPECT_NE(r1.simulated_mean_return, r2.simulated_mean_return);
}

TEST(MonteCarloTest, RunsWithSingularCovarianceViaRegularization) {
    Eigen::Vector2d mean;
    mean << 0.0003, 0.0003;

    Eigen::Matrix2d singular;
    singular << 0.0004, 0.0002,
                0.0002, 0.0001;

    Eigen::Vector2d weights;
    weights << 0.5, 0.5;

    MonteCarloConfig cfg;
    cfg.num_scenarios = 20000;
    cfg.seed = 77ULL;
    cfg.num_threads = 2;

    const MonteCarloResult res = run_monte_carlo_simulation(mean, singular, weights, 1000000.0, {0.95}, cfg);
    EXPECT_TRUE(res.covariance_regularized);
    EXPECT_GT(res.risk_measures[0].var_amount, 0.0);
}

TEST(MonteCarloTest, RejectsInvalidInputs) {
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    Eigen::Matrix2d cov = Eigen::Matrix2d::Identity() * 0.0004;
    Eigen::Vector2d weights;
    weights << 0.5, 0.5;

    MonteCarloConfig bad_scenarios;
    bad_scenarios.num_scenarios = 0;
    EXPECT_THROW(
        static_cast<void>(run_monte_carlo_simulation(mean, cov, weights, 100000.0, {0.95}, bad_scenarios)),
        std::invalid_argument);

    EXPECT_THROW(
        static_cast<void>(run_monte_carlo_simulation(mean, cov, weights, 100000.0, {}, MonteCarloConfig{})),
        std::invalid_argument);

    Eigen::Vector3d bad_weights = Eigen::Vector3d::Ones() / 3.0;
    EXPECT_THROW(
        static_cast<void>(run_monte_carlo_simulation(mean, cov, bad_weights, 100000.0, {0.95}, MonteCarloConfig{})),
        std::invalid_argument);
}

}