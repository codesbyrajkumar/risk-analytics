#include "risk_analytics/backtesting.hpp"
#include "risk_analytics/monte_carlo.hpp"
#include "risk_analytics/statistics.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {

using namespace risk_analytics;

TEST(StudentTMonteCarloTest, PreservesVolatilityAndProducesHeavier99TailThanGaussian) {
    Eigen::Vector3d mean;
    mean << 0.0003, 0.0004, 0.0002;
    Eigen::Matrix3d cov;
    cov << 0.0004, 0.00015, 0.00008,
           0.00015, 0.0009, 0.00012,
           0.00008, 0.00012, 0.000225;
    Eigen::Vector3d weights;
    weights << 0.4, 0.35, 0.25;

    const double target_vol = compute_portfolio_volatility(cov, weights);

    MonteCarloConfig gauss_cfg;
    gauss_cfg.num_scenarios = 200000;
    gauss_cfg.seed = 20261226ULL;
    gauss_cfg.num_threads = 4;
    gauss_cfg.distribution = SimulationDistribution::Gaussian;

    MonteCarloConfig t_cfg = gauss_cfg;
    t_cfg.distribution = SimulationDistribution::StudentT;
    t_cfg.student_t_df = 4.0;

    const MonteCarloResult g_res = run_monte_carlo_simulation(
        mean, cov, weights, 1000000.0, {0.95, 0.99}, gauss_cfg);
    const MonteCarloResult t_res = run_monte_carlo_simulation(
        mean, cov, weights, 1000000.0, {0.95, 0.99}, t_cfg);

    EXPECT_NEAR(t_res.simulated_volatility, target_vol, target_vol * 0.03);
    EXPECT_GT(t_res.risk_measures[1].var_amount, g_res.risk_measures[1].var_amount);
    EXPECT_GT(t_res.risk_measures[1].es_amount, g_res.risk_measures[1].es_amount * 1.15);
}

TEST(StudentTMonteCarloTest, SerialAndParallelBitIdenticalAndRejectsInvalidDf) {
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    Eigen::Matrix2d cov = Eigen::Matrix2d::Identity() * 0.0004;
    Eigen::Vector2d weights;
    weights << 0.5, 0.5;

    MonteCarloConfig serial_cfg;
    serial_cfg.num_scenarios = 30000;
    serial_cfg.seed = 999ULL;
    serial_cfg.num_threads = 1;
    serial_cfg.distribution = SimulationDistribution::StudentT;
    serial_cfg.student_t_df = 5.0;

    MonteCarloConfig parallel_cfg = serial_cfg;
    parallel_cfg.num_threads = 4;

    const MonteCarloResult s = run_monte_carlo_simulation(mean, cov, weights, 500000.0, {0.99}, serial_cfg);
    const MonteCarloResult p = run_monte_carlo_simulation(mean, cov, weights, 500000.0, {0.99}, parallel_cfg);

    EXPECT_DOUBLE_EQ(s.risk_measures[0].var_return, p.risk_measures[0].var_return);
    EXPECT_DOUBLE_EQ(s.risk_measures[0].es_return, p.risk_measures[0].es_return);

    MonteCarloConfig bad_df = serial_cfg;
    bad_df.student_t_df = 2.0;
    EXPECT_THROW(
        static_cast<void>(run_monte_carlo_simulation(mean, cov, weights, 500000.0, {0.99}, bad_df)),
        std::invalid_argument);
}

TEST(ChristoffersenTest, RejectsClusteredExceptionsEvenWhenKupiecPasses) {
    std::vector<bool> clustered(200u, false);
    for (std::size_t i = 50u; i < 60u; ++i) {
        clustered[i] = true;
    }

    const KupiecTestResult kupiec = compute_kupiec_pof_test(200u, 10u, 0.95);
    const ChristoffersenTestResult christ = compute_christoffersen_test(clustered, 0.95);

    EXPECT_FALSE(kupiec.reject_null_at_5pct);
    EXPECT_EQ(christ.n11, 9u);
    EXPECT_EQ(christ.n01, 1u);
    EXPECT_GT(christ.lr_independence, 20.0);
    EXPECT_TRUE(christ.reject_independence_at_5pct);
    EXPECT_TRUE(christ.reject_conditional_coverage_at_5pct);
    EXPECT_NEAR(christ.lr_conditional_coverage, kupiec.lr_statistic + christ.lr_independence, 1e-12);
}

TEST(ChristoffersenTest, PassesWellSpacedExceptions) {
    std::vector<bool> spaced(200u, false);
    for (std::size_t i = 10u; i < 200u; i += 20u) {
        spaced[i] = true;
    }

    const ChristoffersenTestResult christ = compute_christoffersen_test(spaced, 0.95);
    EXPECT_EQ(christ.n11, 0u);
    EXPECT_FALSE(christ.reject_independence_at_5pct);
    EXPECT_FALSE(christ.reject_conditional_coverage_at_5pct);
    EXPECT_NEAR(christ.p_value_conditional_coverage, std::exp(-0.5 * christ.lr_conditional_coverage), 1e-12);
}

}