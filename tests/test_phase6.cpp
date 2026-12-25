#include "risk_analytics/backtesting.hpp"
#include "risk_analytics/csv_loader.hpp"
#include "risk_analytics/monte_carlo.hpp"
#include "risk_analytics/portfolio.hpp"
#include "risk_analytics/risk_decomposition.hpp"
#include "risk_analytics/risk_metrics.hpp"
#include "risk_analytics/statistics.hpp"
#include "risk_analytics/stress_testing.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace risk_analytics;

TEST(NumericalValidationTest, EndToEndAnalyticalTwoAssetVerification) {
    std::istringstream csv(
        "Date,ASSET_A,ASSET_B\n"
        "2025-01-01,100.0,200.0\n"
        "2025-01-02,102.0,202.0\n"
        "2025-01-03,99.96,206.04\n"
        "2025-01-06,103.9584,201.9192\n"
        "2025-01-07,101.879232,205.957584\n"
        "2025-01-08,105.95440128,208.01715984\n");

    const MarketData data = parse_market_data_csv(csv, DataSourceType::Synthetic);
    Eigen::Vector2d weights;
    weights << 0.6, 0.4;
    const Portfolio portfolio = Portfolio::from_weights({"ASSET_A", "ASSET_B"}, weights, 1000000.0);
    const MarketData aligned = portfolio.extract_aligned_market_data(data);

    const Eigen::MatrixXd asset_returns = compute_asset_returns(aligned.prices, ReturnType::Simple);
    const StatisticalSummary stats = compute_statistics(asset_returns);

    const double expected_mu_a = (0.02 - 0.02 + 0.04 - 0.02 + 0.04) / 5.0;
    const double expected_mu_b = (0.01 + 0.02 - 0.02 + 0.02 + 0.01) / 5.0;
    EXPECT_NEAR(stats.mean_returns(0), expected_mu_a, 1e-10);
    EXPECT_NEAR(stats.mean_returns(1), expected_mu_b, 1e-10);

    const double expected_port_mu = 0.6 * expected_mu_a + 0.4 * expected_mu_b;
    const double actual_port_mu = compute_portfolio_expected_return(stats.mean_returns, weights);
    EXPECT_NEAR(actual_port_mu, expected_port_mu, 1e-10);

    const RiskMeasure p95 = compute_parametric_var_es(
        stats.mean_returns, stats.covariance_matrix, weights, 0.95, portfolio.total_market_value(), 1);
    const RiskMeasure p99 = compute_parametric_var_es(
        stats.mean_returns, stats.covariance_matrix, weights, 0.99, portfolio.total_market_value(), 1);

    EXPECT_GT(p99.var_amount, p95.var_amount);
    EXPECT_GT(p99.es_amount, p99.var_amount);

    const RiskDecompositionResult decomp = compute_risk_decomposition(
        portfolio.asset_names(),
        stats.mean_returns,
        stats.covariance_matrix,
        weights,
        portfolio.total_market_value(),
        0.95,
        1);
    EXPECT_NEAR(decomp.component_var_amount_contribution.sum(), p95.var_amount, 1e-5);
}

TEST(NumericalValidationTest, MonetaryScaleInvarianceAndMonotonicity) {
    Eigen::Vector3d mean;
    mean << 0.0003, 0.0005, 0.0002;
    Eigen::Matrix3d cov;
    cov << 0.0004, 0.0001, 0.00005,
           0.0001, 0.0009, 0.0001,
           0.00005, 0.0001, 0.000225;
    Eigen::Vector3d weights;
    weights << 0.4, 0.4, 0.2;

    MonteCarloConfig cfg;
    cfg.num_scenarios = 50000;
    cfg.horizon_days = 1;
    cfg.seed = 424242ULL;
    cfg.num_threads = 2;

    const MonteCarloResult base = run_monte_carlo_simulation(
        mean, cov, weights, 500000.0, {0.90, 0.95, 0.99}, cfg);
    const MonteCarloResult doubled = run_monte_carlo_simulation(
        mean, cov, weights, 1000000.0, {0.90, 0.95, 0.99}, cfg);

    ASSERT_EQ(base.risk_measures.size(), 3u);
    EXPECT_LE(base.risk_measures[0].var_return, base.risk_measures[1].var_return);
    EXPECT_LE(base.risk_measures[1].var_return, base.risk_measures[2].var_return);

    for (std::size_t i = 0; i < 3u; ++i) {
        EXPECT_GE(base.risk_measures[i].es_return, base.risk_measures[i].var_return);
        EXPECT_NEAR(doubled.risk_measures[i].var_amount, 2.0 * base.risk_measures[i].var_amount, 1e-6);
        EXPECT_NEAR(doubled.risk_measures[i].es_amount, 2.0 * base.risk_measures[i].es_amount, 1e-6);
    }
}

TEST(NumericalValidationTest, LongShortPortfolioAndNearSingularCovariance) {
    Eigen::Vector2d weights;
    weights << 1.3, -0.3;
    const Portfolio long_short = Portfolio::from_weights({"LONG_EQ", "SHORT_EQ"}, weights, 1000000.0);
    EXPECT_NEAR(long_short.weights().sum(), 1.0, 1e-12);

    Eigen::Vector2d mean;
    mean << 0.0006, 0.0004;

    Eigen::Matrix2d near_singular;
    near_singular << 0.0004, 0.000399999,
                     0.000399999, 0.0004;

    const CovarianceDiagnostics diag = diagnose_covariance(near_singular);
    EXPECT_TRUE(diag.is_positive_definite);
    EXPECT_GT(diag.condition_number, 1e5);

    MonteCarloConfig cfg;
    cfg.num_scenarios = 30000;
    cfg.seed = 9001ULL;
    cfg.num_threads = 2;

    const MonteCarloResult mc = run_monte_carlo_simulation(
        mean, near_singular, long_short.weights(), long_short.total_market_value(), {0.95, 0.99}, cfg);
    const RiskMeasure param = compute_parametric_var_es(
        mean, near_singular, long_short.weights(), 0.95, long_short.total_market_value(), 1);

    EXPECT_TRUE(std::isfinite(mc.risk_measures[0].var_amount));
    EXPECT_NEAR(mc.risk_measures[0].var_return, param.var_return, param.var_return * 0.03);
}

TEST(NumericalValidationTest, LogAndSimpleReturnsGiveIdenticalHistoricalStressWealth) {
    Eigen::MatrixXd prices(5, 2);
    prices << 100.0, 50.0,
               92.0, 48.0,
               85.0, 45.0,
               88.0, 46.0,
               91.0, 49.0;

    const Eigen::MatrixXd simple = compute_asset_returns(prices, ReturnType::Simple);
    const Eigen::MatrixXd log_ret = compute_asset_returns(prices, ReturnType::Log);

    Eigen::Vector2d weights;
    weights << 0.7, 0.3;
    const Portfolio portfolio = Portfolio::from_weights({"A", "B"}, weights, 250000.0);
    const std::vector<std::string> dates{"2025-02-01", "2025-02-02", "2025-02-03", "2025-02-04"};

    const StressTestResult s_simple = run_historical_stress_test(
        portfolio, dates, simple, {"Crash", "2025-02-01", "2025-02-04"}, ReturnType::Simple);
    const StressTestResult s_log = run_historical_stress_test(
        portfolio, dates, log_ret, {"Crash", "2025-02-01", "2025-02-04"}, ReturnType::Log);

    EXPECT_NEAR(s_simple.portfolio_return, s_log.portfolio_return, 1e-12);
    EXPECT_NEAR(s_simple.pnl_amount, s_log.pnl_amount, 1e-6);
    EXPECT_NEAR(s_simple.max_drawdown, s_log.max_drawdown, 1e-12);
}

TEST(NumericalValidationTest, CalibratedGaussianBacktestPassesKupiecTest) {
    std::mt19937_64 rng(20261226ULL);
    std::normal_distribution<double> dist(0.0002, 0.01);

    constexpr std::size_t n = 600u;
    std::vector<std::string> dates;
    dates.reserve(n);
    Eigen::VectorXd returns(static_cast<Eigen::Index>(n));

    for (std::size_t i = 0; i < n; ++i) {
        dates.push_back("D" + std::to_string(i));
        returns(static_cast<Eigen::Index>(i)) = dist(rng);
    }

    const BacktestResult hist = run_rolling_var_backtest(
        dates, returns, 250u, 0.95, BacktestMethod::Historical);
    const BacktestResult param = run_rolling_var_backtest(
        dates, returns, 250u, 0.95, BacktestMethod::Parametric);

    EXPECT_EQ(hist.kupiec.num_observations, 350u);
    EXPECT_EQ(param.kupiec.num_observations, 350u);
    EXPECT_FALSE(hist.kupiec.reject_null_at_5pct);
    EXPECT_FALSE(param.kupiec.reject_null_at_5pct);
}

TEST(NumericalValidationTest, DeterminismAcrossOneTwoAndFourThreadsForTenAssets) {
    constexpr Eigen::Index dim = 10;
    const Eigen::VectorXd mean = Eigen::VectorXd::Constant(dim, 0.0003);
    Eigen::MatrixXd cov = Eigen::MatrixXd::Constant(dim, dim, 0.00008);
    cov.diagonal().setConstant(0.0004);
    const Eigen::VectorXd weights = Eigen::VectorXd::Constant(dim, 1.0 / static_cast<double>(dim));

    MonteCarloConfig cfg;
    cfg.num_scenarios = 40000;
    cfg.horizon_days = 5;
    cfg.seed = 777777ULL;

    cfg.num_threads = 1;
    const MonteCarloResult r1 = run_monte_carlo_simulation(mean, cov, weights, 1000000.0, {0.95, 0.99}, cfg);

    cfg.num_threads = 2;
    const MonteCarloResult r2 = run_monte_carlo_simulation(mean, cov, weights, 1000000.0, {0.95, 0.99}, cfg);

    cfg.num_threads = 4;
    const MonteCarloResult r4 = run_monte_carlo_simulation(mean, cov, weights, 1000000.0, {0.95, 0.99}, cfg);

    EXPECT_DOUBLE_EQ(r1.risk_measures[0].var_return, r2.risk_measures[0].var_return);
    EXPECT_DOUBLE_EQ(r1.risk_measures[0].var_return, r4.risk_measures[0].var_return);
    EXPECT_DOUBLE_EQ(r1.risk_measures[1].es_return, r2.risk_measures[1].es_return);
    EXPECT_DOUBLE_EQ(r1.risk_measures[1].es_return, r4.risk_measures[1].es_return);
}

}