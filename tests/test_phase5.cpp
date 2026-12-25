#include "risk_analytics/backtesting.hpp"
#include "risk_analytics/portfolio.hpp"
#include "risk_analytics/risk_decomposition.hpp"
#include "risk_analytics/stress_testing.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace risk_analytics;

TEST(RiskDecompositionTest, EulerIdentityHoldsForVolatilityAndParametricVar) {
    const std::vector<std::string> assets{"AAPL", "MSFT", "TLT"};

    Eigen::Vector3d mean;
    mean << 0.0005, 0.0004, 0.0001;

    Eigen::Matrix3d cov;
    cov << 0.0004, 0.00018, -0.00004,
           0.00018, 0.000324, -0.00003,
          -0.00004, -0.00003, 0.000064;

    Eigen::Vector3d weights;
    weights << 0.5, 0.3, 0.2;

    const double portfolio_value = 2000000.0;
    const RiskDecompositionResult res = compute_risk_decomposition(
        assets, mean, cov, weights, portfolio_value, 0.99, 10);

    EXPECT_NEAR(res.component_volatility_contribution.sum(), res.portfolio_volatility, 1e-12);
    EXPECT_NEAR(res.percentage_volatility_contribution.sum(), 1.0, 1e-12);
    EXPECT_NEAR(res.component_var_return_contribution.sum(), res.parametric_var_return, 1e-12);
    EXPECT_NEAR(res.component_var_amount_contribution.sum(), res.parametric_var_amount, 1e-6);
    EXPECT_NEAR(res.percentage_var_contribution.sum(), 1.0, 1e-12);
    EXPECT_GT(res.component_volatility_contribution(0), res.component_volatility_contribution(2));
}

TEST(RiskDecompositionTest, HandlesZeroVolatilitySafely) {
    Eigen::Vector2d mean;
    mean << 0.001, 0.002;
    Eigen::Matrix2d zero_cov = Eigen::Matrix2d::Zero();
    Eigen::Vector2d weights;
    weights << 0.5, 0.5;

    const RiskDecompositionResult res = compute_risk_decomposition(
        {"CASH_A", "CASH_B"}, mean, zero_cov, weights, 100000.0, 0.95, 1);

    EXPECT_DOUBLE_EQ(res.portfolio_volatility, 0.0);
    EXPECT_TRUE(res.marginal_volatility_contribution.isZero(0.0));
    EXPECT_TRUE(res.component_volatility_contribution.isZero(0.0));
    EXPECT_NEAR(res.component_var_return_contribution.sum(), res.parametric_var_return, 1e-12);
}

TEST(StressTestingTest, HypotheticalAndNamedScenariosMatchExactPnL) {
    Eigen::Vector3d weights;
    weights << 0.5, 0.3, 0.2;
    const Portfolio portfolio = Portfolio::from_weights({"EQ", "TECH", "BOND"}, weights, 1000000.0);

    Eigen::Vector3d shocks;
    shocks << -0.20, -0.30, 0.05;
    const StressTestResult hyp = run_hypothetical_stress_test(portfolio, {"Equity Crash", shocks});

    EXPECT_FALSE(hyp.is_historical);
    EXPECT_NEAR(hyp.portfolio_return, -0.18, 1e-12);
    EXPECT_NEAR(hyp.pnl_amount, -180000.0, 1e-6);
    EXPECT_NEAR(hyp.loss_amount, 180000.0, 1e-6);
    EXPECT_NEAR(hyp.stressed_portfolio_value, 820000.0, 1e-6);
    EXPECT_NEAR(hyp.asset_pnl_contributions(0), -100000.0, 1e-6);
    EXPECT_NEAR(hyp.asset_pnl_contributions(1), -90000.0, 1e-6);
    EXPECT_NEAR(hyp.asset_pnl_contributions(2), 10000.0, 1e-6);

    const NamedShockScenario named{
        "Partial Tech Shock",
        {{"TECH", -0.25}, {"BOND", 0.02}}};
    const StressTestResult named_res = run_named_stress_test(portfolio, named);
    EXPECT_NEAR(named_res.portfolio_return, -0.071, 1e-12);
    EXPECT_NEAR(named_res.pnl_amount, -71000.0, 1e-6);

    const NamedShockScenario bad_named{"Bad Asset", {{"UNKNOWN", -0.10}}};
    EXPECT_THROW(static_cast<void>(run_named_stress_test(portfolio, bad_named)), std::invalid_argument);
}

TEST(StressTestingTest, HistoricalScenarioAndWorstWindowComputeDrawdown) {
    Eigen::Vector2d weights;
    weights << 0.6, 0.4;
    const Portfolio portfolio = Portfolio::from_weights({"A", "B"}, weights, 100000.0);

    const std::vector<std::string> dates{
        "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"};

    Eigen::MatrixXd returns(5, 2);
    returns << 0.01, 0.01,
              -0.10, -0.05,
              -0.05, -0.05,
               0.02, 0.01,
               0.03, 0.02;

    const StressTestResult slice = run_historical_stress_test(
        portfolio, dates, returns, {"Mini Crash", "2025-01-03", "2025-01-06"});

    const double expected_wealth = (1.0 - 0.08) * (1.0 - 0.05);
    EXPECT_TRUE(slice.is_historical);
    EXPECT_EQ(slice.num_days, 2u);
    EXPECT_NEAR(slice.portfolio_return, expected_wealth - 1.0, 1e-12);
    EXPECT_NEAR(slice.worst_single_day_loss_return, 0.08, 1e-12);
    EXPECT_NEAR(slice.max_drawdown, 1.0 - expected_wealth, 1e-12);

    const StressTestResult worst2 = find_worst_historical_window(portfolio, dates, returns, 2u);
    EXPECT_EQ(worst2.start_date, "2025-01-03");
    EXPECT_EQ(worst2.end_date, "2025-01-06");
    EXPECT_NEAR(worst2.portfolio_return, slice.portfolio_return, 1e-12);
}

TEST(BacktestingTest, KupiecPofMatchesReferenceValuesAndBoundaries) {
    const KupiecTestResult exact = compute_kupiec_pof_test(250u, 12u, 0.95);
    EXPECT_NEAR(exact.expected_exception_rate, 0.05, 1e-12);
    EXPECT_NEAR(exact.observed_exception_rate, 12.0 / 250.0, 1e-12);
    EXPECT_LT(exact.lr_statistic, 0.1);
    EXPECT_GT(exact.p_value, 0.7);
    EXPECT_FALSE(exact.reject_null_at_5pct);

    const KupiecTestResult extreme = compute_kupiec_pof_test(250u, 30u, 0.95);
    EXPECT_GT(extreme.lr_statistic, 15.0);
    EXPECT_LT(extreme.p_value, 0.001);
    EXPECT_TRUE(extreme.reject_null_at_5pct);

    const KupiecTestResult zero_exc = compute_kupiec_pof_test(100u, 0u, 0.95);
    EXPECT_NEAR(zero_exc.lr_statistic, -200.0 * std::log(0.95), 1e-10);
    EXPECT_TRUE(zero_exc.reject_null_at_5pct);

    const KupiecTestResult all_exc = compute_kupiec_pof_test(10u, 10u, 0.95);
    EXPECT_NEAR(all_exc.lr_statistic, -20.0 * std::log(0.05), 1e-10);
    EXPECT_TRUE(all_exc.reject_null_at_5pct);
}

TEST(BacktestingTest, PreventsLookAheadBiasInRollingWindow) {
    std::vector<std::string> dates;
    Eigen::VectorXd returns(12);
    for (int i = 0; i < 12; ++i) {
        dates.push_back("2025-01-" + std::to_string(10 + i));
        returns(i) = 0.0;
    }
    returns(10) = -0.20;
    returns(11) = -0.01;

    const BacktestResult hist = run_rolling_var_backtest(
        dates, returns, 10u, 0.95, BacktestMethod::Historical);

    ASSERT_EQ(hist.timeline.size(), 2u);
    EXPECT_EQ(hist.timeline[0].date, "2025-01-20");
    EXPECT_DOUBLE_EQ(hist.timeline[0].predicted_var_return, 0.0);
    EXPECT_TRUE(hist.timeline[0].is_exception);

    EXPECT_EQ(hist.timeline[1].date, "2025-01-21");
    EXPECT_DOUBLE_EQ(hist.timeline[1].predicted_var_return, 0.20);
    EXPECT_FALSE(hist.timeline[1].is_exception);
    EXPECT_EQ(hist.kupiec.num_exceptions, 1u);
}

TEST(BacktestingTest, ParametricRollingBacktestRunsAndRejectsInvalidWindow) {
    std::vector<std::string> dates;
    Eigen::VectorXd returns(40);
    for (int i = 0; i < 40; ++i) {
        dates.push_back("D" + std::to_string(i));
        returns(i) = (i % 2 == 0) ? 0.01 : -0.01;
    }
    returns(35) = -0.08;

    const BacktestResult param = run_rolling_var_backtest(
        dates, returns, 20u, 0.95, BacktestMethod::Parametric);

    ASSERT_EQ(param.timeline.size(), 20u);
    EXPECT_EQ(param.kupiec.num_observations, 20u);
    EXPECT_EQ(param.kupiec.num_exceptions, 1u);
    EXPECT_FALSE(param.kupiec.reject_null_at_5pct);

    EXPECT_THROW(
        static_cast<void>(run_rolling_var_backtest(dates, returns, 40u, 0.95, BacktestMethod::Parametric)),
        std::invalid_argument);
}

}