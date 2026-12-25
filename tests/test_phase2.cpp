#include "risk_analytics/csv_loader.hpp"
#include "risk_analytics/portfolio.hpp"
#include "risk_analytics/statistics.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>

namespace {

using namespace risk_analytics;

TEST(CsvLoaderTest, ParsesValidCsvAndTracksSourceType) {
    std::istringstream csv(
        "Date,AAPL,MSFT\n"
        "2025-01-02,100.0,200.0\n"
        "2025-01-03,110.0,210.0\n"
        "2025-01-06,99.0,231.0\n");

    const MarketData data = parse_market_data_csv(csv, DataSourceType::Synthetic);
    ASSERT_EQ(data.num_observations(), 3u);
    ASSERT_EQ(data.num_assets(), 2u);
    EXPECT_EQ(data.source_type, DataSourceType::Synthetic);
    EXPECT_EQ(data.asset_names[0], "AAPL");
    EXPECT_EQ(data.asset_names[1], "MSFT");
    EXPECT_DOUBLE_EQ(data.prices(0, 0), 100.0);
    EXPECT_DOUBLE_EQ(data.prices(2, 1), 231.0);
}

TEST(CsvLoaderTest, RejectsMissingValue) {
    std::istringstream csv(
        "Date,AAPL,MSFT\n"
        "2025-01-02,100.0,200.0\n"
        "2025-01-03,,210.0\n");
    EXPECT_THROW(static_cast<void>(parse_market_data_csv(csv)), std::invalid_argument);
}

TEST(CsvLoaderTest, RejectsNonPositiveAndMalformedPrices) {
    std::istringstream non_positive(
        "Date,AAPL\n"
        "2025-01-02,100.0\n"
        "2025-01-03,0.0\n");
    EXPECT_THROW(static_cast<void>(parse_market_data_csv(non_positive)), std::invalid_argument);

    std::istringstream malformed(
        "Date,AAPL\n"
        "2025-01-02,100.0\n"
        "2025-01-03,105abc\n");
    EXPECT_THROW(static_cast<void>(parse_market_data_csv(malformed)), std::invalid_argument);
}

TEST(CsvLoaderTest, RejectsNonIncreasingDatesAndDuplicateAssets) {
    std::istringstream bad_dates(
        "Date,AAPL\n"
        "2025-01-03,100.0\n"
        "2025-01-02,101.0\n");
    EXPECT_THROW(static_cast<void>(parse_market_data_csv(bad_dates)), std::invalid_argument);

    std::istringstream dup_assets(
        "Date,AAPL,AAPL\n"
        "2025-01-02,100.0,100.0\n"
        "2025-01-03,101.0,101.0\n");
    EXPECT_THROW(static_cast<void>(parse_market_data_csv(dup_assets)), std::invalid_argument);
}

TEST(PortfolioTest, ConstructsFromWeightsAndMarketValues) {
    Eigen::VectorXd weights(2);
    weights << 0.6, 0.4;
    const Portfolio p1 = Portfolio::from_weights({"AAPL", "MSFT"}, weights, 1000000.0);
    EXPECT_DOUBLE_EQ(p1.total_market_value(), 1000000.0);
    EXPECT_NEAR(p1.market_values()(0), 600000.0, 1e-9);
    EXPECT_NEAR(p1.market_values()(1), 400000.0, 1e-9);

    Eigen::VectorXd values(2);
    values << 600000.0, 400000.0;
    const Portfolio p2 = Portfolio::from_market_values({"AAPL", "MSFT"}, values);
    EXPECT_NEAR(p2.weights()(0), 0.6, 1e-12);
    EXPECT_NEAR(p2.weights()(1), 0.4, 1e-12);
}

TEST(PortfolioTest, RejectsInvalidWeightsAndTotalValue) {
    Eigen::VectorXd bad_weights(2);
    bad_weights << 0.6, 0.5;
    EXPECT_THROW(
        static_cast<void>(Portfolio::from_weights({"AAPL", "MSFT"}, bad_weights, 1000.0)),
        std::invalid_argument);

    Eigen::VectorXd ok_weights(2);
    ok_weights << 0.5, 0.5;
    EXPECT_THROW(
        static_cast<void>(Portfolio::from_weights({"AAPL", "MSFT"}, ok_weights, 0.0)),
        std::invalid_argument);
}

TEST(PortfolioTest, AlignsMarketDataColumnsToPortfolioOrder) {
    std::istringstream csv(
        "Date,MSFT,GOOG,AAPL\n"
        "2025-01-02,200.0,150.0,100.0\n"
        "2025-01-03,210.0,155.0,110.0\n");
    const MarketData data = parse_market_data_csv(csv);

    Eigen::VectorXd weights(2);
    weights << 0.7, 0.3;
    const Portfolio p = Portfolio::from_weights({"AAPL", "MSFT"}, weights, 500000.0);
    const MarketData aligned = p.extract_aligned_market_data(data);

    ASSERT_EQ(aligned.num_assets(), 2u);
    EXPECT_EQ(aligned.asset_names[0], "AAPL");
    EXPECT_EQ(aligned.asset_names[1], "MSFT");
    EXPECT_DOUBLE_EQ(aligned.prices(0, 0), 100.0);
    EXPECT_DOUBLE_EQ(aligned.prices(0, 1), 200.0);
}

TEST(StatisticsTest, ComputesSimpleAndLogReturns) {
    Eigen::MatrixXd prices(3, 1);
    prices << 100.0, 110.0, 99.0;

    const Eigen::MatrixXd simple = compute_asset_returns(prices, ReturnType::Simple);
    ASSERT_EQ(simple.rows(), 2);
    EXPECT_NEAR(simple(0, 0), 0.10, 1e-12);
    EXPECT_NEAR(simple(1, 0), -0.10, 1e-12);

    const Eigen::MatrixXd log_ret = compute_asset_returns(prices, ReturnType::Log);
    ASSERT_EQ(log_ret.rows(), 2);
    EXPECT_NEAR(log_ret(0, 0), std::log(1.1), 1e-12);
    EXPECT_NEAR(log_ret(1, 0), std::log(0.9), 1e-12);
}

TEST(StatisticsTest, ComputesExactCovarianceCorrelationAndPortfolioMetrics) {
    Eigen::MatrixXd returns(3, 2);
    returns << 0.02, 0.01,
               0.04, 0.02,
               0.06, 0.03;

    const StatisticalSummary stats = compute_statistics(returns);
    EXPECT_NEAR(stats.mean_returns(0), 0.04, 1e-12);
    EXPECT_NEAR(stats.mean_returns(1), 0.02, 1e-12);
    EXPECT_NEAR(stats.covariance_matrix(0, 0), 0.0004, 1e-12);
    EXPECT_NEAR(stats.covariance_matrix(1, 1), 0.0001, 1e-12);
    EXPECT_NEAR(stats.covariance_matrix(0, 1), 0.0002, 1e-12);
    EXPECT_NEAR(stats.asset_volatilities(0), 0.02, 1e-12);
    EXPECT_NEAR(stats.asset_volatilities(1), 0.01, 1e-12);
    EXPECT_NEAR(stats.correlation_matrix(0, 1), 1.0, 1e-12);
    EXPECT_FALSE(stats.has_zero_volatility_assets);

    Eigen::VectorXd weights(2);
    weights << 0.6, 0.4;
    EXPECT_NEAR(compute_portfolio_expected_return(stats.mean_returns, weights), 0.032, 1e-12);
    EXPECT_NEAR(compute_portfolio_variance(stats.covariance_matrix, weights), 0.000256, 1e-12);
    EXPECT_NEAR(compute_portfolio_volatility(stats.covariance_matrix, weights), 0.016, 1e-12);

    const Eigen::VectorXd port_rets = compute_portfolio_returns(returns, weights);
    ASSERT_EQ(port_rets.size(), 3);
    EXPECT_NEAR(port_rets(0), 0.016, 1e-12);
    EXPECT_NEAR(port_rets(1), 0.032, 1e-12);
    EXPECT_NEAR(port_rets(2), 0.048, 1e-12);
}

TEST(StatisticsTest, HandlesZeroVolatilityAssetWithoutNaN) {
    Eigen::MatrixXd returns(4, 2);
    returns << 0.01, 0.0,
              -0.02, 0.0,
               0.03, 0.0,
              -0.01, 0.0;

    const StatisticalSummary stats = compute_statistics(returns);
    EXPECT_TRUE(stats.has_zero_volatility_assets);
    EXPECT_TRUE(stats.correlation_matrix.allFinite());
    EXPECT_DOUBLE_EQ(stats.correlation_matrix(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(stats.correlation_matrix(1, 1), 1.0);
    EXPECT_DOUBLE_EQ(stats.correlation_matrix(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(stats.correlation_matrix(1, 0), 0.0);
}

TEST(StatisticsTest, DiagnosesAndRegularizesSingularCovariance) {
    Eigen::Matrix2d singular;
    singular << 0.04, 0.02,
                0.02, 0.01;

    const CovarianceDiagnostics diag = diagnose_covariance(singular);
    EXPECT_TRUE(diag.is_symmetric);
    EXPECT_TRUE(diag.is_positive_semidefinite);
    EXPECT_FALSE(diag.is_positive_definite);
    EXPECT_NEAR(diag.min_eigenvalue, 0.0, 1e-12);

    const Eigen::MatrixXd reg = regularize_covariance(singular, 1e-6);
    const CovarianceDiagnostics reg_diag = diagnose_covariance(reg);
    EXPECT_TRUE(reg_diag.is_positive_definite);
    EXPECT_GE(reg_diag.min_eigenvalue, 1e-6 - 1e-12);
}

}