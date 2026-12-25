#include "risk_analytics/risk_metrics.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

namespace {

using namespace risk_analytics;

TEST(RiskMetricsTest, InverseNormalCdfMatchesReferenceValues) {
    EXPECT_NEAR(inverse_standard_normal_cdf(0.5), 0.0, 1e-12);
    EXPECT_NEAR(inverse_standard_normal_cdf(0.95), 1.6448536269514722, 1e-8);
    EXPECT_NEAR(inverse_standard_normal_cdf(0.99), 2.3263478740408408, 1e-8);
    EXPECT_NEAR(inverse_standard_normal_cdf(0.05), -1.6448536269514722, 1e-8);
    EXPECT_NEAR(inverse_standard_normal_cdf(0.01), -2.3263478740408408, 1e-8);

    EXPECT_THROW(static_cast<void>(inverse_standard_normal_cdf(0.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(inverse_standard_normal_cdf(1.0)), std::invalid_argument);
}

TEST(RiskMetricsTest, HistoricalVarAndEsMatchExactOrderStatistics) {
    Eigen::VectorXd returns(100);
    for (int i = 0; i < 100; ++i) {
        returns(i) = -0.001 * static_cast<double>(i + 1);
    }

    const RiskMeasure m95 = compute_historical_var_es(returns, 0.95, 1000000.0, 1);
    EXPECT_NEAR(m95.var_return, 0.095, 1e-12);
    EXPECT_NEAR(m95.var_amount, 95000.0, 1e-6);
    EXPECT_NEAR(m95.es_return, 0.0975, 1e-12);
    EXPECT_NEAR(m95.es_amount, 97500.0, 1e-6);

    const RiskMeasure m99 = compute_historical_var_es(returns, 0.99, 1000000.0, 1);
    EXPECT_NEAR(m99.var_return, 0.099, 1e-12);
    EXPECT_NEAR(m99.es_return, 0.0995, 1e-12);
    EXPECT_GE(m99.var_return, m95.var_return);
    EXPECT_GE(m99.es_return, m99.var_return);
}

TEST(RiskMetricsTest, ParametricVarAndEsMatchAnalyticalFormulas) {
    const double mu = 0.0005;
    const double sigma = 0.02;
    const double value = 500000.0;

    const RiskMeasure m95 = compute_parametric_var_es(mu, sigma, 0.95, value, 1);
    const double expected_var95 = -mu + 1.6448536269514722 * sigma;
    const double expected_es95 = -mu + (standard_normal_pdf(1.6448536269514722) / 0.05) * sigma;
    EXPECT_NEAR(m95.var_return, expected_var95, 1e-8);
    EXPECT_NEAR(m95.var_amount, expected_var95 * value, 1e-2);
    EXPECT_NEAR(m95.es_return, expected_es95, 1e-8);
    EXPECT_GE(m95.es_return, m95.var_return);

    const RiskMeasure m99_10d = compute_parametric_var_es(mu, sigma, 0.99, value, 10);
    const double expected_var99_10d = -10.0 * mu + 2.3263478740408408 * std::sqrt(10.0) * sigma;
    EXPECT_NEAR(m99_10d.var_return, expected_var99_10d, 1e-8);
    EXPECT_GT(m99_10d.es_return, m99_10d.var_return);
}

TEST(RiskMetricsTest, ParametricPortfolioOverloadMatchesScalarFormula) {
    Eigen::VectorXd mean(2);
    mean << 0.001, 0.002;

    Eigen::MatrixXd cov(2, 2);
    cov << 0.0004, 0.0001,
           0.0001, 0.0009;

    Eigen::VectorXd weights(2);
    weights << 0.5, 0.5;

    const double expected_mu = 0.0015;
    const double expected_sigma = std::sqrt(0.25 * 0.0004 + 0.5 * 0.0001 + 0.25 * 0.0009);

    const RiskMeasure from_matrix = compute_parametric_var_es(mean, cov, weights, 0.99, 1000000.0, 1);
    const RiskMeasure from_scalar = compute_parametric_var_es(expected_mu, expected_sigma, 0.99, 1000000.0, 1);

    EXPECT_NEAR(from_matrix.var_return, from_scalar.var_return, 1e-12);
    EXPECT_NEAR(from_matrix.es_return, from_scalar.es_return, 1e-12);
}

TEST(RiskMetricsTest, HandlesZeroVolatilityAndRejectsInvalidInputs) {
    const RiskMeasure zero_vol = compute_parametric_var_es(0.001, 0.0, 0.95, 100000.0, 1);
    EXPECT_NEAR(zero_vol.var_return, -0.001, 1e-12);
    EXPECT_NEAR(zero_vol.es_return, -0.001, 1e-12);

    Eigen::VectorXd empty_vec;
    EXPECT_THROW(static_cast<void>(compute_historical_var_es(empty_vec, 0.95, 100000.0, 1)), std::invalid_argument);

    Eigen::VectorXd sample(3);
    sample << -0.01, 0.02, -0.03;
    EXPECT_THROW(static_cast<void>(compute_historical_var_es(sample, 1.05, 100000.0, 1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(compute_historical_var_es(sample, 0.95, 100000.0, 0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(compute_parametric_var_es(0.0, -0.01, 0.95, 100000.0, 1)), std::invalid_argument);
}

}