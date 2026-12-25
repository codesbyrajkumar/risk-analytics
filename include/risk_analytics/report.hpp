#pragma once

#include "risk_analytics/backtesting.hpp"
#include "risk_analytics/monte_carlo.hpp"
#include "risk_analytics/portfolio.hpp"
#include "risk_analytics/risk_decomposition.hpp"
#include "risk_analytics/risk_metrics.hpp"
#include "risk_analytics/stress_testing.hpp"
#include "risk_analytics/types.hpp"

#include <filesystem>
#include <ostream>
#include <vector>

namespace risk_analytics {

struct FullRiskReport {
    DataSourceType source_type{DataSourceType::Historical};
    ReturnType return_type{ReturnType::Simple};
    std::size_t num_price_observations{0};
    std::size_t num_return_observations{0};
    double portfolio_value{0.0};
    double portfolio_expected_return{0.0};
    double portfolio_volatility{0.0};
    int horizon_days{1};
    StatisticalSummary statistics;
    RiskMeasure historical_95;
    RiskMeasure historical_99;
    RiskMeasure parametric_95;
    RiskMeasure parametric_99;
    MonteCarloResult monte_carlo;
    RiskDecompositionResult decomposition_95;
    std::vector<StressTestResult> stress_tests;
    BacktestResult backtest_historical_95;
    BacktestResult backtest_parametric_95;
};

void print_terminal_report(std::ostream& out, const FullRiskReport& report, const Portfolio& portfolio);

void export_reports_to_directory(
    const std::filesystem::path& output_dir,
    const FullRiskReport& report,
    const Portfolio& portfolio);

}