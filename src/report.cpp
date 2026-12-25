#include "risk_analytics/report.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace risk_analytics {

namespace {

std::string source_type_label(DataSourceType type) {
    return (type == DataSourceType::Historical) ? "Historical" : "Synthetic";
}

std::string return_type_label(ReturnType type) {
    return (type == ReturnType::Simple) ? "Simple" : "Log";
}

std::string distribution_label(const MonteCarloResult& mc) {
    if (mc.distribution == SimulationDistribution::StudentT) {
        return "Student-t (df=" + std::to_string(mc.student_t_df) + ")";
    }
    return "Gaussian";
}

std::ofstream open_csv_or_throw(const std::filesystem::path& path) {
    std::ofstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open output CSV file: " + path.string());
    }
    return file;
}

}

void print_terminal_report(std::ostream& out, const FullRiskReport& report, const Portfolio& portfolio) {
    out << std::fixed;
    out << "========================================================================\n";
    out << "                 RiskAnalytics - Portfolio Risk Report                  \n";
    out << "========================================================================\n";
    out << "Data Source     : " << source_type_label(report.source_type) << '\n';
    out << "Return Method   : " << return_type_label(report.return_type) << '\n';
    out << "Observations    : " << report.num_price_observations << " prices ("
        << report.num_return_observations << " returns)\n";
    out << "Portfolio Value : $" << std::setprecision(2) << report.portfolio_value << '\n';
    out << "Horizon         : " << report.horizon_days << " trading day(s)\n";
    out << "Expected Return : " << std::setprecision(4) << (report.portfolio_expected_return * 100.0) << "% / day\n";
    out << "Volatility      : " << std::setprecision(4) << (report.portfolio_volatility * 100.0) << "% / day\n";
    out << "Covariance PSD  : " << (report.statistics.covariance_diagnostics.is_positive_definite ? "PD" : "Regularized/PSD")
        << " (min eig=" << std::scientific << std::setprecision(3)
        << report.statistics.covariance_diagnostics.min_eigenvalue << std::fixed << ")\n\n";

    out << "--- Value at Risk & Expected Shortfall (Positive = Loss) ---------------\n";
    out << std::left
        << std::setw(18) << "Method"
        << std::setw(10) << "Conf"
        << std::setw(14) << "VaR (%)"
        << std::setw(16) << "VaR ($)"
        << std::setw(14) << "ES (%)"
        << "ES ($)\n";

    auto print_row = [&](const std::string& label, const RiskMeasure& m) {
        out << std::left << std::setw(18) << label
            << std::setw(10) << (std::to_string(static_cast<int>(m.confidence_level * 100.0 + 0.5)) + "%")
            << std::setprecision(3) << std::setw(14) << (m.var_return * 100.0)
            << std::setprecision(2) << std::setw(16) << m.var_amount
            << std::setprecision(3) << std::setw(14) << (m.es_return * 100.0)
            << std::setprecision(2) << m.es_amount << '\n';
    };

    print_row("Historical", report.historical_95);
    print_row("Historical", report.historical_99);
    print_row("Parametric", report.parametric_95);
    print_row("Parametric", report.parametric_99);
    if (report.monte_carlo.risk_measures.size() >= 2u) {
        print_row("Monte Carlo", report.monte_carlo.risk_measures[0]);
        print_row("Monte Carlo", report.monte_carlo.risk_measures[1]);
    }
    out << "Monte Carlo Config: " << report.monte_carlo.num_scenarios << " scenarios, "
        << distribution_label(report.monte_carlo) << ", "
        << report.monte_carlo.threads_used << " thread(s), seed=" << report.monte_carlo.seed << "\n\n";

    out << "--- Marginal & Component Risk Contribution (95% Parametric VaR) --------\n";
    out << std::left
        << std::setw(12) << "Asset"
        << std::setw(11) << "Weight(%)"
        << std::setw(13) << "Vol(%)"
        << std::setw(14) << "Vol CRC(%)"
        << std::setw(16) << "VaR CRC($)"
        << "VaR PRC(%)\n";

    const auto& names = portfolio.asset_names();
    for (std::size_t i = 0; i < names.size(); ++i) {
        const Eigen::Index idx = static_cast<Eigen::Index>(i);
        out << std::left << std::setw(12) << names[i]
            << std::setprecision(2) << std::setw(11) << (portfolio.weights()(idx) * 100.0)
            << std::setprecision(3) << std::setw(13) << (report.statistics.asset_volatilities(idx) * 100.0)
            << std::setprecision(2) << std::setw(14)
            << (report.decomposition_95.percentage_volatility_contribution(idx) * 100.0)
            << std::setprecision(2) << std::setw(16)
            << report.decomposition_95.component_var_amount_contribution(idx)
            << std::setprecision(2)
            << (report.decomposition_95.percentage_var_contribution(idx) * 100.0) << '\n';
    }
    out << '\n';

    out << "--- Stress Testing Scenarios -------------------------------------------\n";
    out << std::left
        << std::setw(28) << "Scenario"
        << std::setw(13) << "Type"
        << std::setw(12) << "Return(%)"
        << std::setw(15) << "PnL($)"
        << "MaxDD(%)\n";

    for (const auto& s : report.stress_tests) {
        out << std::left << std::setw(28) << s.scenario_name
            << std::setw(13) << (s.is_historical ? "Historical" : "Hypothetical")
            << std::setprecision(2) << std::setw(12) << (s.portfolio_return * 100.0)
            << std::setprecision(2) << std::setw(15) << s.pnl_amount
            << std::setprecision(2) << (s.max_drawdown * 100.0) << '\n';
    }
    out << '\n';

    out << "--- Rolling VaR Backtesting (95%, Kupiec POF & Christoffersen CC) ------\n";
    auto print_bt = [&](const std::string& label, const BacktestResult& bt) {
        out << std::left << std::setw(12) << label
            << "Obs=" << bt.kupiec.num_observations
            << " Exc=" << bt.kupiec.num_exceptions
            << " (" << std::setprecision(2) << (bt.kupiec.observed_exception_rate * 100.0) << "%)"
            << " | POF p=" << std::setprecision(4) << bt.kupiec.p_value
            << " [" << (bt.kupiec.reject_null_at_5pct ? "REJECT" : "PASS") << "]"
            << " | IND p=" << bt.christoffersen.p_value_independence
            << " | CC p=" << bt.christoffersen.p_value_conditional_coverage
            << " [" << (bt.christoffersen.reject_conditional_coverage_at_5pct ? "REJECT" : "PASS") << "]\n";
    };
    print_bt("Historical", report.backtest_historical_95);
    print_bt("Parametric", report.backtest_parametric_95);
    out << "========================================================================\n";
}

void export_reports_to_directory(
    const std::filesystem::path& output_dir,
    const FullRiskReport& report,
    const Portfolio& portfolio) {
    std::filesystem::create_directories(output_dir);

    {
        std::ofstream f = open_csv_or_throw(output_dir / "risk_summary.csv");
        f << "method,confidence_level,horizon_days,var_return,var_amount,es_return,es_amount,data_source\n";
        f << std::fixed << std::setprecision(6);
        auto write_row = [&](const std::string& method, const RiskMeasure& m) {
            f << method << ',' << m.confidence_level << ',' << m.horizon_days << ','
              << m.var_return << ',' << std::setprecision(2) << m.var_amount << ','
              << std::setprecision(6) << m.es_return << ',' << std::setprecision(2) << m.es_amount << ','
              << source_type_label(report.source_type) << '\n'
              << std::setprecision(6);
        };
        write_row("Historical", report.historical_95);
        write_row("Historical", report.historical_99);
        write_row("Parametric", report.parametric_95);
        write_row("Parametric", report.parametric_99);
        if (report.monte_carlo.risk_measures.size() >= 2u) {
            write_row("MonteCarlo", report.monte_carlo.risk_measures[0]);
            write_row("MonteCarlo", report.monte_carlo.risk_measures[1]);
        }
    }

    {
        std::ofstream f = open_csv_or_throw(output_dir / "risk_decomposition.csv");
        f << "asset,weight,market_value,daily_volatility,marginal_vol,component_vol,pct_vol,component_var_amount,pct_var\n";
        f << std::fixed;
        const auto& names = portfolio.asset_names();
        for (std::size_t i = 0; i < names.size(); ++i) {
            const Eigen::Index idx = static_cast<Eigen::Index>(i);
            f << names[i] << ','
              << std::setprecision(6) << portfolio.weights()(idx) << ','
              << std::setprecision(2) << portfolio.market_values()(idx) << ','
              << std::setprecision(6) << report.statistics.asset_volatilities(idx) << ','
              << report.decomposition_95.marginal_volatility_contribution(idx) << ','
              << report.decomposition_95.component_volatility_contribution(idx) << ','
              << report.decomposition_95.percentage_volatility_contribution(idx) << ','
              << std::setprecision(2) << report.decomposition_95.component_var_amount_contribution(idx) << ','
              << std::setprecision(6) << report.decomposition_95.percentage_var_contribution(idx) << '\n';
        }
    }

    {
        std::ofstream f = open_csv_or_throw(output_dir / "stress_tests.csv");
        f << "scenario,type,start_date,end_date,num_days,portfolio_return,pnl_amount,loss_amount,stressed_value,max_drawdown\n";
        f << std::fixed;
        for (const auto& s : report.stress_tests) {
            f << s.scenario_name << ','
              << (s.is_historical ? "Historical" : "Hypothetical") << ','
              << s.start_date << ','
              << s.end_date << ','
              << s.num_days << ','
              << std::setprecision(6) << s.portfolio_return << ','
              << std::setprecision(2) << s.pnl_amount << ','
              << s.loss_amount << ','
              << s.stressed_portfolio_value << ','
              << std::setprecision(6) << s.max_drawdown << '\n';
        }
    }

    {
        std::ofstream f = open_csv_or_throw(output_dir / "backtest_historical.csv");
        f << "date,realized_return,realized_loss,predicted_var_return,is_exception\n";
        f << std::fixed << std::setprecision(6);
        for (const auto& pt : report.backtest_historical_95.timeline) {
            f << pt.date << ',' << pt.realized_return << ',' << pt.realized_loss << ','
              << pt.predicted_var_return << ',' << (pt.is_exception ? 1 : 0) << '\n';
        }
    }

    {
        std::ofstream f = open_csv_or_throw(output_dir / "backtest_parametric.csv");
        f << "date,realized_return,realized_loss,predicted_var_return,is_exception\n";
        f << std::fixed << std::setprecision(6);
        for (const auto& pt : report.backtest_parametric_95.timeline) {
            f << pt.date << ',' << pt.realized_return << ',' << pt.realized_loss << ','
              << pt.predicted_var_return << ',' << (pt.is_exception ? 1 : 0) << '\n';
        }
    }

    {
        std::ofstream f = open_csv_or_throw(output_dir / "correlation_matrix.csv");
        const auto& names = portfolio.asset_names();
        f << "asset";
        for (const auto& n : names) {
            f << ',' << n;
        }
        f << '\n';
        f << std::fixed << std::setprecision(6);
        for (std::size_t r = 0; r < names.size(); ++r) {
            f << names[r];
            for (std::size_t c = 0; c < names.size(); ++c) {
                f << ',' << report.statistics.correlation_matrix(
                    static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
            }
            f << '\n';
        }
    }

    if (report.monte_carlo.simulated_returns.size() > 0) {
        std::ofstream f = open_csv_or_throw(output_dir / "mc_simulated_returns.csv");
        f << "scenario_id,simulated_return,simulated_loss_amount\n";
        f << std::fixed;
        const Eigen::Index limit = std::min<Eigen::Index>(report.monte_carlo.simulated_returns.size(), 50000);
        for (Eigen::Index i = 0; i < limit; ++i) {
            const double r = report.monte_carlo.simulated_returns(i);
            f << i << ',' << std::setprecision(6) << r << ','
              << std::setprecision(2) << (-r * report.portfolio_value) << '\n';
        }
    }
}

}