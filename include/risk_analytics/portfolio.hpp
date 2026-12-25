#pragma once

#include "risk_analytics/types.hpp"

#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <vector>

namespace risk_analytics {

class Portfolio {
public:
    static constexpr double kWeightSumTolerance = 1e-6;

    [[nodiscard]] static Portfolio from_weights(
        std::vector<std::string> asset_names,
        const Eigen::VectorXd& weights,
        double total_market_value);

    [[nodiscard]] static Portfolio from_market_values(
        std::vector<std::string> asset_names,
        const Eigen::VectorXd& market_values);

    [[nodiscard]] const std::vector<std::string>& asset_names() const noexcept;
    [[nodiscard]] const Eigen::VectorXd& weights() const noexcept;
    [[nodiscard]] const Eigen::VectorXd& market_values() const noexcept;
    [[nodiscard]] double total_market_value() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;

    [[nodiscard]] MarketData extract_aligned_market_data(const MarketData& data) const;

private:
    Portfolio(
        std::vector<std::string> asset_names,
        Eigen::VectorXd weights,
        Eigen::VectorXd market_values,
        double total_market_value);

    static void validate_asset_names(const std::vector<std::string>& asset_names);

    std::vector<std::string> asset_names_;
    Eigen::VectorXd weights_;
    Eigen::VectorXd market_values_;
    double total_market_value_{0.0};
};

}