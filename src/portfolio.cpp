#include "risk_analytics/portfolio.hpp"

#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace risk_analytics {

Portfolio::Portfolio(
    std::vector<std::string> asset_names,
    Eigen::VectorXd weights,
    Eigen::VectorXd market_values,
    double total_market_value)
    : asset_names_(std::move(asset_names)),
      weights_(std::move(weights)),
      market_values_(std::move(market_values)),
      total_market_value_(total_market_value) {}

void Portfolio::validate_asset_names(const std::vector<std::string>& asset_names) {
    if (asset_names.empty()) {
        throw std::invalid_argument("Portfolio must contain at least one asset");
    }

    std::unordered_set<std::string> seen;
    for (const auto& name : asset_names) {
        if (name.empty()) {
            throw std::invalid_argument("Portfolio asset name cannot be empty");
        }
        if (!seen.insert(name).second) {
            throw std::invalid_argument("Duplicate asset in portfolio: '" + name + "'");
        }
    }
}

Portfolio Portfolio::from_weights(
    std::vector<std::string> asset_names,
    const Eigen::VectorXd& weights,
    double total_market_value) {
    validate_asset_names(asset_names);

    if (static_cast<std::size_t>(weights.size()) != asset_names.size()) {
        throw std::invalid_argument("Portfolio weights size does not match asset_names size");
    }

    if (!std::isfinite(total_market_value) || total_market_value <= 0.0) {
        throw std::invalid_argument("Portfolio total_market_value must be finite and strictly positive");
    }

    if (!weights.allFinite()) {
        throw std::invalid_argument("Portfolio weights must all be finite");
    }

    const double weight_sum = weights.sum();
    if (std::abs(weight_sum - 1.0) > kWeightSumTolerance) {
        throw std::invalid_argument("Portfolio weights must sum to 1.0 within tolerance");
    }

    Eigen::VectorXd market_values = weights * total_market_value;
    return Portfolio(std::move(asset_names), weights, std::move(market_values), total_market_value);
}

Portfolio Portfolio::from_market_values(
    std::vector<std::string> asset_names,
    const Eigen::VectorXd& market_values) {
    validate_asset_names(asset_names);

    if (static_cast<std::size_t>(market_values.size()) != asset_names.size()) {
        throw std::invalid_argument("Portfolio market_values size does not match asset_names size");
    }

    if (!market_values.allFinite()) {
        throw std::invalid_argument("Portfolio market_values must all be finite");
    }

    const double total_market_value = market_values.sum();
    if (!std::isfinite(total_market_value) || total_market_value <= 0.0) {
        throw std::invalid_argument("Total portfolio market value must be finite and strictly positive");
    }

    Eigen::VectorXd weights = market_values / total_market_value;
    return Portfolio(std::move(asset_names), std::move(weights), market_values, total_market_value);
}

const std::vector<std::string>& Portfolio::asset_names() const noexcept {
    return asset_names_;
}

const Eigen::VectorXd& Portfolio::weights() const noexcept {
    return weights_;
}

const Eigen::VectorXd& Portfolio::market_values() const noexcept {
    return market_values_;
}

double Portfolio::total_market_value() const noexcept {
    return total_market_value_;
}

std::size_t Portfolio::size() const noexcept {
    return asset_names_.size();
}

MarketData Portfolio::extract_aligned_market_data(const MarketData& data) const {
    if (data.prices.rows() < 2 || data.prices.cols() == 0) {
        throw std::invalid_argument("MarketData contains insufficient price observations");
    }

    std::unordered_map<std::string, Eigen::Index> index_by_asset;
    index_by_asset.reserve(data.asset_names.size());
    for (std::size_t i = 0; i < data.asset_names.size(); ++i) {
        index_by_asset.emplace(data.asset_names[i], static_cast<Eigen::Index>(i));
    }

    Eigen::MatrixXd aligned_prices(data.prices.rows(), static_cast<Eigen::Index>(asset_names_.size()));
    for (std::size_t i = 0; i < asset_names_.size(); ++i) {
        const auto it = index_by_asset.find(asset_names_[i]);
        if (it == index_by_asset.end()) {
            throw std::invalid_argument(
                "Portfolio asset '" + asset_names_[i] + "' not found in market data");
        }
        aligned_prices.col(static_cast<Eigen::Index>(i)) = data.prices.col(it->second);
    }

    MarketData aligned;
    aligned.dates = data.dates;
    aligned.asset_names = asset_names_;
    aligned.prices = std::move(aligned_prices);
    aligned.source_type = data.source_type;
    return aligned;
}

}