#pragma once

#include "risk_analytics/types.hpp"

#include <filesystem>
#include <istream>

namespace risk_analytics {

[[nodiscard]] MarketData parse_market_data_csv(
    std::istream& input,
    DataSourceType source_type = DataSourceType::Historical);

[[nodiscard]] MarketData load_market_data_csv(
    const std::filesystem::path& file_path,
    DataSourceType source_type = DataSourceType::Historical);

}