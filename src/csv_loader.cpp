#include "risk_analytics/csv_loader.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace risk_analytics {

namespace {

std::string trim(const std::string& input) {
    const std::string whitespace = " \t\r\n";
    const std::size_t start = input.find_first_not_of(whitespace);
    if (start == std::string::npos) {
        return "";
    }
    const std::size_t end = input.find_last_not_of(whitespace);
    return input.substr(start, end - start + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream stream(line);
    while (std::getline(stream, field, ',')) {
        fields.push_back(trim(field));
    }
    if (!line.empty() && line.back() == ',') {
        fields.emplace_back("");
    }
    return fields;
}

double parse_positive_price(const std::string& token, std::size_t row_number, const std::string& asset) {
    if (token.empty()) {
        throw std::invalid_argument(
            "Missing price at CSV line " + std::to_string(row_number) + " for asset '" + asset + "'");
    }

    std::size_t parsed_chars = 0;
    double value = 0.0;
    try {
        value = std::stod(token, &parsed_chars);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "Invalid numeric price '" + token + "' at CSV line " + std::to_string(row_number) +
            " for asset '" + asset + "'");
    }

    if (parsed_chars != token.size() || !std::isfinite(value)) {
        throw std::invalid_argument(
            "Non-finite or malformed price '" + token + "' at CSV line " + std::to_string(row_number) +
            " for asset '" + asset + "'");
    }

    if (value <= 0.0) {
        throw std::invalid_argument(
            "Non-positive price '" + token + "' at CSV line " + std::to_string(row_number) +
            " for asset '" + asset + "'");
    }

    return value;
}

}

MarketData parse_market_data_csv(std::istream& input, DataSourceType source_type) {
    std::string header_line;
    while (std::getline(input, header_line)) {
        if (!trim(header_line).empty()) {
            break;
        }
    }

    if (trim(header_line).empty()) {
        throw std::invalid_argument("CSV input is empty");
    }

    const std::vector<std::string> header_fields = split_csv_line(header_line);
    if (header_fields.size() < 2) {
        throw std::invalid_argument("CSV header must include a date column and at least one asset column");
    }

    std::vector<std::string> asset_names;
    asset_names.reserve(header_fields.size() - 1);
    std::unordered_set<std::string> seen_assets;

    for (std::size_t col = 1; col < header_fields.size(); ++col) {
        const std::string& name = header_fields[col];
        if (name.empty()) {
            throw std::invalid_argument("CSV header contains an empty asset name at column " + std::to_string(col));
        }
        if (!seen_assets.insert(name).second) {
            throw std::invalid_argument("Duplicate asset name in CSV header: '" + name + "'");
        }
        asset_names.push_back(name);
    }

    const std::size_t num_assets = asset_names.size();
    std::vector<std::string> dates;
    std::vector<std::vector<double>> price_rows;

    std::string line;
    std::size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (trim(line).empty()) {
            continue;
        }

        const std::vector<std::string> fields = split_csv_line(line);
        if (fields.size() != num_assets + 1) {
            throw std::invalid_argument(
                "Column count mismatch at CSV line " + std::to_string(line_number) +
                ": expected " + std::to_string(num_assets + 1) +
                ", got " + std::to_string(fields.size()));
        }

        const std::string& date = fields[0];
        if (date.empty()) {
            throw std::invalid_argument("Missing date at CSV line " + std::to_string(line_number));
        }
        if (!dates.empty() && date <= dates.back()) {
            throw std::invalid_argument(
                "Dates must be strictly increasing at CSV line " + std::to_string(line_number) +
                ": '" + date + "' follows '" + dates.back() + "'");
        }

        std::vector<double> row;
        row.reserve(num_assets);
        for (std::size_t col = 0; col < num_assets; ++col) {
            row.push_back(parse_positive_price(fields[col + 1], line_number, asset_names[col]));
        }

        dates.push_back(date);
        price_rows.push_back(std::move(row));
    }

    if (dates.size() < 2) {
        throw std::invalid_argument("CSV data must contain at least 2 price observations to compute returns");
    }

    Eigen::MatrixXd prices(
        static_cast<Eigen::Index>(dates.size()),
        static_cast<Eigen::Index>(num_assets));

    for (std::size_t r = 0; r < dates.size(); ++r) {
        for (std::size_t c = 0; c < num_assets; ++c) {
            prices(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = price_rows[r][c];
        }
    }

    MarketData data;
    data.dates = std::move(dates);
    data.asset_names = std::move(asset_names);
    data.prices = std::move(prices);
    data.source_type = source_type;
    return data;
}

MarketData load_market_data_csv(const std::filesystem::path& file_path, DataSourceType source_type) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open CSV file: " + file_path.string());
    }
    return parse_market_data_csv(file, source_type);
}

}