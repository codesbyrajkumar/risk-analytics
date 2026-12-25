#pragma once

#include <string_view>

namespace risk_analytics {

[[nodiscard]] std::string_view engine_version() noexcept;
[[nodiscard]] int max_openmp_threads() noexcept;

}