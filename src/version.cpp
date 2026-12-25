#include "risk_analytics/version.hpp"

#include <omp.h>

namespace risk_analytics {

std::string_view engine_version() noexcept {
    return "0.1.0";
}

int max_openmp_threads() noexcept {
    return omp_get_max_threads();
}

}