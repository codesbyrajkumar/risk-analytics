cmake_minimum_required(VERSION 3.20)

project(RiskAnalytics VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RISK_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(RISK_ENABLE_TESTS "Build GoogleTest suite" ON)
option(RISK_ENABLE_BENCHMARKS "Build Google Benchmark suite" ON)
option(RISK_ENABLE_NATIVE_ARCH "Enable -march=native in Release builds" ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED)

add_library(risk_compile_options INTERFACE)
target_compile_options(risk_compile_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wsign-conversion
)

if(CMAKE_BUILD_TYPE STREQUAL "Release" AND RISK_ENABLE_NATIVE_ARCH)
    target_compile_options(risk_compile_options INTERFACE -O3 -march=native)
endif()

if(RISK_ENABLE_SANITIZERS)
    target_compile_options(risk_compile_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(risk_compile_options INTERFACE -fsanitize=address,undefined)
endif()

add_library(risk_analytics_core STATIC
    src/version.cpp
    src/csv_loader.cpp
    src/portfolio.cpp
    src/statistics.cpp
    src/risk_metrics.cpp
    src/monte_carlo.cpp
    src/risk_decomposition.cpp
    src/stress_testing.cpp
    src/backtesting.cpp
    src/report.cpp
)

target_include_directories(risk_analytics_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(risk_analytics_core
    PUBLIC
        Eigen3::Eigen
        OpenMP::OpenMP_CXX
    PRIVATE
        risk_compile_options
)

add_executable(risk_analytics_cli
    src/main.cpp
)

target_link_libraries(risk_analytics_cli
    PRIVATE
        risk_analytics_core
        risk_compile_options
)

if(RISK_ENABLE_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)

    add_executable(risk_analytics_tests
        tests/test_smoke.cpp
        tests/test_phase2.cpp
        tests/test_phase3.cpp
        tests/test_phase4.cpp
        tests/test_phase5.cpp
        tests/test_phase6.cpp
        tests/test_extensions.cpp
    )

    target_link_libraries(risk_analytics_tests
        PRIVATE
            risk_analytics_core
            GTest::gtest_main
            risk_compile_options
    )

    gtest_discover_tests(risk_analytics_tests)
endif()

if(RISK_ENABLE_BENCHMARKS)
    include(FetchContent)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(risk_analytics_benchmarks
        benchmarks/bench_monte_carlo.cpp
    )

    target_link_libraries(risk_analytics_benchmarks
        PRIVATE
            risk_analytics_core
            benchmark::benchmark
            benchmark::benchmark_main
            risk_compile_options
    )

    add_executable(risk_analytics_bench_report
        benchmarks/benchmark_report.cpp
    )

    target_link_libraries(risk_analytics_bench_report
        PRIVATE
            risk_analytics_core
            risk_compile_options
    )
endif()