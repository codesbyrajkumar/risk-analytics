#include <Eigen/Dense>
#include <benchmark/benchmark.h>

static void BM_EigenMatVec(benchmark::State& state) {
    const Eigen::Index dim = static_cast<Eigen::Index>(state.range(0));
    const Eigen::MatrixXd mat = Eigen::MatrixXd::Identity(dim, dim);
    const Eigen::VectorXd vec = Eigen::VectorXd::Ones(dim);
    Eigen::VectorXd out(dim);

    for (auto _ : state) {
        out.noalias() = mat * vec;
        benchmark::DoNotOptimize(out.data());
    }
}

BENCHMARK(BM_EigenMatVec)->Arg(64)->Arg(256);