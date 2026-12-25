#include "risk_analytics/version.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <gtest/gtest.h>
#include <omp.h>

TEST(SmokeTest, VersionAndOpenMP) {
    EXPECT_EQ(risk_analytics::engine_version(), "0.1.0");
    EXPECT_GE(risk_analytics::max_openmp_threads(), 1);
}

TEST(SmokeTest, EigenCholesky) {
    Eigen::Matrix2d cov;
    cov << 4.0, 2.0,
           2.0, 3.0;

    const Eigen::LLT<Eigen::Matrix2d> llt(cov);
    ASSERT_EQ(llt.info(), Eigen::Success);

    const Eigen::Matrix2d lower = llt.matrixL();
    const Eigen::Matrix2d reconstructed = lower * lower.transpose();
    EXPECT_TRUE(reconstructed.isApprox(cov, 1e-12));
}

TEST(SmokeTest, OpenMPReduction) {
    long long total = 0;
#pragma omp parallel for reduction(+ : total)
    for (int i = 0; i < 1000; ++i) {
        total += i;
    }
    EXPECT_EQ(total, 499500);
}