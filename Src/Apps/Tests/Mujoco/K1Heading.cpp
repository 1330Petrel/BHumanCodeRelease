#include "Apps/MujocoK1/Heading.h"
#include <gtest/gtest.h>

namespace
{
  float preview(MujocoK1::Heading& heading, std::array<float, 3> angles, bool upright = true)
  {
    const auto& [roll, pitch, yaw] = angles;
    const float measured = Rotation::Euler::getZAngle(Rotation::Euler::fromAngles(roll, pitch, yaw));
    return Angle::normalize(measured - heading.previewOffset(angles, upright));
  }
}

GTEST_TEST(K1Heading, AnchorsTheFirstSampleAcrossYawWrapAndEquivalentEulerBranches)
{
  MujocoK1::Heading heading;
  EXPECT_NEAR(preview(heading, {0.f, 0.f, -pi + .04f}), 0.f, 1e-6f);
  EXPECT_NEAR(preview(heading, {0.f, 0.f, pi - .02f}), -.06f, 1e-6f);
  EXPECT_NEAR(preview(heading, {pi, pi, -.02f}), -.06f, 1e-6f);
  MujocoK1::Heading alternate;
  EXPECT_NEAR(preview(alternate, {pi, pi, .4f}), 0.f, 1e-6f);
  EXPECT_NEAR(preview(alternate, {0.f, 0.f, .5f - pi}), .1f, 1e-6f);
}

GTEST_TEST(K1Heading, TracksOnlyGroundTwistNearEitherVerticalPole)
{
  for(const float sign : {-1.f, 1.f})
  {
    MujocoK1::Heading heading;
    const float pitch = sign * (pi_2 - .001f);
    EXPECT_NEAR(preview(heading, {0.f, pitch, .4f}), 0.f, 1e-6f);
    EXPECT_NEAR(preview(heading, {sign * 1.2f, pitch, 1.6f}), 0.f, 2e-6f);
    EXPECT_NEAR(preview(heading, {sign * 1.2f, pitch, 1.8f}), .2f, 2e-6f);
    EXPECT_NEAR(preview(heading, {0.f, 0.f, .6f}), .2f, 1e-6f);
  }
}

GTEST_TEST(K1Heading, WaitsForConfirmedRecoveryBeforeReanchoring)
{
  MujocoK1::Heading heading;
  EXPECT_NEAR(preview(heading, {0.f, 0.f, 0.f}), 0.f, 1e-6f);
  EXPECT_NEAR(preview(heading, {pi, 0.f, 0.f}), 0.f, 1e-6f);
  // A second horizontal half turn returns the robot upright facing backwards.
  EXPECT_NEAR(preview(heading, {pi, pi, 0.f}, false), 0.f, 1e-6f);
  EXPECT_NEAR(std::abs(preview(heading, {pi, pi, 0.f})), pi, 1e-6f);
}
