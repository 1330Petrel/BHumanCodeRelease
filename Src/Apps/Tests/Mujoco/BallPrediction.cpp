#include "Modules/Modeling/BallStateEstimator/BallPerceptOdometry.h"
#include "Modules/Modeling/BallStateEstimator/BallStateEstimateFilters.h"

#include <gtest/gtest.h>

namespace
{
  BallSpecification ball()
  {
    BallSpecification spec;
    spec.staticFriction = -0.3f;
    return spec;
  }

  void predict(RollingBallKalmanFilter& filter, float seconds,
               const Matrix2f& rotation = Matrix2f::Identity(), const Vector2f& translation = Vector2f::Zero())
  {
    filter.motionUpdate(rotation, translation, Vector4f::Zero(), Vector4f::Zero(), Matrix2f::Identity(), ball(), seconds);
  }
}

GTEST_TEST(BallPrediction, velocityRequiresAnEarlierMeasurement)
{
  FilteredBallPercept percept;
  FrameInfo frame;
  frame.time = 11;
  EXPECT_EQ(previousBallPerceptAge(percept, frame, 700), 0);
  percept.timeWhenSeen = 12;
  EXPECT_EQ(previousBallPerceptAge(percept, frame, 700), 0);
  frame.time = 12;
  EXPECT_EQ(previousBallPerceptAge(percept, frame, 700), 0);
  frame.time = 711;
  EXPECT_EQ(previousBallPerceptAge(percept, frame, 700), 699);
  frame.time = 712;
  EXPECT_EQ(previousBallPerceptAge(percept, frame, 700), 0);
}

GTEST_TEST(BallPrediction, pastPerceptsUseTheCurrentAxes)
{
  const Matrix2f covariance = Vector2f(100.f, 900.f).asDiagonal();
  FilteredBallPercept percept(Vector2f(20.f, 10.f), Vector2f(100.f, 0.f), covariance, 95.f, 1234);
  Matrix2f rotation;
  rotation << 0.f, 1.f, -1.f, 0.f;
  transformBallPercept(percept, rotation, Vector2f(5.f, 20.f));
  EXPECT_EQ(percept.positionOnField, Vector2f(5.f, -80.f));
  EXPECT_TRUE(percept.covOnField.diagonal() == Vector2f(900.f, 100.f));
  EXPECT_EQ(percept.positionInImage, Vector2f(20.f, 10.f));
  EXPECT_EQ(percept.timeWhenSeen, 1234u);
  transformBallPercept(percept, rotation.transpose(), Vector2f(20.f, -5.f));
  EXPECT_TRUE(percept.covOnField == covariance);
  EXPECT_EQ(percept.positionOnField, Vector2f(100.f, 0.f));
}

GTEST_TEST(BallPrediction, stoppingDoesNotTruncateRobotMotion)
{
  Matrix2f rotation;
  rotation << 0.f, -1.f, 1.f, 0.f;
  for(float seconds : {0.4f, 0.6f})
  {
    RollingBallKalmanFilter filter;
    filter.x << 100.f, -50.f, 120.f, 0.f;
    filter.timeOfLastCollision = 1234;
    predict(filter, seconds, rotation, Vector2f(-70.f, 60.f));
    EXPECT_EQ(filter.lastPosition, Vector2f(100.f, -50.f));
    EXPECT_TRUE(filter.getPosition().isApprox(Vector2f(-20.f, 184.f)));
    EXPECT_TRUE(filter.getVelocity().isZero());
    EXPECT_NEAR(filter.P(0, 0), 1.04f, 1e-6f);
    EXPECT_NEAR(filter.P(1, 1), 1.16f, 1e-6f);
    EXPECT_TRUE(filter.P.bottomRows<2>().isZero());
    const auto stationary = filter.toStationaryBallKalmanFilter();
    EXPECT_TRUE(stationary.P == filter.getPositionCovariance());
    EXPECT_EQ(stationary.x, filter.getPosition());
    EXPECT_EQ(stationary.lastPosition, filter.lastPosition);
    EXPECT_EQ(stationary.timeOfLastCollision, 1234u);
  }
}

GTEST_TEST(BallPrediction, covarianceMatchesTheDerivativeBeforeAndAfterStopping)
{
  const Eigen::Rotation2Dd turn(0.7);
  const Vector2d shift(31., -59.);
  for(float seconds : {0.15f, 0.73f})
  {
    RollingBallKalmanFilter filter;
    filter.x << -51.f, 200.f, 90.f, -120.f;
    filter.P << 12.f, 2.f, 1.f, -0.5f,
                2.f, 4.f, 0.f, 0.5f,
                1.f, 0.f, 8.f, 1.f,
                -0.5f, 0.5f, 1.f, 3.f;
    const Vector4d state = filter.x.cast<double>();
    const Matrix4d prior = filter.P.cast<double>();
    const auto reference = [&](const Vector4d& x)
    {
      const Vector2d direction = x.tail<2>().normalized();
      const double initial = x.tail<2>().norm();
      const double speed = std::max(0., initial - 300. * seconds);
      const double distance = (initial * initial - speed * speed) / 600.;
      Vector4d next;
      next << turn * (x.head<2>() + distance * direction) + shift, turn * (speed * direction);
      return next;
    };
    Matrix4d jacobian;
    for(int i = 0; i < 4; ++i)
    {
      const Vector4d step = 1e-4 * Vector4d::Unit(i);
      jacobian.col(i) = (reference(state + step) - reference(state - step)) / 2e-4;
    }
    predict(filter, seconds, turn.toRotationMatrix().cast<float>(), shift.cast<float>());
    EXPECT_TRUE(filter.x.cast<double>().isApprox(reference(state), 1e-6));
    EXPECT_TRUE(filter.P.cast<double>().isApprox(jacobian * prior * jacobian.transpose(), 1e-6));
    EXPECT_TRUE(filter.P == filter.P.transpose());
  }
}

GTEST_TEST(BallPrediction, zeroSpeedRetainsPositionAndAddsNoiseOnce)
{
  RollingBallKalmanFilter filter;
  filter.x << 30.f, 50.f, 0.f, 0.f;
  filter.motionUpdate(Matrix2f::Identity(), Vector2f(50.f, 20.f), Vector4f(1.f, 2.f, 3.f, 4.f),
                      Vector4f(5.f, 6.f, 0.f, 0.f), Matrix2f::Identity(), ball(), 0.6f);
  EXPECT_EQ(filter.x, Vector4f(80.f, 70.f, 0.f, 0.f));
  EXPECT_TRUE(filter.P.diagonal() == Vector4f(7.f, 9.f, 3.f, 4.f));
}

GTEST_TEST(BallPrediction, invalidCameraCannotProveAMissedDetection)
{
  CameraInfo info;
  info.width = 640;
  info.height = 480;
  info.opticalCenter = Vector2f(320.f, 240.f);
  info.focalLength = info.focalLengthHeight = 400.f;
  CameraMatrix camera(Pose3f(0.f, 0.f, 500.f));
  const Vector2f ballPosition(1500.f, 0.f);
  EXPECT_TRUE(BallLocatorTools::ballShouldBeVisibleInCurrentImage(ballPosition, 95.f, camera, info, BodyContour()));
  camera.isValid = false;
  EXPECT_FALSE(BallLocatorTools::ballShouldBeVisibleInCurrentImage(ballPosition, 95.f, camera, info, BodyContour()));
}
