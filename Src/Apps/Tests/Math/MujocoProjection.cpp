#include "Modules/Perception/ImagePreprocessors/BodyContourProvider.h"
#include "Tools/Math/Projection.h"
#include <gtest/gtest.h>

namespace
{
  CameraInfo camera()
  {
    CameraInfo info;
    info.width = 544;
    info.height = 448;
    info.opticalCenter = Vector2f(252.f, 223.f);
    info.focalLength = 200.f;
    info.focalLengthHeight = 240.f;
    return info;
  }
}

GTEST_TEST(MujocoProjection, clipsSegmentsInsteadOfRejectingOffscreenEndpoints)
{
  const CameraInfo info = camera();
  BodyContour body;
  body.cameraResolution = Vector2i(info.width, info.height);
  BodyContourProvider::addSegment(body, info, Vector3f(100, -200, 10), Vector3f(100, 200, 10));
  ASSERT_EQ(body.lines.size(), 1u);
  for(int x : {0, 252, 543})
  {
    EXPECT_EQ(body.getBottom(x, info.height), 199);
    EXPECT_TRUE(body.isValidPoint(Vector2i(x, 198)));
    EXPECT_FALSE(body.isValidPoint(Vector2i(x, 200)));
  }
  EXPECT_EQ(body.getBottom(544, info.height), info.height);

  BodyContourProvider::addSegment(body, info, Vector3f(100, 20, 100), Vector3f(100, -20, 100));
  EXPECT_EQ(body.getBottom(252, info.height), -17);
  int y = info.height;
  body.clipBottom(252, y, info.height);
  EXPECT_EQ(y, 0);
  EXPECT_FALSE(body.isValidPoint(Vector2i(252, 0)));
  EXPECT_EQ(body.getMaxY(), 0);
  EXPECT_EQ(body.getBottom(543, info.height), 199);
}

GTEST_TEST(MujocoProjection, horizontalScansStayBetweenBodyEdges)
{
  BodyContour body;
  body.lines.emplace_back(Vector2i(0, 0), Vector2i(100, 100));
  body.lines.emplace_back(Vector2i(400, 100), Vector2i(500, 0));
  for(int y : {25, 75})
  {
    EXPECT_EQ(body.getRightEdge(y, 500), y);
    EXPECT_EQ(body.getLeftEdge(y, 500), 500 - y);
    for(int x : {60, 440})
      EXPECT_EQ(body.isValidPoint(Vector2i(x, y)), y <= 60);
  }
}

GTEST_TEST(MujocoProjection, leftBorderContactDoesNotLowerTheScanLimit)
{
  const CameraInfo info = camera();
  BodyContour body;
  body.cameraResolution = Vector2i(info.width, info.height);
  // Project from u=-2 to u=0 or u=0.5. Neither reaches the next column.
  for(float end : {126.f, 125.75f})
    BodyContourProvider::addSegment(body, info, Vector3f(100, 127, 0), Vector3f(100, end, 10));
  EXPECT_TRUE(body.lines.empty());
  EXPECT_EQ(body.getMaxY(), info.height - 1);

  // A vertical segment inside the image still intersects horizontal scans.
  BodyContourProvider::addSegment(body, info, Vector3f(100, 0, 0), Vector3f(100, 0, 10));
  ASSERT_EQ(body.lines.size(), 1u);
  int x;
  ASSERT_TRUE(body.lines.front().xAt(210, x));
  EXPECT_EQ(x, 252);
}

GTEST_TEST(MujocoProjection, nearPlaneClipsBeforePerspectiveDivision)
{
  const auto info = camera();
  BodyContour body;
  BodyContourProvider::addSegment(body, info, Vector3f(-2, 1, 0), Vector3f(0, 0, 0));
  BodyContourProvider::addSegment(body, info, Vector3f(100, 200, 0), Vector3f(100, 201, 0));
  BodyContourProvider::addSegment(body, info, Vector3f(100, 0, -100), Vector3f(100, 1, -100));
  EXPECT_TRUE(body.lines.empty());
  // At the 1 mm near plane the segment has Y=0.5 mm, projecting to u=152.
  BodyContourProvider::addSegment(body, info, Vector3f(3, 0, 0), Vector3f(-1, 1, 0));
  ASSERT_EQ(body.lines.size(), 1u);
  EXPECT_EQ(body.lines.front().p1, Vector2i(152, 223));
  EXPECT_EQ(body.lines.front().p2, Vector2i(252, 223));
}

GTEST_TEST(MujocoProjection, wideIntermediateAndHalfOpenIntervals)
{
  const BodyContour::Line line(Vector2i(-50000, -50000), Vector2i(100, 100));
  int x, y;
  ASSERT_TRUE(line.yAt(0, y));
  ASSERT_TRUE(line.xAt(0, x));
  EXPECT_EQ(x, 0);
  EXPECT_EQ(y, 0);
  EXPECT_FALSE(line.yAt(100, y));
  EXPECT_FALSE(line.xAt(100, x));
  const BodyContour::Line reverse(Vector2i(-50000, 50000), Vector2i(100, -100));
  ASSERT_TRUE(reverse.xAt(0, x));
  ASSERT_TRUE(reverse.yAt(0, y));
  EXPECT_EQ(x, 0);
  EXPECT_EQ(y, 0);
}

GTEST_TEST(MujocoProjection, horizonRaysHaveZeroWorldHeight)
{
  CameraInfo info = camera();
  for(float roll : {-.45f, .45f, 1.5707963f, 2.8f})
  {
    CameraMatrix pose;
    pose.rotation.rotateY(.2f);
    pose.rotation.rotateX(roll);
    const auto horizon = Projection::calculateHorizon(pose, info);
    EXPECT_NEAR(horizon.direction.norm(), 1.f, 1e-6f);
    for(float offset : {-300.f, 0.f, 300.f})
    {
      const Vector2f pixel = horizon.base + horizon.direction * offset;
      const Vector3f ray(1.f, (info.opticalCenter.x() - pixel.x()) / info.focalLength,
                         (info.opticalCenter.y() - pixel.y()) / info.focalLengthHeight);
      EXPECT_NEAR((pose.rotation * ray).z(), 0.f, 1e-6f);
    }
  }
}

GTEST_TEST(MujocoProjection, angleProjectionUsesBothFocalLengths)
{
  CameraMatrix pose;
  Vector2f pixel;
  ASSERT_TRUE(Projection::calculatePointByAngles(Vector2f(0.f, std::atan(.5f)), pose, camera(), pixel));
  EXPECT_NEAR(pixel.x(), 252.f, 1e-4f);
  EXPECT_NEAR(pixel.y(), 103.f, 1e-4f);
}

GTEST_TEST(MujocoProjection, k1BallVerticalTangents)
{
  auto info = camera();
  info.opticalCenter = Vector2f(272.f, 224.f);
  info.focalLength = 208.712941f;
  info.focalLengthHeight = 208.883379f;
  constexpr float radius = 95.f, range = 1000.f;
  CameraMatrix pose;
  pose.translation.z() = radius;
  Geometry::Circle image;
  ASSERT_TRUE(Projection::calculateBallInImage(Vector2f(range, 0), pose, info, radius, image));
  EXPECT_NEAR(image.center.y(), info.opticalCenter.y(), 1e-4f);
  EXPECT_NEAR(image.radius, info.focalLengthHeight * radius / std::sqrt(range * range - radius * radius), 1e-4f);
}
