/**
 * @file BodyContourProvider.cpp
 * This file implements a module that provides the contour of the robot's body in the image.
 * The contour can be used to exclude the robot's body from image processing.
 * @author Thomas Röfer
 */

#include "BodyContourProvider.h"
#include "Debugging/DebugDrawings3D.h"
#include <limits>

void BodyContourProvider::update(BodyContour& bodyContour)
{
  DECLARE_DEBUG_DRAWING3D("module:BodyContourProvider:contour", "robot");

  bodyContour.cameraResolution.x() = theCameraInfo.width;
  bodyContour.cameraResolution.y() = theCameraInfo.height;
  bodyContour.lines.clear();

  robotCameraMatrixInverted = theRobotCameraMatrix.inverse();
  add(Pose3f(), torso, 1, bodyContour);
  add(theRobotModel.limbs[Limbs::bicepsLeft], upperArm, 1, bodyContour);
  add(theRobotModel.limbs[Limbs::bicepsRight], upperArm, -1, bodyContour);
  add(theRobotModel.limbs[Limbs::foreArmLeft], lowerArm, 1, bodyContour);
  add(theRobotModel.limbs[Limbs::foreArmRight], lowerArm, -1, bodyContour);
  add(theRobotModel.limbs[Limbs::thighLeft], upperLeg, 1, bodyContour);
  add(theRobotModel.limbs[Limbs::thighRight], upperLeg, -1, bodyContour);
  add(theRobotModel.limbs[Limbs::footLeft], foot, 1, bodyContour);
  add(theRobotModel.limbs[Limbs::footRight], foot, -1, bodyContour);
}

void BodyContourProvider::add(const Pose3f& origin, const std::vector<Vector3f>& c, float sign,
                              BodyContour& bodyContour) const
{
  Vector3f previous, previousCamera;
  bool start = true;
  for(const auto& vertex : c)
  {
    if(vertex.x() == 10000)
    {
      start = true;
      continue;
    }

    const Vector3f point = origin * Vector3f(vertex.x(), vertex.y() * sign, vertex.z());
    const Vector3f cameraPoint = robotCameraMatrixInverted * point;
    if(!start)
    {
      addSegment(bodyContour, theCameraInfo, previousCamera, cameraPoint);
      COMPLEX_DRAWING3D("module:BodyContourProvider:contour")
        LINE3D("module:BodyContourProvider:contour", previous.x(), previous.y(), previous.z(), point.x(), point.y(), point.z(), 1, ColorRGBA(255, 0, 0));
    }
    previous = point;
    previousCamera = cameraPoint;
    start = false;
  }
}

void BodyContourProvider::addSegment(BodyContour& contour, const CameraInfo& camera, Vector3f a, Vector3f b)
{
  constexpr float nearPlane = 1.f; // mm, along camera X
  if(a.x() > b.x())
    std::swap(a, b);
  if(b.x() <= nearPlane)
    return;
  if(a.x() < nearPlane)
  {
    a += (b - a) * ((nearPlane - a.x()) / (b.x() - a.x()));
    a.x() = nearPlane;
  }

  const auto project = [&](const Vector3f& p) -> Vector2d
  {
    return camera.opticalCenter.cast<double>() - p.tail<2>().cast<double>().cwiseProduct(
             Vector2d(camera.focalLength, camera.focalLengthHeight)) / p.x();
  };
  Vector2d left = project(a), right = project(b);
  if(!left.allFinite() || !right.allFinite())
    return;
  if(left.x() > right.x())
    std::swap(left, right);
  // An exclusive right end that truncates to column zero cannot limit either scan.
  if(right.x() < 1. || left.x() >= camera.width)
    return;

  // yAt uses [left, right). Keep the last column and negative heights:
  // an edge above the image still obscures the entire column below it.
  const auto yAt = [&](double x)
  {
    return std::lerp(left.y(), right.y(), (x - left.x()) / (right.x() - left.x()));
  };
  if(left.x() < 0)
    left = Vector2d(0, yAt(0));
  if(right.x() > camera.width)
    right = Vector2d(camera.width, yAt(camera.width));
  if(std::min(left.y(), right.y()) >= camera.height ||
     std::max(std::abs(left.y()), std::abs(right.y())) > std::numeric_limits<int>::max())
    return;
  contour.lines.emplace_back(left.cast<int>(), right.cast<int>());
}

MAKE_MODULE(BodyContourProvider);
