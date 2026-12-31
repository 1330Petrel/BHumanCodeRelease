/**
 * @file Rotation.h
 * Rotation related functionality
 * @author Alexis Tsogias
 */

#pragma once

#include "MathBase/Angle.h"
#include "MathBase/Approx.h"
#include "MathBase/Eigen.h"

namespace Rotation
{
  Quaternionf aroundX(float angle);
  Quaternionf aroundY(float angle);
  Quaternionf aroundZ(float angle);

  /**
   * The spherical linear interpolation (slerp) between the two rotations.
   * Where interpolate(0.0f, q1, q2) = q1 and interpolate(1.0f, q1, q2) = q2.
   * @param t interpolation factor. Range: [0.0f, 1.0f].
   */
  Quaternionf interpolate(float t, const Quaternionf& q1, const Quaternionf& q2);

  Quaternionf removeZRotation(const Quaternionf& rotation);
  Quaternionf splitOffZRotation(const Quaternionf& rotation, Quaternionf& zRot);

  namespace Euler
  {
    // Euler angles are expressed in z y x manner.

    Quaternionf fromAngles(float x, float y, float z);
    Quaternionf fromAngles(const Vector3a& rotation);
    Quaternionf fromAngles(const Vector3f& rotation);
    Vector3f getAngles(const Quaternionf& rot);
    float getXAngle(const Quaternionf& rot);
    float getYAngle(const Quaternionf& rot);
    float getZAngle(const Quaternionf& rot);
  }

  namespace AngleAxis
  {
    // Do not miss-interpret the vectors as Euler angles!
    Vector3f pack(const AngleAxisf& angleAxis);
    AngleAxisf unpack(const Vector3f& angleAxisVec);
  }
}

inline Quaternionf Rotation::aroundX(float angle)
{
  return Quaternionf(AngleAxisf(angle, Vector3f::UnitX()));
}

inline Quaternionf Rotation::aroundY(float angle)
{
  return Quaternionf(AngleAxisf(angle, Vector3f::UnitY()));
}

inline Quaternionf Rotation::aroundZ(float angle)
{
  return Quaternionf(AngleAxisf(angle, Vector3f::UnitZ()));
}

inline Quaternionf Rotation::interpolate(float t, const Quaternionf& q1, const Quaternionf& q2)
{
  return q1.slerp(t, q2);
}

inline Quaternionf Rotation::removeZRotation(const Quaternionf& rotation)
{
  const Vector3f& z = Vector3f::UnitZ();
  const Vector3f zR = rotation.inverse() * z;
  const Vector3f c = zR.cross(z);
  const float sin = c.norm();
  const float cos = zR.dot(z);
  if(Approx::isZero(sin))
    if(cos < 0.f) // 180 degree rotation
      return rotation; // There's no unique decomposition.
    else
      return Quaternionf::Identity();
  else
  {
    const float angle = std::atan2(sin, cos);
    return Quaternionf(AngleAxisf(angle, c.normalized()));
  }
}

inline Quaternionf Rotation::splitOffZRotation(const Quaternionf& rotation, Quaternionf& zRot)
{
  const Quaternionf xyRot = removeZRotation(rotation);
  zRot = rotation * xyRot.inverse();
  return xyRot;
}

inline Quaternionf Rotation::Euler::fromAngles(float x, float y, float z)
{
  return AngleAxisf(z, Vector3f::UnitZ()) * AngleAxisf(y, Vector3f::UnitY()) * AngleAxisf(x, Vector3f::UnitX());
}

inline Quaternionf Rotation::Euler::fromAngles(const Vector3a& rotation)
{
  return fromAngles(rotation.x(), rotation.y(), rotation.z());
}

inline Quaternionf Rotation::Euler::fromAngles(const Vector3f& rotation)
{
  return fromAngles(rotation.x(), rotation.y(), rotation.z());
}

inline Vector3f Rotation::Euler::getAngles(const Quaternionf& rot)
{
  Matrix3f mat = rot.normalized().toRotationMatrix();
  float y1;
  if(std::abs(mat(2, 0)) < 0.999999f)
    y1 = -std::asin(mat(2, 0));
  else
  {
    // Near a pole, cancellation in the small matrix entries can erase yaw.
    mat = rot.cast<double>().normalized().toRotationMatrix().cast<float>();
    const float cy = std::hypot(mat(0, 0), mat(1, 0));
    if(cy <= 1e-6f)
      return Vector3f(std::atan2(-mat(1, 2), mat(1, 1)), std::copysign(pi_2, -mat(2, 0)), 0.f);
    y1 = std::atan2(-mat(2, 0), cy);
  }

  const float y2 = pi - y1;
  const float cy1 = std::cos(y1);
  const float cy2 = std::cos(y2);
  const Vector3f v1(std::atan2(mat(2, 1) / cy1, mat(2, 2) / cy1), y1, std::atan2(mat(1, 0) / cy1, mat(0, 0) / cy1));
  const Vector3f v2(std::atan2(mat(2, 1) / cy2, mat(2, 2) / cy2), y2, std::atan2(mat(1, 0) / cy2, mat(0, 0) / cy2));
  return v1.squaredNorm() < v2.squaredNorm() ? v1 : v2;
}

inline float Rotation::Euler::getXAngle(const Quaternionf& rot)
{
  return getAngles(rot).x();
}

inline float Rotation::Euler::getYAngle(const Quaternionf& rot)
{
  return getAngles(rot).y();
}

inline float Rotation::Euler::getZAngle(const Quaternionf& rot)
{
  return getAngles(rot).z();
}

inline Vector3f Rotation::AngleAxis::pack(const AngleAxisf& angleAxis)
{
  const float angle = angleAxis.angle();
  if(Approx::isZero(angle))
    return Vector3f::Zero();
  else
    return angleAxis.axis().normalized(angle);
}

inline AngleAxisf Rotation::AngleAxis::unpack(const Vector3f& angleAxisVec)
{
  const float angle = angleAxisVec.norm();
  if(Approx::isZero(angle))
    return AngleAxisf::Identity();
  else
    return AngleAxisf(angle, angleAxisVec.normalized());
}
