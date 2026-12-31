#pragma once

#include "Math/Rotation.h"
#include <array>
#include <cmath>
#include <optional>

namespace MujocoK1
{
  /** Anchor planar odometry to the first real Motion sample, keeping the IMU unchanged. */
  class Heading
  {
    std::optional<Quaternionf> previous;
    float origin = 0.f;
    float relative = 0.f;
    bool tilted = false;

  public:
    float previewOffset(const std::array<float, 3>& angles, bool previouslyUpright)
    {
      const auto& [roll, pitch, yaw] = angles;
      const Quaternionf rotation = Rotation::Euler::fromAngles(roll, pitch, yaw);
      const Matrix3f axes = rotation.toRotationMatrix();
      if(axes(2, 2) <= std::cos(pi_4))
        tilted = true;
      else if(previouslyUpright)
        tilted = false;

      // A tilted start uses the sender's yaw convention. Upright, project the
      // forward axis so equivalent ZYX branches always give the same heading.
      if(!previous)
        origin = tilted ? std::remainder(yaw, pi2) : std::atan2(axes(1, 0), axes(0, 0));
      else if(!tilted)
        relative = Angle::normalize(std::atan2(axes(1, 0), axes(0, 0)) - origin);
      else
      {
        // Extract only the relative twist about ground Z. A half turn about
        // a horizontal axis has no unique twist, so retain the last heading.
        const Quaternionf delta = rotation * previous->conjugate();
        if(std::hypot(delta.w(), delta.z()) > 1e-6f)
          relative = Angle::normalize(relative + 2.f * std::atan2(delta.z(), delta.w()));
      }
      previous = rotation;
      // The native provider subtracts this offset and defers turns during falls.
      return Angle::normalize(Rotation::Euler::getZAngle(rotation) - relative);
    }
  };
}
