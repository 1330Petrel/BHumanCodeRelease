#pragma once

#include "MathBase/Eigen.h"
#include <array>

namespace CameraRotation
{
  /** The inverse camera transform uses the transpose. Allow text rounding, never reflections. */
  inline bool isValid(const std::array<float, 9>& matrix)
  {
    const Eigen::Map<const Eigen::Matrix<float, 3, 3, Eigen::RowMajor>> rotation(matrix.data());
    return rotation.isUnitary(1e-4f) && rotation.determinant() > 0.f;
  }
}
