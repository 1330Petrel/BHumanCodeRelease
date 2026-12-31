#pragma once

#include "Math/Covariance.h"
#include "Representations/Infrastructure/FrameInfo.h"
#include "Representations/Modeling/FilteredBallPercepts.h"

/** Zero means there is no earlier measurement usable for velocity estimation. */
inline int previousBallPerceptAge(const FilteredBallPercept& percept, const FrameInfo& frame, int timeout)
{
  const int age = frame.getTimeSince(percept.timeWhenSeen);
  return percept.timeWhenSeen != 0 && age > 0 && age < timeout ? age : 0;
}

/** Express a past measurement in the current robot frame, retaining its capture time and pixels. */
inline void transformBallPercept(FilteredBallPercept& percept, const Matrix2f& rotation, const Vector2f& translation)
{
  percept.positionOnField = rotation * percept.positionOnField + translation;
  percept.covOnField = rotation * percept.covOnField * rotation.transpose();
  Covariance::fixCovariance(percept.covOnField);
}
