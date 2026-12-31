#pragma once

#include "Math/Covariance.h"
#include "Representations/Modeling/FilteredBallPercepts.h"

/** Express a past measurement in the current robot frame, retaining its capture time and pixels. */
inline void transformBallPercept(FilteredBallPercept& percept, const Matrix2f& rotation, const Vector2f& translation)
{
  percept.positionOnField = rotation * percept.positionOnField + translation;
  percept.covOnField = rotation * percept.covOnField * rotation.transpose();
  Covariance::fixCovariance(percept.covOnField);
}
