/**
 * @file Modules/Infrastructure/RobotHealthProvider.h
 * This file declares a module that provides information about the robot's health.
 * @author Tim Laue
 */

#pragma once

#include "Framework/Module.h"
#include "Math/RingBufferWithSum.h"
#include "Representations/Infrastructure/FrameInfo.h"
#include "Representations/Infrastructure/RobotHealth.h"
#include "Representations/Infrastructure/SensorData/JointSensorData.h"
#include "Representations/Infrastructure/SensorData/SystemSensorData.h"
#include "Streaming/EnumIndexedArray.h"

MODULE(RobotHealthProvider,
{,
  REQUIRES(FrameInfo),
  REQUIRES(JointSensorData),
  REQUIRES(MotionRobotHealth),
  REQUIRES(SystemSensorData),
  PROVIDES(RobotHealth),
  LOADS_PARAMETERS(
  {,
    (char) batteryLow, /**< The battery level (in %) below which the robot gives low battery warnings. */
    (char) batteryCritical, /**< The battery level (in %) below which the warnings say "critical" and are repeated twice as often. */
    (unsigned) timeBetweenBatteryWarnings, /**< The time between two low battery warnings (in ms). */
    (int) cpuHeat,
    (unsigned) timeBetweenHeatScreams,
    (bool) enableName, /**< The robots mentions its name when complaining, if true */
  }),
});

/**
 * @class RobotHealthProvider
 * A module that provides information about the robot's health
 */
class RobotHealthProvider : public RobotHealthProviderBase
{
  RingBufferWithSum<unsigned, 30> timeBuffer; /**< Buffered timestamps of previous executions */
  unsigned lastExecutionTime = 0;
  unsigned lastRelaxedHealthComputation = 0;
  unsigned lastBatteryWarning = 0; /**< When was the last low battery warning given? */
  int batteryLevelAtLastWarning = 0; /**< The battery level (in %) at the last warning (0 = no warning given). */
  unsigned highTemperatureSince = 0;
  unsigned highCPUTemperatureSince = 0;
  unsigned lastMotionFrameDropTimestamp = 0;
#ifdef TARGET_ROBOT
  unsigned int lastWlanCheckedTime = 0;
#endif

  /** The main function, called every cycle
   * @param robotHealth The data struct to be filled
   */
  void update(RobotHealth& robotHealth) override;
};
