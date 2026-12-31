#pragma once

#include "Representations/Sensing/SensorDataHistory.h"

namespace ExposureHistory
{
  struct Sample
  {
    const SensorDataHistory::SensorData* data;
    bool inWindow;
  };

  // Samples are oldest first. Compare on the wrapping millisecond clock.
  inline Sample select(const SensorDataHistory& history, unsigned exposure)
  {
    const auto& frames = history.sensorData;
    if(frames.empty())
      return {nullptr, false};
    for(auto i = frames.rbegin(); i != frames.rend(); ++i)
      if(static_cast<int>(exposure - i->timestamp) >= 0)
        return {&*i, static_cast<int>(frames.back().timestamp - exposure) >= 0};
    // Clamp to a single, explicitly out-of-window tick at cold start.
    return {&frames.front(), false};
  }
}
