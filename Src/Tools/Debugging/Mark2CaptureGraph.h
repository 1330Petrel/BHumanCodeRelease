#pragma once

#include <cstddef>
#include <cstdint>

namespace Mark2CaptureGraph
{
  struct DetectorResult
  {
    std::uint64_t startedNs = 0;
    std::uint64_t finishedNs = 0;
    std::size_t ballCandidates = 0;
  };

  inline thread_local std::uint64_t currentFrame = 0;
  inline thread_local DetectorResult detector;
  inline thread_local std::uint64_t incomingMotionFrame = 0;
  inline thread_local std::uint64_t lastMotionFrame = 0;
  inline thread_local std::uint64_t firstMotionFrame = 0;

  inline void setCurrentFrame(std::uint64_t frame)
  {
    currentFrame = frame;
  }

  inline std::uint64_t firstMotionRequestFrame()
  {
    return firstMotionFrame;
  }
}
