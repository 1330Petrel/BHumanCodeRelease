#include "Time.h"
#ifndef TARGET_ROBOT
#include <mutex>
#endif
#ifdef WINDOWS
#include <Windows.h>
#else
#include "Platform/BHAssert.h"
#include <time.h>
#endif

namespace
{
  unsigned long long systemMilliseconds()
  {
#ifdef MACOS
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000000;
#elif defined WINDOWS
    return timeGetTime();
#elif defined LINUX
    timespec ts;
#if defined TARGET_ROBOT && (defined __arm64__ || defined __aarch64__)
    // Booster camera and packet timestamps use the realtime epoch.
    VERIFY(clock_gettime(CLOCK_REALTIME, &ts) == 0);
#else
    VERIFY(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
#endif
    return ts.tv_sec * 1000ull + ts.tv_nsec / 1000000;
#endif
  }

#ifndef TARGET_ROBOT
  // Switching modes changes the meaning of the stored value. Readers must
  // observe the mode, value and any real-time sample in one transaction.
  enum class ClockMode { system, relative, simulated };
  std::mutex clockMutex;
  ClockMode mode = ClockMode::system;
  unsigned clockValue = 0;
#endif
}

#ifndef TARGET_ROBOT
void Time::initialize()
{
  const std::lock_guard lock(clockMutex);
  clockValue = 100000u - getRealSystemTime();
  mode = ClockMode::relative;
}

void Time::deinitialize()
{
  const std::lock_guard lock(clockMutex);
  mode = ClockMode::system;
}

void Time::setSimulatedTime(bool on)
{
  const std::lock_guard lock(clockMutex);
  if(on && mode == ClockMode::relative)
  {
    clockValue += getRealSystemTime();
    mode = ClockMode::simulated;
  }
  else if(!on && mode == ClockMode::simulated)
  {
    clockValue -= getRealSystemTime();
    mode = ClockMode::relative;
  }
}

void Time::addSimulatedTime(int dt)
{
  const std::lock_guard lock(clockMutex);
  if(mode == ClockMode::simulated)
    clockValue += static_cast<unsigned>(dt);
}
#endif

unsigned Time::getCurrentSystemTime()
{
#ifndef TARGET_ROBOT
  const std::lock_guard lock(clockMutex);
  if(mode == ClockMode::simulated)
    return clockValue;
  if(mode == ClockMode::relative)
    return getRealSystemTime() + clockValue;
#endif
  return getRealSystemTime();
}

unsigned long long Time::getSystemTimeBase()
{
  // Zero is reserved for missing timestamps.
  static const unsigned long long base = systemMilliseconds() - 100000ull;
  return base;
}

unsigned Time::getRealSystemTime()
{
  const auto base = getSystemTimeBase();
  return static_cast<unsigned>(systemMilliseconds() - base);
}

unsigned long long Time::getCurrentThreadTime()
{
#ifdef MACOS
  const auto time = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) / 1000;
#elif defined WINDOWS
  static const auto frequency = []
  {
    LARGE_INTEGER value;
    QueryPerformanceFrequency(&value);
    return value.QuadPart;
  }();
  LARGE_INTEGER ticks;
  QueryPerformanceCounter(&ticks);
  // Convert whole seconds separately to avoid overflowing long-running counters.
  const auto time = ticks.QuadPart / frequency * 1000000ull + ticks.QuadPart % frequency * 1000000ull / frequency;
#elif defined LINUX
  timespec ts;
  VERIFY(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0);
  const auto time = ts.tv_sec * 1000000ull + ts.tv_nsec / 1000;
#endif
  thread_local const auto first = time;
  return time - first + 1000000ull;
}
