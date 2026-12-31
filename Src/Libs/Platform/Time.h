#pragma once

class Time
{
public:
  /** returns the current system time in milliseconds*/
  static unsigned getCurrentSystemTime();

  /** returns the real system time in milliseconds (never the simulated one)*/
  static unsigned getRealSystemTime();

  /** returns an offset used to convert the time to the time provided by this class. */
  static unsigned long long getSystemTimeBase();

  /** Per-thread microseconds, measured as CPU time on Linux/macOS and elapsed time on Windows. */
  static unsigned long long getCurrentThreadTime();

  /** returns the time since aTime*/
  static int getTimeSince(unsigned aTime);

  /** returns the real time since aTime*/
  static int getRealTimeSince(unsigned aTime);

#ifndef TARGET_ROBOT
  /** Initializes the system time. */
  static void initialize();

  /** De-initializes the system time. */
  static void deinitialize();

  /** Switches simulated time on/off. */
  static void setSimulatedTime(bool on);

  /** Adds dt to the simulated time. */
  static void addSimulatedTime(int dt);
#endif
};

inline int Time::getTimeSince(unsigned aTime)
{
  return static_cast<int>(getCurrentSystemTime() - aTime);
}

inline int Time::getRealTimeSince(unsigned aTime)
{
  return static_cast<int>(getRealSystemTime() - aTime);
}
