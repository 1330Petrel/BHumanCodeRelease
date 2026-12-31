#include "Platform/Time.h"
#include <array>
#include <barrier>
#include <thread>
#include <gtest/gtest.h>

GTEST_TEST(Time, ThreadOrigins)
{
  std::array<std::thread, 6> readers;
  std::array<unsigned long long, 6> bases;
  std::barrier start(readers.size());
  for(size_t i = 0; i < readers.size(); ++i)
    readers[i] = std::thread([&, i]
    {
      start.arrive_and_wait();
      const auto first = Time::getCurrentThreadTime();
      bases[i] = Time::getSystemTimeBase();
      EXPECT_EQ(first, 1000000ull);
      EXPECT_GE(Time::getCurrentThreadTime(), first);
    });
  for(auto& reader : readers)
    reader.join();
  for(const auto base : bases)
    EXPECT_EQ(base, Time::getSystemTimeBase());
}

GTEST_TEST(Time, SimulatedOffsets)
{
  Time::initialize();
  Time::setSimulatedTime(true);
  const auto first = Time::getCurrentSystemTime();
  Time::addSimulatedTime(10);
  Time::setSimulatedTime(true);
  EXPECT_EQ(Time::getTimeSince(first), 10);
  Time::addSimulatedTime(-15);
  EXPECT_EQ(Time::getTimeSince(first), -5);
  Time::setSimulatedTime(false);
  const auto resumed = Time::getCurrentSystemTime();
  Time::addSimulatedTime(-100000);
  EXPECT_GE(Time::getCurrentSystemTime(), resumed);
  Time::deinitialize();
  const auto real = Time::getRealSystemTime();
  EXPECT_GE(Time::getCurrentSystemTime(), real);
}

GTEST_TEST(Time, SwitchWhileReading)
{
  Time::initialize();
  std::array<std::thread, 4> readers;
  std::barrier start(readers.size() + 1);
  for(auto& reader : readers)
    reader = std::thread([&]
    {
      start.arrive_and_wait();
      auto previous = Time::getCurrentSystemTime();
      for(int i = 0; i < 2000; ++i)
      {
        const auto current = Time::getCurrentSystemTime();
        ASSERT_GE(current, previous);
        previous = current;
      }
    });
  start.arrive_and_wait();
  for(int i = 0; i < 1000; ++i)
  {
    Time::setSimulatedTime(true);
    Time::addSimulatedTime(1);
    Time::setSimulatedTime(false);
  }
  for(auto& reader : readers)
    reader.join();
  Time::deinitialize();
}
