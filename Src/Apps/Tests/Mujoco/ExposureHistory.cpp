#include "Tools/Motion/ExposureHistory.h"
#include <gtest/gtest.h>

GTEST_TEST(ExposureHistory, SelectOneTickForAllRepresentations)
{
  SensorDataHistory history;
  EXPECT_EQ(nullptr, ExposureHistory::select(history, 75).data);
  for(unsigned stamp : {70u, 80u, 90u, 100u})
  {
    history.sensorData.emplace_back();
    history.sensorData.back().timestamp = stamp;
  }
  const auto sample = ExposureHistory::select(history, 75);
  EXPECT_TRUE(sample.inWindow);
  EXPECT_EQ(&history.sensorData.front(), sample.data);
  EXPECT_EQ(80u, ExposureHistory::select(history, 80).data->timestamp);
  EXPECT_FALSE(ExposureHistory::select(history, 69).inWindow);
  EXPECT_FALSE(ExposureHistory::select(history, 101).inWindow);
  EXPECT_TRUE(ExposureHistory::select(history, 100).inWindow);
}

GTEST_TEST(ExposureHistory, TimestampWrap)
{
  SensorDataHistory history;
  history.sensorData.resize(2);
  history.sensorData.front().timestamp = 0u - 5u;
  history.sensorData.back().timestamp = 5;
  const auto sample = ExposureHistory::select(history, 0);
  EXPECT_TRUE(sample.inWindow);
  EXPECT_EQ(&history.sensorData.front(), sample.data);
}
