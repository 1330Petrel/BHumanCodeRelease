#include "Apps/MujocoK1/Protocol.h"
#include "Apps/MujocoK1/RgbToYuyv.h"
#if defined(MACOS) || defined(LINUX)
#include "Apps/MujocoK1/Transport.h"
#endif
#include <gtest/gtest.h>

using namespace MujocoK1;

namespace
{
  std::string packet(const std::string& command, const std::string& size = "0 0", int status = -1)
  {
    std::ostringstream header;
    header << command << " 3 117 590 0 " << size
           << " 202 202 251 223 70 28 875 1 0 0 0 1 0 0 0 1 0 0 " << status;
    for(size_t i = 0; i < 11 + 3 * jointCount; ++i)
      header << " 0";
    return header.str();
  }
}

GTEST_TEST(K1Protocol, RejectsMalformedHeadersBeforeReadingPixels)
{
  const auto parse = [](const std::string& text) { return parseHeader(text, Vision::rgb, Events::rgb); };
  for(const char* field : {"-1", "-0", "1x", "4294967296", "1.0", "0+0"})
    EXPECT_THROW(parse(packet(std::string("STEP ") + field + " 0")), std::runtime_error);
  for(const char* size : {"0 448", "544 0", "543 448", "544 449"})
    EXPECT_THROW(parse(packet("OBS_RGB 1 10 5 1", size)), std::runtime_error);
  EXPECT_THROW(parse(packet("STEP 0 0") + " 0"), std::runtime_error);
  EXPECT_THROW(parse(packet("STEP 0 0") + "nan"), std::runtime_error);
  EXPECT_THROW(parse(packet("OBS_RGB 1 10 11 0", "544 448")), std::runtime_error);
  EXPECT_THROW(parse(packet("OBS_RGB 1 10 5 2", "544 448")), std::runtime_error);
  EXPECT_THROW(parse(packet("OBS 1 10 5", "544 448")), std::runtime_error);
  std::string reflected = packet("STEP 0 0", "544 448");
  reflected.replace(reflected.find("1 0 0 0 1"), 1, "-1");
  EXPECT_THROW(parse(reflected), std::runtime_error);
  std::string penalty = packet("STEP 0 0");
  penalty.replace(penalty.find("590 0"), 5, "590 14");
  EXPECT_THROW(parse(penalty), std::runtime_error);
  EXPECT_THROW(parse(packet("OBS_RGB 1 10 5 1")), std::runtime_error);
  EXPECT_THROW(parse(packet("STEP 0 0", "0 0", 1)), std::runtime_error);
}

GTEST_TEST(K1Protocol, KeepsMotionOnlyMarkerAndCalibratedImageDistinct)
{
  const auto step = parseHeader(packet("STEP 0 0"), Vision::rgb, Events::none);
  EXPECT_FALSE(step.cameraDue());
  const auto miss = parseHeader(packet("STEP 0 0", "0 0", 0), Vision::geometry, Events::none);
  EXPECT_TRUE(miss.cameraDue());
  EXPECT_FALSE(miss.hasImage);
  const auto external = parseHeader(packet("STEP_ASYNC 1 10 5", "544 448", 0), Vision::external, Events::none);
  EXPECT_TRUE(external.hasImage);
  EXPECT_EQ(external.cameraTimestamp(), clockOrigin + 5);
  EXPECT_EQ(external.timestamp(), clockOrigin + 10);
  const auto yuyv = parseHeader(packet("OBS 1 10 5", "544 448"), Vision::rgb, Events::yuyv);
  EXPECT_TRUE(yuyv.observationOnly());
  EXPECT_EQ(joint(10), Joints::lHipPitch);
  EXPECT_EQ(jointCount, 22u);
}

GTEST_TEST(K1Protocol, BusyAndStaleRequestsNeverConsumeMotionTicks)
{
  Admission admission;
  const auto rgb = [](const std::string& command)
  {
    return parseHeader(packet(command, "544 448"), Vision::rgb, Events::sharedRgb);
  };
  EXPECT_THROW(admission.admit(rgb("OBS_RGB 0 0 0 1")), std::runtime_error);
  EXPECT_THROW(admission.admit(rgb("STEP_PIPE 1 10 0")), std::runtime_error);
  admission.admit(rgb("STEP_PIPE 0 0 0"));
  const auto next = rgb("STEP_PIPE 1 10 5");
  EXPECT_THROW(admission.admit(next), std::runtime_error);
  admission.acknowledge(-1);
  EXPECT_THROW(admission.admit(next), std::runtime_error);
  admission.acknowledge(0);
  EXPECT_THROW(admission.admit(rgb("STEP_PIPE 1 10 0")), std::runtime_error);
  admission.admit(next);
  admission.acknowledge(5);
  EXPECT_THROW(admission.admit(rgb("OBS_RGB 0 0 0 1")), std::runtime_error);
  admission.admit(rgb("OBS_RGB 1 10 6 1"));
  EXPECT_THROW(admission.admit(rgb("OBS_RGB 1 10 7 1")), std::runtime_error);
  admission.admit(parseHeader(packet("STEP 2 20"), Vision::rgb, Events::sharedRgb));
  admission.acknowledge(6);
  admission.admit(rgb("OBS_RGB 2 20 7 0"));
}

GTEST_TEST(K1Protocol, PacksClippedChromaAndBoundsEveryBlock)
{
  const std::array<unsigned char, 12> rgb{255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255};
  std::array<unsigned char, 8> bytes{};
  packRgbYuyv<false>(rgb, bytes, 2, 2);
  EXPECT_EQ(bytes, (decltype(bytes){76, 64, 149, 138, 29, 191, 254, 117}));
  packRgbYuyv<true>(rgb, bytes, 2, 2);
  EXPECT_EQ(bytes, (decltype(bytes){76, 127, 149, 127, 29, 127, 254, 127}));
  EXPECT_THROW(packRgbYuyv<false>(rgb, bytes, 1, 2), std::invalid_argument);
  EXPECT_THROW(packRgbYuyv<true>(rgb, bytes, 2, 1), std::invalid_argument);
  EXPECT_THROW(packRgbYuyv<true>(std::span(rgb).first(11), bytes, 2, 2), std::invalid_argument);
  EXPECT_THROW(packRgbYuyv<false>(rgb, std::span(bytes).first(7), 2, 2), std::invalid_argument);
}

#if defined(MACOS) || defined(LINUX)
GTEST_TEST(K1Protocol, RequiresAnExplicitSharedRgbHandshake)
{
  EXPECT_EQ(negotiate(Vision::rgb, "", false), Events::none);
  EXPECT_EQ(negotiate(Vision::rgb, "1", false), Events::yuyv);
  EXPECT_EQ(negotiate(Vision::rgb, "rgb", false), Events::rgb);
  EXPECT_EQ(negotiate(Vision::rgb, "rgb", true), Events::sharedRgb);
  EXPECT_THROW(negotiate(Vision::geometry, "rgb", true), std::runtime_error);
  EXPECT_THROW(negotiate(Vision::rgb, "1", true), std::runtime_error);
}
#endif
