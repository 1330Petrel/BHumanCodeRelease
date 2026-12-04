#pragma once

#include "Framework/Module.h"
#include "Representations/Configuration/BallSpecification.h"
#include "Representations/Infrastructure/CameraImage.h"
#include "Representations/Infrastructure/CameraInfo.h"
#include "Representations/Infrastructure/FrameInfo.h"
#include "Representations/Infrastructure/GameState.h"
#include "Representations/MotionControl/MotionInfo.h"
#include "Representations/MotionControl/OdometryData.h"
#include "Representations/Perception/ImagePreprocessing/BodyContour.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"
#include "Representations/Perception/MeasurementCovariance.h"
#include "Representations/Sensing/FallDownState.h"
#include "Representations/Sensing/IMUValueState.h"
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <vector>

MODULE(K1VisionInputProvider,
{,
  PROVIDES_WITHOUT_MODIFY(CameraImage),
  PROVIDES(CameraInfo),
  PROVIDES(CameraMatrix),
  PROVIDES(FrameInfo),
  PROVIDES(OdometryData),
  PROVIDES(MotionInfo),
  PROVIDES(GameState),
  PROVIDES(FallDownState),
  PROVIDES(IMUValueState),
  PROVIDES(BallSpecification),
  PROVIDES(BodyContour),
  PROVIDES(MeasurementCovariance),
});

class K1VisionInputProvider : public K1VisionInputProviderBase
{
public:
  struct FrameTiming
  {
    std::size_t index = 0;
    std::uint64_t receiveNs = 0;
    std::uint64_t readStartNs = 0;
    std::uint64_t readEndNs = 0;
  };

  K1VisionInputProvider();
  ~K1VisionInputProvider();

  static void setSession(const std::filesystem::path& path) {session = path;}
  // 0: wait for a complete record, 1: ready, -1: malformed or empty finished input.
  static int firstFrameStatus();
  static bool frameIsReady();
  static bool frameWasProvided();
  static FrameTiming frameTiming();
  static void acknowledgeFrame();
  static std::size_t framesRead() {return readCount.load();}
  static std::size_t framesCompleted() {return completedCount.load();}
  static bool finished() {return reachedEnd.load();}
  static bool failed() {return inputFailed.load();}

private:
  struct Record
  {
    unsigned timestamp = 0;
    int widthPairs = 0;
    int height = 0;
    float fx = 0.f, fy = 0.f, cx = 0.f, cy = 0.f;
    Matrix3f rotation;
    Vector3f translation;
    float radius = 0.f;
    Pose2f odometry;
    float bodyYawRate = 0.f;
    FrameTiming timing;
  };

  static thread_local K1VisionInputProvider* instance;
  static std::filesystem::path session;
  static std::atomic<bool> inputFailed;
  static std::atomic<bool> reachedEnd;
  static std::atomic<std::size_t> readCount;
  static std::atomic<std::size_t> completedCount;

  std::ifstream manifest;
  std::streamoff readOffset = 0;
  unsigned lastTimestamp = 0;
  std::optional<Record> record;
  std::vector<unsigned char> pixels;
  BallSpecification ballSpecification;
  bool provided = false;

  static std::string imageName(std::size_t index);
  static bool decode(const std::string& line, Record& record, unsigned precedingTimestamp, std::size_t index);
  static void fail(const char* message);
  bool loadNext();

  void update(CameraImage& image) override;
  void update(CameraInfo& info) override;
  void update(CameraMatrix& camera) override;
  void update(FrameInfo& frame) override;
  void update(OdometryData& odometry) override;
  void update(MotionInfo& motion) override;
  void update(GameState& game) override;
  void update(FallDownState& fall) override;
  void update(IMUValueState& imu) override;
  void update(BallSpecification& ball) override;
  void update(BodyContour& contour) override;
  void update(MeasurementCovariance& measurement) override;
};
