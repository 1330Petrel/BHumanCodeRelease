/** Supplies calibrated YUYV frames and capture-time state to a replay graph. */
#pragma once

#include "Framework/Module.h"
#include "Representations/Infrastructure/CameraImage.h"
#include "Representations/Infrastructure/CameraInfo.h"
#include "Representations/Infrastructure/FrameInfo.h"
#include "Representations/Infrastructure/GameState.h"
#include "Representations/MotionControl/MotionInfo.h"
#include "Representations/MotionControl/OdometryData.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"
#include "Representations/Sensing/FallDownState.h"
#include "Representations/Sensing/IMUValueState.h"

#include "Representations/Configuration/BallSpecification.h"
#include "Representations/Configuration/RobotDimensions.h"
#include "Representations/Perception/ImagePreprocessing/BodyContour.h"
#include "Representations/Perception/ImagePreprocessing/FieldBoundary.h"
#include "Representations/Perception/MeasurementCovariance.h"
#include "Representations/Perception/ObstaclePercepts/JerseyClassifier.h"
#include "ReplayManifest.h"
#include <chrono>

MODULE(MujocoReplayProvider,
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
  PROVIDES(RobotDimensions),
  PROVIDES(BodyContour),
  PROVIDES(FieldBoundary),
  PROVIDES(MeasurementCovariance),
  PROVIDES(JerseyClassifier),
  LOADS_PARAMETERS(
  {,
    (std::string) manifestPath, /**< The command-line manifest takes precedence. */
    (bool) loop, /**< Loops are invalid with a monotonic replay clock. */
    (int) frameDelay, /**< Milliseconds to pause in waitForFrameData() to emulate the camera rate. */
    (bool) provideCameraMatrix, /**< Replay supplies a calibrated camera matrix. */
  }),
});

class MujocoReplayProvider : public MujocoReplayProviderBase
{
private:
  static thread_local MujocoReplayProvider* theInstance;
  inline static ReplayManifest* input = nullptr; // Owned by the driver until all graph threads stop.
  inline static unsigned delayMs = 0;
  std::chrono::steady_clock::time_point nextFrame;
  bool provided = false;
  BallSpecification modelingBallSpecification;

public:
  MujocoReplayProvider();
  ~MujocoReplayProvider();

  static void bind(ReplayManifest& manifest, unsigned delay)
  {
    input = &manifest;
    delayMs = delay;
  }

  static bool live() { return input->live; }
  static bool modeling() { return input->modeling; }
  static bool frameProvided() { return theInstance && theInstance->provided; }
  static size_t currentFrame() { return input->completed.load(); }
  static size_t totalFrames() { return input->loaded.load(); }
  static size_t framesProvided() { return input->provided.load(); }
  static bool hasFailed() { return input->failed.load(); }

  void update(CameraImage& theCameraImage) override;
  void update(CameraInfo& theCameraInfo) override;
  void update(CameraMatrix& theCameraMatrix) override;
  void update(FrameInfo& theFrameInfo) override;
  void update(OdometryData& odometry) override;
  void update(MotionInfo& motion) override;
  void update(GameState& gameState) override;
  void update(FallDownState& fallDownState) override;
  void update(IMUValueState& imu) override;

  void update(BallSpecification&) override;
  void update(RobotDimensions&) override;
  void update(BodyContour&) override;
  void update(FieldBoundary&) override;
  void update(MeasurementCovariance&) override;
  void update(JerseyClassifier&) override;

  /** The method returns whether a new image is available. */
  static bool isFrameDataComplete();

  /** Commit a frame only after its feedback has been delivered. */
  static void waitForFrameData();
};
