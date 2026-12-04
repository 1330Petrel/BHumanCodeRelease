/**
 * @file MujocoReplayProvider.h
 *
 * This file declares a module that provides CameraImage, CameraInfo,
 * CameraMatrix and FrameInfo from a MuJoCo replay bundle written by
 * robocup_mujoco (see scripts/bhuman_frame_provider.py).
 *
 * The module is the simulated counterpart of X5CameraProvider/RealSenseProvider:
 * instead of grabbing from a camera service it replays YUYV frames listed in
 * manifest.tsv, together with the calibrated camera pose of the simulator, so
 * that RobotBallPerceptor and the rest of the vision pipeline can run offline.
 *
 * @author robocup_mujoco integration
 */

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
#include <atomic>
#include <fstream>
#include <string>
#include <vector>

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
    (std::string) manifestPath, /**< Path to manifest.tsv; empty means "set via setManifest()". */
    (bool) loop, /**< Restart from the first frame after the last one. */
    (int) frameDelay, /**< Milliseconds to pause in waitForFrameData() to emulate the camera rate. */
    (bool) provideCameraMatrix, /**< Provide CameraMatrix directly instead of CameraMatrixProvider. */
  }),
});

class MujocoReplayProvider : public MujocoReplayProviderBase
{
private:
  /** One row of manifest.tsv. */
  struct Record
  {
    unsigned timestamp = 0;
    int widthPairs = 0;
    int height = 0;
    float fx = 0.f;
    float fy = 0.f;
    float cx = 0.f;
    float cy = 0.f;
    float rotation[3][3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
    float translation[3] = {0.f, 0.f, 0.f}; /**< camera centre in mm, robot frame */
    float ballRadius = 95.f;
    std::string imageFile;
    Pose2f odometry;
    float bodyYawRate = 0.f;
  };

  static thread_local MujocoReplayProvider* theInstance; /**< The provider in the module thread. */
  static std::string manifestPathOverride; /**< Manifest path set via setManifest() before the graph starts. */
  static bool liveMode; /**< Set before the graph starts. */
  static bool modelingMode; /**< The modeling profile requires capture-time odometry. */
  static std::atomic<bool> replayLoops;
  static std::atomic<bool> failed;
  static std::atomic<size_t> loadedFrames;
  static std::atomic<size_t> completedFrames;
  static std::atomic<size_t> providedFrames;

  std::ifstream manifest;
  std::string manifestDirectory;
  std::streamoff readOffset = 0; /**< First byte of the next complete row. */
  unsigned lastTimestamp = 0;
  std::vector<Record> records; /**< Offline bundle or current batch of live frames. */
  size_t firstRecordIndex = 0; /**< Manifest index of records.front(). */
  std::vector<unsigned char> buffer; /**< Backing storage the provided CameraImage references. */
  BallSpecification modelingBallSpecification;
  size_t index = 0; /**< Index of the frame currently provided. */
  bool provided = false; /**< Was the frame at index already handed to the graph? */

  /** Parse new complete rows, including an unterminated final row in offline mode. */
  bool readManifest();
  static bool decodeRecord(const std::string& line, Record& record, unsigned precedingTimestamp);

  /** Read the YUYV payload of a record into the buffer. */
  bool loadImage(const Record& record);

public:
  MujocoReplayProvider();
  ~MujocoReplayProvider();

  /**
   * Override the manifest path before the module graph is created.
   * Used by the MujocoReplay command line tool.
   */
  static void setManifest(const std::string& path) {manifestPathOverride = path;}
  static void setLive(bool value) {liveMode = value;}
  static bool live() {return liveMode;}
  static void setModeling(bool value) {modelingMode = value;}
  static bool modeling() {return modelingMode;}
  static bool checkFirstModelingFrame(const std::string& path);

  /** Was the current frame consumed by the module graph? */
  static bool frameProvided();

  /** The index of the frame that is currently provided. */
  static size_t currentFrame();

  /** Total number of frames in the manifest. */
  static size_t totalFrames() {return loadedFrames.load();}

  /** How many frames were handed to the module graph so far. */
  static size_t framesProvided() {return providedFrames.load();}

  /** Is the replay finished (all frames provided and no loop requested)? */
  static bool finished();
  static bool hasFailed() {return failed.load();}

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

  /** The method waits for a new image (emulates the camera frame rate). */
  static void waitForFrameData();
};
