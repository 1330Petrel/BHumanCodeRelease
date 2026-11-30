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
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"

#include "Representations/Configuration/BallSpecification.h"
#include "Representations/Configuration/RobotDimensions.h"
#include "Representations/Perception/ImagePreprocessing/BodyContour.h"
#include "Representations/Perception/ImagePreprocessing/FieldBoundary.h"
#include "Representations/Perception/MeasurementCovariance.h"
#include "Representations/Perception/ObstaclePercepts/JerseyClassifier.h"
#include <atomic>
#include <string>
#include <vector>

MODULE(MujocoReplayProvider,
{,
  PROVIDES_WITHOUT_MODIFY(CameraImage),
  PROVIDES(CameraInfo),
  PROVIDES(CameraMatrix),
  PROVIDES(FrameInfo),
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
  };

  // The provider lives in the module thread while the tool polls it from the main
  // thread, so the published state is atomic.
  static std::atomic<MujocoReplayProvider*> theInstance; /**< The instance in this thread or nullptr. */
  static std::string manifestPathOverride; /**< Manifest path set via setManifest() before the graph starts. */
  static std::atomic<bool> liveMode; /**< Keep polling the manifest for appended frames. */

  std::vector<Record> records; /**< All frames of the replay. */
  std::vector<unsigned char> buffer; /**< Backing storage the provided CameraImage references. */
  size_t index = 0; /**< Index of the frame currently provided. */
  size_t loadedIndex = static_cast<size_t>(-1); /**< Index whose pixels are in buffer. */
  bool provided = false; /**< Was the frame at index already handed to the graph? */
  std::streamoff readOffset = 0; /**< Byte offset up to which manifest.tsv was parsed. */
  std::atomic<unsigned> completedFrames{0};
  std::atomic<unsigned> providedFrames{0}; /**< How many frames have been provided so far. */
  std::atomic<bool> failed{false}; /**< Was loading the manifest impossible? */

  /** Load manifest.tsv. */
  bool loadManifest();

  /** Parse the manifest lines appended since readOffset (live mode). */
  bool appendNewRecords();

  /** Read the YUYV payload of a record into the buffer. */
  bool loadImage(const Record& record);

public:
  /** Identity of one replayed frame, used to match a percept to its input. */
  struct FrameKey
  {
    unsigned timestamp = 0; /**< Manifest timestamp in ms (CameraImage/FrameInfo time). */
    int widthPairs = 0;
    int height = 0;
  };

  MujocoReplayProvider();
  ~MujocoReplayProvider();

  /** The live instance in the module thread (nullptr before it is created). */
  static MujocoReplayProvider* instance();

  /**
   * Override the manifest path before the module graph is created.
   * Used by the MujocoReplay command line tool.
   */
  static void setManifest(const std::string& path) {manifestPathOverride = path;}

  /**
   * Stream appended manifest rows instead of stopping at the initial file.
   * Used by the live replay mode that keeps receiving RGB from robocup_mujoco.
   */
  static void setLive(bool value) {liveMode.store(value, std::memory_order_release);}
  static bool live() {return liveMode.load(std::memory_order_acquire);}

  /** Are there frames left to replay? */
  static bool hasMoreFrames();

  /** The index of the frame that is currently provided. */
  static size_t currentFrame();

  /** The manifest record of the given index (zeros when the index is out of range). */
  static FrameKey frameKeyAt(size_t frameIndex);

  /** Total number of frames in the manifest. */
  static size_t totalFrames();

  /** How many frames were handed to the module graph so far. */
  static unsigned framesProvided();

  /** Is the replay finished (all frames provided and no loop requested)? */
  static bool finished();
  static bool hasFailed();

  void update(CameraImage& theCameraImage) override;
  void update(CameraInfo& theCameraInfo) override;
  void update(CameraMatrix& theCameraMatrix) override;
  void update(FrameInfo& theFrameInfo) override;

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
