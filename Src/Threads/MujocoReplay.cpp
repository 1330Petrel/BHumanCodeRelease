/**
 * @file Threads/MujocoReplay.cpp
 *
 * This file implements the execution unit for the MuJoCo replay thread.  It also
 * prints the per-frame smoke summary (image size, timestamp, camera parameters,
 * luma statistics) and writes one BallPercept JSON object per frame when the
 * scenario provides BallPercept.
 *
 * @author robocup_mujoco integration
 */

#include "MujocoReplay.h"

#include "Framework/Blackboard.h"
#include "Modules/Infrastructure/MujocoReplayProvider/MujocoReplayProvider.h"
#include "Modules/Infrastructure/InterThreadProviders/PerceptionProviders.h"
#include "Platform/Thread.h"
#include "Representations/BehaviorControl/FieldBall.h"
#include "Representations/Infrastructure/CameraImage.h"
#include "Representations/Infrastructure/CameraInfo.h"
#include "Representations/Infrastructure/FrameInfo.h"
#include "Representations/Modeling/BallModel.h"
#include "Representations/Modeling/FilteredBallPercepts.h"
#include "Representations/Modeling/PerceptRegistration.h"
#include "Representations/Modeling/RobotPose.h"
#include "Representations/MotionControl/OdometryData.h"
#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"

#include <fstream>
#include <iostream>

REGISTER_EXECUTION_UNIT(MujocoReplay)
REGISTER_EXECUTION_UNIT(MujocoReplayCognition)

std::string MujocoReplay::outputPath;
std::string MujocoReplay::summaryPath;
std::atomic<size_t> MujocoReplay::written{0};
std::atomic<bool> MujocoReplay::writeFailed{false};
std::string MujocoReplayCognition::outputPath;
std::atomic<unsigned> MujocoReplayCognition::completedTimestamp{0};

bool MujocoReplay::beforeFrame()
{
  // One-shot diagnosis of what the graph actually produced.  The thread-local
  // ModuleGraphRunner cannot be queried from here (its instance lives in the
  // thread that constructed the container), so the blackboard is used instead.
  static bool diagnosed = false;
  if(!diagnosed)
  {
    diagnosed = true;
    Blackboard& blackboard = Blackboard::getInstance();
    std::cout << "[MujocoReplay] blackboard: CameraImage=" << (blackboard.exists("CameraImage") ? 1 : 0)
              << " CameraInfo=" << (blackboard.exists("CameraInfo") ? 1 : 0)
              << " CameraMatrix=" << (blackboard.exists("CameraMatrix") ? 1 : 0)
              << " FrameInfo=" << (blackboard.exists("FrameInfo") ? 1 : 0)
              << " ECImage=" << (blackboard.exists("ECImage") ? 1 : 0)
              << " provider totalFrames=" << MujocoReplayProvider::totalFrames() << std::endl;
  }
  return MujocoReplayProvider::isFrameDataComplete();
}

void MujocoReplay::beforeModules()
{
  frameStarted = std::chrono::steady_clock::now();
  BHExecutionUnit::beforeModules();
}

bool MujocoReplay::afterFrame()
{
  if(MujocoReplayProvider::hasFailed() || !MujocoReplayProvider::frameProvided() || outputFailed())
  {
    Thread::sleep(2);
    return false;
  }
  if(pendingModelTimestamp)
  {
    if(MujocoReplayCognition::lastCompletedTimestamp() == pendingModelTimestamp)
    {
      pendingModelTimestamp = 0;
      MujocoReplayProvider::waitForFrameData();
    }
    else
      Thread::sleep(1);
    return false;
  }
  const double latencyMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frameStarted).count();
  Blackboard& blackboard = Blackboard::getInstance();
  const CameraImage& image = static_cast<const CameraImage&>(blackboard["CameraImage"]);
  const size_t frame = MujocoReplayProvider::currentFrame();

  if(blackboard.exists("CameraInfo") && (!MujocoReplayProvider::live() || MujocoReplayProvider::framesProvided() == 1))
  {
    const CameraInfo& info = static_cast<const CameraInfo&>(blackboard["CameraInfo"]);

    // Mean luma over a sparse grid proves the native accessors really read the
    // YUYV payload that robocup_mujoco wrote.
    unsigned long long sum = 0;
    unsigned samples = 0;
    for(unsigned y = 0; y < image.height; y += 16)
      for(unsigned x = 0; x < image.width * 2; x += 16)
      {
        sum += image.getY(x, y);
        ++samples;
      }

    std::cout << "[MujocoReplay] frame " << frame
              << " timestamp=" << (blackboard.exists("FrameInfo")
                                   ? static_cast<const FrameInfo&>(blackboard["FrameInfo"]).time
                                   : image.timestamp)
              << " pairs=" << image.width << "x" << image.height
              << " pixels=" << info.width << "x" << info.height
              << " fx=" << info.focalLength << " fy=" << info.focalLengthHeight
              << " cx=" << info.opticalCenter.x() << " cy=" << info.opticalCenter.y()
              << " openingAngle=" << info.openingAngleWidth << "/" << info.openingAngleHeight;
    if(blackboard.exists("CameraMatrix"))
    {
      const CameraMatrix& cameraMatrix = static_cast<const CameraMatrix&>(blackboard["CameraMatrix"]);
      std::cout << " camera_t=" << cameraMatrix.translation.x() << "," << cameraMatrix.translation.y()
                << "," << cameraMatrix.translation.z() << " valid=" << (cameraMatrix.isValid ? 1 : 0);
    }
    std::cout << " meanY=" << (samples ? static_cast<double>(sum) / samples : 0.0) << std::endl;

    // Race-free hand-off to the tool: it reads this file after the thread stopped.
    if(!summaryPath.empty())
    {
      std::ofstream summary(summaryPath);
      if(summary.is_open())
      {
        summary << "{\"framesProvided\":" << MujocoReplayProvider::framesProvided()
                << ",\"totalFrames\":" << MujocoReplayProvider::totalFrames()
                << ",\"lastFrame\":" << frame
                << ",\"timestamp\":" << image.timestamp
                << ",\"width_pairs\":" << image.width
                << ",\"height\":" << image.height
                << ",\"width\":" << info.width
                << ",\"height_px\":" << info.height
                << ",\"fx\":" << info.focalLength
                << ",\"fy\":" << info.focalLengthHeight
                << ",\"cx\":" << info.opticalCenter.x()
                << ",\"cy\":" << info.opticalCenter.y()
                << ",\"meanY\":" << (samples ? static_cast<double>(sum) / samples : 0.0);
        if(blackboard.exists("CameraMatrix"))
        {
          const CameraMatrix& cameraMatrix = static_cast<const CameraMatrix&>(blackboard["CameraMatrix"]);
          summary << ",\"cameraTranslation_mm\":[" << cameraMatrix.translation.x() << ","
                  << cameraMatrix.translation.y() << "," << cameraMatrix.translation.z() << "]"
                  << ",\"cameraMatrixValid\":" << (cameraMatrix.isValid ? "true" : "false");
        }
        summary << "}" << std::endl;
      }
    }
  }

  if(!outputPath.empty() && blackboard.exists("BallPercept"))
  {
    const BallPercept& percept = static_cast<const BallPercept&>(blackboard["BallPercept"]);
    std::ofstream out(outputPath, std::ios::app);
    out << "{\"frame\":" << frame
        << ",\"timestamp\":" << image.timestamp
        << ",\"width\":" << image.width * 2
        << ",\"height\":" << image.height
        << ",\"latency_ms\":" << latencyMs
        << ",\"status\":\"" << (percept.status == BallPercept::seen ? "seen"
                                : percept.status == BallPercept::guessed ? "guessed" : "notSeen") << "\""
        << ",\"positionInImage\":[" << percept.positionInImage.x() << "," << percept.positionInImage.y() << "]"
        << ",\"radiusInImage\":" << percept.radiusInImage
        << ",\"positionOnField\":[" << percept.positionOnField.x() << "," << percept.positionOnField.y() << "]"
        << ",\"radiusOnField\":" << percept.radiusOnField << "}\n";
    out.close();
    if(!out)
    {
      std::cerr << "[MujocoReplay] could not append to " << outputPath << std::endl;
      writeFailed = true;
      return false;
    }
    ++written;
  }

  if(MujocoReplayProvider::modeling())
    pendingModelTimestamp = image.timestamp;
  else
    MujocoReplayProvider::waitForFrameData();
  return false; // Self-clocked replay: do not wait for an external camera message.
}

bool MujocoReplayCognition::beforeFrame()
{
  const Blackboard& board = Blackboard::getInstance();
  return board.exists("ColorFrameInfo") &&
         static_cast<const ColorFrameInfo&>(board["ColorFrameInfo"]).time > lastTimestamp;
}

void MujocoReplayCognition::afterModules()
{
  const Blackboard& board = Blackboard::getInstance();
  const auto& time = static_cast<const FrameInfo&>(board["FrameInfo"]);
  if(time.time <= lastTimestamp)
    return;
  const auto& ball = static_cast<const BallModel&>(board["BallModel"]);
  const auto& filtered = static_cast<const FilteredBallPercepts&>(board["FilteredBallPercepts"]);
  const auto& pose = static_cast<const RobotPose&>(board["RobotPose"]);
  const auto& registration = static_cast<const PerceptRegistration&>(board["PerceptRegistration"]);
  const auto& fieldBall = static_cast<const FieldBall&>(board["FieldBall"]);
  const auto& odometry = static_cast<const OdometryData&>(board["OdometryData"]);
  std::ofstream out(outputPath, std::ios::app);
  out << "{\"timestamp\":" << time.time
      << ",\"measurement_count\":" << filtered.percepts.size()
      << ",\"last_seen_timestamp\":" << ball.timeWhenLastSeen
      << ",\"ball_xy_mm\":[" << ball.estimate.position.x() << ',' << ball.estimate.position.y() << ']'
      << ",\"ball_velocity_mm_s\":[" << ball.estimate.velocity.x() << ',' << ball.estimate.velocity.y() << ']'
      << ",\"ball_stop_xy_mm\":[" << fieldBall.endPositionRelative.x() << ',' << fieldBall.endPositionRelative.y() << ']'
      << ",\"field_feature_counts\":[" << registration.totalNumberOfAvailableAbsolutePoseMeasurements << ','
      << registration.totalNumberOfAvailableLandmarks << ',' << registration.totalNumberOfAvailableLines << ']'
      << ",\"pose_xy_mm_yaw_rad\":[" << pose.translation.x() << ',' << pose.translation.y() << ',' << float(pose.rotation) << ']'
      << ",\"pose_quality\":" << int(pose.quality)
      << ",\"odometry_xy_mm_yaw_rad\":[" << odometry.translation.x() << ',' << odometry.translation.y() << ',' << float(odometry.rotation) << "]}\n";
  out.close();
  if(!out)
  {
    std::cerr << "[MujocoReplayCognition] could not append to " << outputPath << std::endl;
    MujocoReplay::markOutputFailed();
    return;
  }
  lastTimestamp = pendingTimestamp = time.time;
}

bool MujocoReplayCognition::afterFrame()
{
  if(pendingTimestamp)
  {
    // ModuleContainer has sent this frame's feedback to Color by this point.
    completedTimestamp = pendingTimestamp;
    pendingTimestamp = 0;
  }
  return true;
}
