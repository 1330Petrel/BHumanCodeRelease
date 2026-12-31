/**
 * @file Threads/MujocoReplay.cpp
 * Drive replay from the supplied camera timestamps and record the native outputs.
 *
 * @author robocup_mujoco integration
 */

#include "MujocoReplay.h"

#include "Framework/Blackboard.h"
#include "MathBase/Random.h"
#include "Modules/Infrastructure/InterThreadProviders/PerceptionProviders.h"
#include "Modules/Infrastructure/MujocoReplayProvider/MujocoReplayProvider.h"
#include "Modules/Perception/MultiPerceptors/PerceptorDiagnostics.h"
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

namespace
{
  MujocoReplay::Record recordFrame = nullptr;
  MujocoReplay::Report reportEstimate = nullptr;

  template<typename Emit>
  bool writeRecord(const std::string& path, std::ios::openmode mode, Emit emit)
  {
    std::ofstream out(path, mode);
    if(out)
    {
      emit(out);
      out << '\n';
      out.close(); // Buffered write errors can surface only on close.
      if(out)
        return true;
    }
    std::cerr << "[MujocoReplay] could not write " << path << std::endl;
    MujocoReplay::markOutputFailed();
    return false;
  }

  void writeSummary(std::ostream& out, const Blackboard& board, const CameraImage& image)
  {
    const auto& info = static_cast<const CameraInfo&>(board["CameraInfo"]);
    unsigned long long sum = 0;
    unsigned samples = 0;
    for(unsigned y = 0; y < image.height; y += 16)
      for(unsigned x = 0; x < image.width * 2; x += 16)
      {
        sum += image.getY(x, y);
        ++samples;
      }
    out << "{\"framesProvided\":" << MujocoReplayProvider::framesProvided()
        << ",\"totalFrames\":" << MujocoReplayProvider::totalFrames()
        << ",\"lastFrame\":" << MujocoReplayProvider::currentFrame()
        << ",\"timestamp\":" << image.timestamp
        << ",\"width_pairs\":" << image.width
        << ",\"height\":" << image.height
        << ",\"width\":" << info.width
        << ",\"height_px\":" << info.height
        << ",\"fx\":" << info.focalLength
        << ",\"fy\":" << info.focalLengthHeight
        << ",\"cx\":" << info.opticalCenter.x()
        << ",\"cy\":" << info.opticalCenter.y()
        << ",\"meanY\":" << (samples ? static_cast<double>(sum) / samples : 0.);
    if(board.exists("CameraMatrix"))
    {
      const auto& camera = static_cast<const CameraMatrix&>(board["CameraMatrix"]);
      out << ",\"cameraTranslation_mm\":[" << camera.translation.x() << ',' << camera.translation.y()
          << ',' << camera.translation.z() << ']'
          << ",\"cameraMatrixValid\":" << (camera.isValid ? "true" : "false");
    }
    out << '}';
  }

  void writePercept(std::ostream& out, const BallPercept& percept, const CameraImage& image, double latencyMs)
  {
    out << "{\"frame\":" << MujocoReplayProvider::currentFrame()
        << ",\"timestamp\":" << image.timestamp
        << ",\"width\":" << image.width * 2
        << ",\"height\":" << image.height
        << ",\"latency_ms\":" << latencyMs
        << ",\"status\":\"" << (percept.status == BallPercept::seen ? "seen"
                                : percept.status == BallPercept::guessed ? "guessed" : "notSeen") << "\""
        << ",\"positionInImage\":[" << percept.positionInImage.x() << ',' << percept.positionInImage.y() << ']'
        << ",\"radiusInImage\":" << percept.radiusInImage
        << ",\"positionOnField\":[" << percept.positionOnField.x() << ',' << percept.positionOnField.y() << ']'
        << ",\"radiusOnField\":" << percept.radiusOnField << '}';
  }

  void writeEstimate(std::ostream& out, const Blackboard& board, unsigned timestamp)
  {
    const auto& ball = static_cast<const BallModel&>(board["BallModel"]);
    const auto& filtered = static_cast<const FilteredBallPercepts&>(board["FilteredBallPercepts"]);
    const auto& pose = static_cast<const RobotPose&>(board["RobotPose"]);
    const auto& registration = static_cast<const PerceptRegistration&>(board["PerceptRegistration"]);
    const auto& fieldBall = static_cast<const FieldBall&>(board["FieldBall"]);
    const auto& odometry = static_cast<const OdometryData&>(board["OdometryData"]);
    if(reportEstimate)
      reportEstimate(out, board);
    else
      out << '{';
    out << "\"timestamp\":" << timestamp
        << ",\"measurement_count\":" << filtered.percepts.size()
        << ",\"last_seen_timestamp\":" << ball.timeWhenLastSeen
        << ",\"ball_xy_mm\":[" << ball.estimate.position.x() << ',' << ball.estimate.position.y() << ']'
        << ",\"ball_velocity_mm_s\":[" << ball.estimate.velocity.x() << ',' << ball.estimate.velocity.y() << ']'
        << ",\"ball_stop_xy_mm\":[" << fieldBall.endPositionRelative.x() << ',' << fieldBall.endPositionRelative.y() << ']'
        << ",\"field_feature_counts\":[" << registration.totalNumberOfAvailableAbsolutePoseMeasurements << ','
        << registration.totalNumberOfAvailableLandmarks << ',' << registration.totalNumberOfAvailableLines << ']'
        << ",\"pose_xy_mm_yaw_rad\":[" << pose.translation.x() << ',' << pose.translation.y() << ',' << float(pose.rotation) << ']'
        << ",\"pose_quality\":" << int(pose.quality)
        << ",\"odometry_xy_mm_yaw_rad\":[" << odometry.translation.x() << ',' << odometry.translation.y() << ',' << float(odometry.rotation) << "]}";
  }
}

void MujocoReplay::setObserver(Record record, Report report)
{
  recordFrame = record;
  reportEstimate = report;
}

bool MujocoReplay::beforeFrame()
{
  return !outputFailed() && MujocoReplayProvider::isFrameDataComplete();
}

void MujocoReplay::beforeModules()
{
  frameStarted = std::chrono::steady_clock::now();
  BHExecutionUnit::beforeModules();
}

void MujocoReplay::afterModules()
{
  if(PerceptorDiagnostics::failed())
    markOutputFailed();
  // Graph changes and debug requests may run modules without a new exposure.
  if(outputFailed() || pendingModelTimestamp || MujocoReplayProvider::hasFailed() || !MujocoReplayProvider::frameProvided())
    return;

  const double latencyMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frameStarted).count();
  const auto& board = Blackboard::getInstance();
  const auto& image = static_cast<const CameraImage&>(board["CameraImage"]);
  const auto summaryFrame = MujocoReplayProvider::live() ? 1 : MujocoReplayProvider::totalFrames();
  if(MujocoReplayProvider::framesProvided() == summaryFrame &&
     !writeRecord(summaryPath, std::ios::trunc, [&](std::ostream& out) {writeSummary(out, board, image);}))
    return;
  if(recordFrame)
    recordFrame(board, image.timestamp);
  if(!writeRecord(outputPath, std::ios::app, [&](std::ostream& out)
  {
    writePercept(out, static_cast<const BallPercept&>(board["BallPercept"]), image, latencyMs);
  }))
    return;
  ++written;
  if(MujocoReplayProvider::modeling())
    pendingModelTimestamp = image.timestamp;
}

bool MujocoReplay::afterFrame()
{
  // This runs even when no modules executed. Keep receiving feedback on the final frame too.
  if(outputFailed() || MujocoReplayProvider::hasFailed() || !MujocoReplayProvider::frameProvided())
    Thread::sleep(2);
  else if(pendingModelTimestamp && MujocoReplayCognition::lastCompletedTimestamp() != pendingModelTimestamp)
    Thread::sleep(1);
  else
  {
    pendingModelTimestamp = 0;
    MujocoReplayProvider::waitForFrameData();
  }
  return false;
}

bool MujocoReplayCognition::beforeFrame()
{
  // Random's generator is thread-local. Seed before any module constructor can use it.
  if(initialSeed)
  {
    Random::getGenerator().seed(*initialSeed);
    std::cerr << "[MujocoReplayCognition] RNG seed " << *initialSeed << std::endl;
    initialSeed.reset();
  }
  const auto& board = Blackboard::getInstance();
  return !MujocoReplay::outputFailed() && board.exists("ColorFrameInfo") &&
         static_cast<const ColorFrameInfo&>(board["ColorFrameInfo"]).time > lastTimestamp;
}

void MujocoReplayCognition::afterModules()
{
  const auto& board = Blackboard::getInstance();
  const unsigned timestamp = static_cast<const FrameInfo&>(board["FrameInfo"]).time;
  if(MujocoReplay::outputFailed() || timestamp <= lastTimestamp)
    return;
  // Color providing odometry does not guarantee a custom Cognition graph imports it.
  if(!board.exists("OdometryData"))
  {
    std::cerr << "[MujocoReplayCognition] missing OdometryData from Color" << std::endl;
    MujocoReplay::markOutputFailed();
    return;
  }
  if(writeRecord(outputPath, std::ios::app, [&](std::ostream& out) {writeEstimate(out, board, timestamp);}))
  {
    ++written;
    lastTimestamp = pendingTimestamp = timestamp;
  }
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
