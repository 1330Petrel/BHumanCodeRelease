/**
 * @file Threads/Perception.cpp
 *
 * This file implements the execution unit for threads that handle the perception.
 *
 * @author Jan Fiedler
 */

#include "Perception.h"
#include "Modules/Infrastructure/CameraProvider/RealSenseProvider.h"
#include "Modules/Infrastructure/CameraProvider/X5CameraProvider.h"
#include "Modules/Infrastructure/LogDataProvider/LogDataProvider.h"
#include "Representations/Infrastructure/CameraInfo.h"
#include "Representations/Infrastructure/JointAngles.h"
#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"
#include "Tools/Debugging/Mark2Capture.h"
#include "Tools/Debugging/Mark2CaptureGraph.h"
#include <locale>
#include <sstream>
#include "Representations/Infrastructure/CameraImage.h"
#include "Representations/Perception/FieldPercepts/LinesPercept.h"
#include <cstdint>
#include <cstdio>

REGISTER_EXECUTION_UNIT(Perception)

namespace
{
  template<typename Vector>
  void writeVector(std::ostream& out, const Vector& vector)
  {
    out << '[';
    for(Eigen::Index i = 0; i < vector.size(); ++i)
    {
      if(i)
        out << ',';
      out << Mark2Capture::number(static_cast<float>(vector[i]));
    }
    out << ']';
  }

  void writePose(std::ostream& out, const Pose3f& pose)
  {
    out << "{\"translation_mm\":";
    writeVector(out, pose.translation);
    out << ",\"rotation_row_major\":[";
    for(int row = 0; row < 3; ++row)
      for(int column = 0; column < 3; ++column)
      {
        if(row || column)
          out << ',';
        out << Mark2Capture::number(pose.rotation(row, column));
      }
    out << "]}";
  }
}

bool Perception::beforeFrame()
{
  return (LogDataProvider::isFrameDataComplete()
          && RealSenseProvider::isFrameDataComplete()
          && X5CameraProvider::isFrameDataComplete());
}

void Perception::beforeModules()
{
  BHExecutionUnit::beforeModules();
  if(Mark2Capture::enabled())
  {
    Mark2CaptureGraph::setCurrentFrame(0);
    Mark2CaptureGraph::detector = {};
  }
  // Reset coordinate system for debug field drawing
  DEBUG_DRAWING("perception:Reset", "drawingOnField") // Set the origin to the (0,0,0)
  {
    ORIGIN("perception:Reset", 0, 0, 0);
  }
}

std::uint64_t Perception::outgoingFrameTag() const
{
  return Mark2CaptureGraph::currentFrame;
}

void Perception::afterModules()
{
  DEBUG_RESPONSE("simulation:visionTrace")
  {
    const auto& board = Blackboard::getInstance();
    if(!board.exists("CameraImage") || !board.exists("CameraMatrix") ||
       !board.exists("BallPercept") || !board.exists("LinesPercept"))
      return;

    const auto& image = static_cast<const CameraImage&>(board["CameraImage"]);
    const auto& camera = static_cast<const CameraMatrix&>(board["CameraMatrix"]);
    const auto& ball = static_cast<const BallPercept&>(board["BallPercept"]);
    const auto& lines = static_cast<const LinesPercept&>(board["LinesPercept"]);
    // Sample luma to distinguish live camera frames from a blank or repeated feed.
    std::uint32_t checksum = 2166136261u;
    for(unsigned y = 0; y < image.height; y += 16)
      for(unsigned x = 0; x < image.width; x += 16)
        checksum = (checksum ^ image[y][x].y0) * 16777619u;
    std::printf("simulation-vision color t=%u size=%ux%u luma=%u camera_valid=%d ball=%d xy_mm=%.1f,%.1f lines=%zu\n",
                image.timestamp, image.width * 2, image.height, checksum, camera.isValid,
                int(ball.status), ball.positionOnField.x(), ball.positionOnField.y(), lines.lines.size());
  }

  const auto frame = Mark2CaptureGraph::currentFrame;
  if(!frame || frame == lastTraceFrame)
    return;
  lastTraceFrame = frame;
  const auto now = Mark2Capture::monotonicNs();
  const Blackboard& board = Blackboard::getInstance();
  const auto& image = static_cast<const CameraImage&>(board["CameraImage"]);
  const auto& detector = Mark2CaptureGraph::detector;
  const auto* matrix = board.exists("CameraMatrix") ? &static_cast<const CameraMatrix&>(board["CameraMatrix"]) : nullptr;
  const auto* ball = board.exists("BallPercept") ? &static_cast<const BallPercept&>(board["BallPercept"]) : nullptr;
  const bool seen = ball && ball->status != BallPercept::notSeen;
  std::ostringstream fields;
  fields.imbue(std::locale::classic());
  fields << std::boolalpha << "\"frame_time_ms\":" << image.timestamp
         << ",\"camera_matrix_valid\":" << (matrix && matrix->isValid)
         << ",\"detector_ran\":" << (detector.finishedNs != 0)
         << ",\"ball_status\":" << static_cast<unsigned>(ball ? ball->status : BallPercept::notSeen)
         << ",\"detector_start_ns\":" << (detector.startedNs ? std::to_string(detector.startedNs) : "null")
         << ",\"detector_end_ns\":" << (detector.finishedNs ? std::to_string(detector.finishedNs) : "null")
         << ",\"ball_candidates\":" << (detector.finishedNs ? std::to_string(detector.ballCandidates) : "null")
         << ",\"ball_position_image_px\":";
  if(seen)
    writeVector(fields, ball->positionInImage);
  else
    fields << "null";
  fields << ",\"ball_position_robot_mm\":";
  if(seen)
    writeVector(fields, ball->positionOnField);
  else
    fields << "null";
  fields << ",\"ball_radius_px\":" << (seen ? Mark2Capture::number(ball->radiusInImage) : "null")
         << ",\"camera_matrix\":";
  if(matrix)
    writePose(fields, *matrix);
  else
    fields << "null";
  if(board.exists("CameraInfo"))
  {
    const auto& info = static_cast<const CameraInfo&>(board["CameraInfo"]);
    fields << ",\"camera_info\":{\"width\":" << info.width << ",\"height\":" << info.height
           << ",\"fx\":" << Mark2Capture::number(info.focalLength)
           << ",\"fy\":" << Mark2Capture::number(info.focalLengthHeight)
           << ",\"cx\":" << Mark2Capture::number(info.opticalCenter.x())
           << ",\"cy\":" << Mark2Capture::number(info.opticalCenter.y()) << '}';
  }
  if(board.exists("RobotCameraMatrix"))
  {
    fields << ",\"robot_camera_matrix\":";
    writePose(fields, static_cast<const RobotCameraMatrix&>(board["RobotCameraMatrix"]));
  }
  if(board.exists("CameraCalibration"))
  {
    const auto& calibration = static_cast<const CameraCalibration&>(board["CameraCalibration"]);
    fields << ",\"camera_rotation_correction_rad\":";
    writeVector(fields, calibration.cameraRotationCorrection);
    fields << ",\"body_rotation_correction_rad\":";
    writeVector(fields, calibration.bodyRotationCorrection);
  }
  fields << ",\"joint_time_ms\":";
  if(board.exists("JointAngles"))
  {
    const auto& joints = static_cast<const JointAngles&>(board["JointAngles"]);
    fields << joints.timestamp << ",\"head_angles_rad\":["
           << Mark2Capture::number(static_cast<float>(joints.angles[Joints::headYaw])) << ','
           << Mark2Capture::number(static_cast<float>(joints.angles[Joints::headPitch])) << ']';
  }
  else
    fields << "null";
  Mark2Capture::event("color", frame, fields.str(), now);
}

bool Perception::afterFrame()
{
  if(Blackboard::getInstance().exists("CameraImage"))
  {
    if(SystemCall::getMode() == SystemCall::physicalRobot)
      Thread::getCurrentThread()->setPriority(10);
    Thread::yield();
    BH_TRACE_MSG("before waitForFrameData");
    RealSenseProvider::waitForFrameData();
    X5CameraProvider::waitForFrameData();
    if(SystemCall::getMode() == SystemCall::physicalRobot)
      Thread::getCurrentThread()->setPriority(0);
  }
  else
    Thread::yield();

  return BHExecutionUnit::afterFrame();
}
