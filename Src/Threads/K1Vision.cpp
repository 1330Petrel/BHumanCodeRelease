#include "K1Vision.h"
#include "Framework/Blackboard.h"
#include "Modules/Infrastructure/InterThreadProviders/PerceptionProviders.h"
#include "Modules/Infrastructure/K1VisionInputProvider/K1VisionInputProvider.h"
#include "Platform/Thread.h"
#include "Representations/BehaviorControl/FieldBall.h"
#include "Representations/Configuration/BallSpecification.h"
#include "Representations/Modeling/BallModel.h"
#include "Representations/Modeling/FilteredBallPercepts.h"
#include "Representations/Modeling/PerceptRegistration.h"
#include "Representations/Modeling/RobotPose.h"
#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Tools/Debugging/K1VisionDetectionTrace.h"
#include "Tools/Debugging/Mark2Capture.h"
#include "Tools/Modeling/BallPhysics.h"

REGISTER_EXECUTION_UNIT(K1VisionColor)
REGISTER_EXECUTION_UNIT(K1VisionCognition)

std::ofstream K1VisionColor::percepts;
std::ofstream K1VisionColor::detections;
std::atomic<std::size_t> K1VisionColor::written{0};
std::atomic<bool> K1VisionColor::writeFailed{false};
std::ofstream K1VisionCognition::estimates;
std::atomic<unsigned> K1VisionCognition::completedTimestamp{0};
std::atomic<std::size_t> K1VisionCognition::written{0};

namespace
{
  template<typename T> const T& read(const char* representation)
  {
    return static_cast<const T&>(Blackboard::getInstance()[representation]);
  }

  void vector(std::ostream& out, const Vector2f& value)
  {
    out << '[' << Mark2Capture::number(value.x()) << ',' << Mark2Capture::number(value.y()) << ']';
  }

  void timeOrNull(std::ostream& out, std::uint64_t time)
  {
    if(time)
      out << time;
    else
      out << "null";
  }
}

bool K1VisionColor::openOutputs(const std::filesystem::path& session)
{
  percepts.open(session / "percepts.jsonl");
  detections.open(session / "detections.jsonl");
  return percepts && detections;
}

bool K1VisionColor::closeOutputs()
{
  percepts.close();
  detections.close();
  return percepts && detections;
}

bool K1VisionColor::beforeFrame()
{
  return !failed() && K1VisionInputProvider::frameIsReady();
}

void K1VisionColor::beforeModules()
{
  startNs = Mark2Capture::monotonicNs();
  BHExecutionUnit::beforeModules();
}

void K1VisionColor::afterModules()
{
  const std::uint64_t endNs = Mark2Capture::monotonicNs();
  if(failed() || !K1VisionInputProvider::frameWasProvided() || pendingTimestamp)
    return;

  const auto& image = read<CameraImage>("CameraImage");
  const auto& camera = read<CameraMatrix>("CameraMatrix");
  const auto& ball = read<BallPercept>("BallPercept");
  const auto timing = K1VisionInputProvider::frameTiming();
  percepts << "{\"frame\":" << timing.index << ",\"timestamp_ms\":" << image.timestamp
           << ",\"receive_monotonic_ns\":";
  timeOrNull(percepts, timing.receiveNs);
  percepts << ",\"image_read_start_ns\":" << timing.readStartNs
           << ",\"image_read_end_ns\":" << timing.readEndNs
           << ",\"color_start_ns\":" << startNs
           << ",\"color_end_ns\":" << endNs
           << ",\"camera_matrix_valid\":" << (camera.isValid ? "true" : "false")
           << ",\"status\":\"" << (ball.status == BallPercept::seen ? "seen" :
                                    ball.status == BallPercept::guessed ? "guessed" : "notSeen")
           << "\",\"ball_center_px\":";
  if(ball.status != BallPercept::notSeen)
  {
    vector(percepts, ball.positionInImage);
    percepts << ",\"ball_radius_px\":" << Mark2Capture::number(ball.radiusInImage)
             << ",\"ball_xy_robot_mm\":";
    vector(percepts, ball.positionOnField);
    percepts << ",\"ball_range_robot_mm\":" << Mark2Capture::number(ball.positionOnField.norm());
  }
  else
    percepts << "null,\"ball_radius_px\":null,\"ball_xy_robot_mm\":null,\"ball_range_robot_mm\":null";
  percepts << '}' << std::endl;
  K1VisionDetectionTrace::writeJson(detections, image.timestamp);
  detections << std::endl;
  if(!percepts || !detections)
  {
    fail();
    return;
  }
  pendingTimestamp = image.timestamp;
  ++written;
}

bool K1VisionColor::afterFrame()
{
  if(pendingTimestamp && K1VisionCognition::lastCompletedTimestamp() == pendingTimestamp)
  {
    pendingTimestamp = 0;
    K1VisionInputProvider::acknowledgeFrame();
  }
  else
    Thread::sleep(2);
  return false;
}

bool K1VisionCognition::openOutput(const std::filesystem::path& session)
{
  estimates.open(session / "estimates.jsonl");
  return static_cast<bool>(estimates);
}

bool K1VisionCognition::closeOutput()
{
  estimates.close();
  return static_cast<bool>(estimates);
}

bool K1VisionCognition::beforeFrame()
{
  return Blackboard::getInstance().exists("ColorFrameInfo") &&
         read<ColorFrameInfo>("ColorFrameInfo").time > lastTimestamp;
}

void K1VisionCognition::beforeModules()
{
  startNs = Mark2Capture::monotonicNs();
  BHExecutionUnit::beforeModules();
}

void K1VisionCognition::afterModules()
{
  const std::uint64_t endNs = Mark2Capture::monotonicNs();
  const unsigned timestamp = read<FrameInfo>("FrameInfo").time;
  if(timestamp <= lastTimestamp || K1VisionColor::failed())
    return;

  const auto& ball = read<BallModel>("BallModel");
  const auto& filtered = read<FilteredBallPercepts>("FilteredBallPercepts");
  const auto& pose = read<RobotPose>("RobotPose");
  const auto& fieldBall = read<FieldBall>("FieldBall");
  const auto& registrations = read<PerceptRegistration>("PerceptRegistration");
  const auto& odometry = read<OdometryData>("OdometryData");

  estimates << "{\"timestamp_ms\":" << timestamp
            << ",\"cognition_start_ns\":" << startNs
            << ",\"cognition_end_ns\":" << endNs
            << ",\"robot_pose_field_xy_mm_yaw_rad\":[" << Mark2Capture::number(pose.translation.x()) << ','
            << Mark2Capture::number(pose.translation.y()) << ',' << Mark2Capture::number(float(pose.rotation)) << ']'
            << ",\"pose_quality\":" << int(pose.quality)
            << ",\"odometry_xy_mm_yaw_rad\":[" << Mark2Capture::number(odometry.translation.x()) << ','
            << Mark2Capture::number(odometry.translation.y()) << ',' << Mark2Capture::number(float(odometry.rotation)) << ']'
            << ",\"field_feature_counts\":[" << registrations.totalNumberOfAvailableAbsolutePoseMeasurements << ','
            << registrations.totalNumberOfAvailableLandmarks << ',' << registrations.totalNumberOfAvailableLines << ']'
            << ",\"measurement_count\":" << filtered.percepts.size()
            << ",\"ball_last_seen_timestamp_ms\":";
  timeOrNull(estimates, ball.timeWhenLastSeen);
  estimates << ",\"ball_track\":";
  if(ball.timeWhenLastSeen)
  {
    const auto& specification = read<BallSpecification>("BallSpecification");
    estimates << "{\"xy_robot_mm\":";
    vector(estimates, ball.estimate.position);
    estimates << ",\"velocity_robot_mm_s\":";
    vector(estimates, ball.estimate.velocity);
    estimates << ",\"field_xy_mm\":";
    vector(estimates, fieldBall.positionOnField);
    estimates << ",\"range_robot_mm\":" << Mark2Capture::number(ball.estimate.position.norm())
              << ",\"predicted_250ms_robot_mm\":";
    vector(estimates, BallPhysics::propagateBallPosition(ball.estimate.position, ball.estimate.velocity, 0.25f, specification));
    estimates << ",\"predicted_500ms_robot_mm\":";
    vector(estimates, BallPhysics::propagateBallPosition(ball.estimate.position, ball.estimate.velocity, 0.5f, specification));
    estimates << ",\"predicted_stop_robot_mm\":";
    vector(estimates, fieldBall.endPositionRelative);
    estimates << '}';
  }
  else
    estimates << "null";
  estimates << '}' << std::endl;
  if(!estimates)
  {
    K1VisionColor::fail();
    return;
  }
  lastTimestamp = pendingTimestamp = timestamp;
  ++written;
}

bool K1VisionCognition::afterFrame()
{
  if(pendingTimestamp)
  {
    // ModuleContainer has delivered this frame's feedback to Color.
    completedTimestamp = pendingTimestamp;
    pendingTimestamp = 0;
  }
  return true;
}
