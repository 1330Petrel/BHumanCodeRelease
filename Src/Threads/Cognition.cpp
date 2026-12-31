/**
 * @file Threads/Cognition.cpp
 *
 * This file implements the execution unit for the cognition thread.
 *
 * @author Jan Fiedler
 */

#include "Cognition.h"
#include "Debugging/DebugRequest.h"
#include "Framework/Settings.h"
#include "Modules/Infrastructure/InterThreadProviders/PerceptionProviders.h"
#include "Modules/Infrastructure/LogDataProvider/LogDataProvider.h"
#include "Platform/SystemCall.h"
#include "Platform/Thread.h"
#include "Representations/BehaviorControl/FieldBall.h"
#include "Representations/Communication/BHumanMessageOutputGenerator.h"
#include "Representations/Modeling/FilteredBallPercepts.h"
#include "Representations/MotionControl/MotionRequest.h"
#include "Streaming/Global.h"
#include "Tools/Debugging/Mark2Capture.h"
#include <locale>
#include <sstream>
#include "Representations/Modeling/BallModel.h"
#include "Representations/Modeling/PerceptRegistration.h"
#include "Representations/Modeling/RobotPose.h"
#include <cstdio>

REGISTER_EXECUTION_UNIT(Cognition)

Cognition::Cognition()
{
  Blackboard::getInstance().alloc<ColorFrameInfo>("ColorFrameInfo").time = minTime;
}

Cognition::~Cognition()
{
  Blackboard::getInstance().free("ColorFrameInfo");
}

bool Cognition::beforeFrame()
{
  // Currently replaying a log file?
  const bool replay = SystemCall::getMode() == SystemCall::logFileReplay
                      && LogDataProvider::exists();

  // During replay if there is no new frame and no delayed frame, there is nothing to process
  if(replay && !LogDataProvider::isFrameDataComplete(false) && !delayedLogCounter)
  {
    return false;
  }

  const unsigned frameTime = static_cast<FrameInfo*>(const_cast<Streamable*>(&Blackboard::getInstance()
                             ["ColorFrameInfo"]))->time;

  // Begin a new frame if either there is data for a new one left over from
  // the previous frame or we have two from which we can choose.
  if(frameTime != lastFrameTime)
  {
    lastFrameTime = frameTime;

    // The frame will be processed, so no delay and no data waiting anymore
    delayedLogCounter = 0;

    // During replay, acknowledge that a new frame was received
    if(replay)
      LogDataProvider::isFrameDataComplete();

    return true;
  }
  else if(replay)
  {
    // Give Upper and Lower time to process the data. However, since logs can be
    // replayed at different speeds, this code is not bullet-proof. There must
    // be a timeout, because a frame from Upper or Lower can actually be missing
    // and the log would get stuck.
    Thread::sleep(3);
    if(++delayedLogCounter >= 11)
    {
      LogDataProvider::isFrameDataComplete();
      delayedLogCounter = 1;
      return Global::getDebugRequestTable().pollCounter > 0;
    }
  }

  return false;
}

void Cognition::beforeModules()
{
  if(incomingTraceFrame && incomingTraceFrame != lastTraceFrame &&
     Blackboard::getInstance().exists("ColorFrameInfo"))
  {
    lastTraceFrame = incomingTraceFrame;
    const auto now = Mark2Capture::monotonicNs();
    const auto time = static_cast<const ColorFrameInfo&>(Blackboard::getInstance()["ColorFrameInfo"]).time;
    Mark2Capture::event("cognition", incomingTraceFrame, "\"frame_time_ms\":" + std::to_string(time), now);
  }
  BHExecutionUnit::beforeModules();
  if(SystemCall::getMode() != SystemCall::physicalRobot)
  {
    DEBUG_RESPONSE_NOT("unmute")
      SystemCall::mute(true);
    else
      SystemCall::mute(false);
  }
}

void Cognition::afterModules()
{
  outgoingTraceFrame = 0;
  const Blackboard& board = Blackboard::getInstance();
  if(incomingTraceFrame && board.exists("ColorFrameInfo") && board.exists("MotionRequest"))
  {
    const auto now = Mark2Capture::monotonicNs();
    const auto& request = static_cast<const MotionRequest&>(board["MotionRequest"]);
    if(request.ballEstimateTimestamp == static_cast<const ColorFrameInfo&>(board["ColorFrameInfo"]).time)
    {
      outgoingTraceFrame = incomingTraceFrame;
      if(outgoingTraceFrame != lastOutputTraceFrame)
      {
        lastOutputTraceFrame = outgoingTraceFrame;
        std::ostringstream fields;
        fields.imbue(std::locale::classic());
        fields << "\"frame_time_ms\":" << request.ballEstimateTimestamp
               << ",\"ball_last_seen_ms\":" << request.ballTimeWhenLastSeen
               << ",\"ball_estimate_robot_mm\":[" << Mark2Capture::number(request.ballEstimate.position.x())
               << ',' << Mark2Capture::number(request.ballEstimate.position.y())
               << "],\"ball_velocity_robot_mm_s\":[" << Mark2Capture::number(request.ballEstimate.velocity.x())
               << ',' << Mark2Capture::number(request.ballEstimate.velocity.y())
               << "],\"motion_request\":" << static_cast<unsigned>(request.motion) << ",\"filtered_observation_times_ms\":";
        if(board.exists("FilteredBallPercepts"))
        {
          fields << '[';
          const auto& percepts = static_cast<const FilteredBallPercepts&>(board["FilteredBallPercepts"]).percepts;
          for(std::size_t i = 0; i < percepts.size(); ++i)
          {
            if(i)
              fields << ',';
            fields << percepts[i].timeWhenSeen;
          }
          fields << ']';
        }
        else
          fields << "null";
        Mark2Capture::event("cognition_output", incomingTraceFrame, fields.str(), now);
      }
    }
  }
  DEBUG_RESPONSE("simulation:visionTrace")
  {
    const auto& board = Blackboard::getInstance();
    if(board.exists("BallModel") && board.exists("FieldBall") && board.exists("FilteredBallPercepts") &&
       board.exists("PerceptRegistration") && board.exists("RobotPose") && board.exists("MotionRequest"))
    {
      const auto& ball = static_cast<const BallModel&>(board["BallModel"]);
      const auto& fieldBall = static_cast<const FieldBall&>(board["FieldBall"]);
      const auto& filtered = static_cast<const FilteredBallPercepts&>(board["FilteredBallPercepts"]);
      const auto& registration = static_cast<const PerceptRegistration&>(board["PerceptRegistration"]);
      const auto& pose = static_cast<const RobotPose&>(board["RobotPose"]);
      const auto& motion = static_cast<const MotionRequest&>(board["MotionRequest"]);
      std::printf("simulation-vision cognition t=%u accepted=%zu last_seen=%u ball_mm=%.1f,%.1f velocity_mm_s=%.1f,%.1f end_mm=%.1f,%.1f "
                  "registrations=%d,%d,%d pose_mm_rad=%.1f,%.1f,%.4f pose_quality=%d motion=%d\n",
                  lastFrameTime, filtered.percepts.size(), ball.timeWhenLastSeen, ball.estimate.position.x(), ball.estimate.position.y(),
                  ball.estimate.velocity.x(), ball.estimate.velocity.y(), fieldBall.endPositionRelative.x(), fieldBall.endPositionRelative.y(),
                  registration.totalNumberOfAvailableAbsolutePoseMeasurements, registration.totalNumberOfAvailableLandmarks,
                  registration.totalNumberOfAvailableLines, pose.translation.x(), pose.translation.y(), float(pose.rotation), int(pose.quality), int(motion.motion));
    }
  }
  if(Blackboard::getInstance().exists("BHumanMessageOutputGenerator")
     && static_cast<const BHumanMessageOutputGenerator&>(Blackboard::getInstance()["BHumanMessageOutputGenerator"]).send
     && static_cast<const BHumanMessageOutputGenerator&>(Blackboard::getInstance()["BHumanMessageOutputGenerator"]).sendThisFrame
     && static_cast<const BHumanMessageOutputGenerator&>(Blackboard::getInstance()["BHumanMessageOutputGenerator"]).sendThisFrame())
  {
    BH_TRACE_MSG("before BHumanMessageOutputGenerator::send()");
    static_cast<const BHumanMessageOutputGenerator&>(Blackboard::getInstance()["BHumanMessageOutputGenerator"]).send();
  }
}

bool Cognition::receivesFrameTagFrom(std::string_view source) const
{
  return source == "Color" && Mark2Capture::enabled();
}

void Cognition::setIncomingFrameTag(std::uint64_t frame)
{
  incomingTraceFrame = frame;
}

std::uint64_t Cognition::outgoingFrameTag() const
{
  return outgoingTraceFrame;
}

bool Cognition::afterFrame()
{
  // If there is already a frame waiting to be processed, do not wait for the next one to arrive.
  return !delayedLogCounter;
}
