/**
 * @file Threads/Motion.cpp
 *
 * This file implements the execution unit for the motion thread.
 *
 * @author Jan Fiedler
 */

#include "Modules/Infrastructure/BoosterProvider/BoosterProvider.h"
#include "Motion.h"
#include "Framework/ModulePacket.h"
#include "Framework/Settings.h"
#include "Modules/Infrastructure/LogDataProvider/LogDataProvider.h"
#include "Platform/Thread.h"
#include "Platform/Time.h"
#include "Representations/Infrastructure/JointRequest.h"
#include "Representations/Infrastructure/SensorData/JointSensorData.h"
#include "Representations/MotionControl/MotionInfo.h"
#include "Streaming/Global.h"
#include "Tools/Debugging/Mark2Capture.h"
#include "Tools/Debugging/Mark2CaptureGraph.h"
#include <cstdio>

REGISTER_EXECUTION_UNIT(Motion)

bool Motion::beforeFrame()
{
  return LogDataProvider::isFrameDataComplete();
}

void Motion::beforeModules()
{
  Mark2CaptureGraph::firstMotionFrame = 0;
  BHExecutionUnit::beforeModules();
}

void Motion::afterModules()
{
  BoosterProvider::finishFrame();
  DEBUG_RESPONSE("simulation:visionTrace")
  {
    const auto& board = Blackboard::getInstance();
    if(board.exists("JointRequest") && board.exists("JointSensorData") && board.exists("MotionInfo"))
    {
      const auto& target = static_cast<const JointRequest&>(board["JointRequest"]);
      const auto& sensed = static_cast<const JointSensorData&>(board["JointSensorData"]);
      const auto& info = static_cast<const MotionInfo&>(board["MotionInfo"]);
      std::printf("simulation-vision motion t=%u phase=%d stable=%d walk_kick=%d last_kick=%u target_rad=%.4f,%.4f measured_rad=%.4f,%.4f\n",
                  sensed.timestamp, int(info.executedPhase), info.isMotionStable, info.isWalkPhaseInWalkKick, info.lastKickTimestamp,
                  float(target.angles[Joints::lHipPitch]), float(target.angles[Joints::rHipPitch]),
                  float(sensed.angles[Joints::lHipPitch]), float(sensed.angles[Joints::rHipPitch]));
    }
  }
}

bool Motion::receivesFrameTagFrom(std::string_view source) const
{
  return source == "Cognition" && Mark2Capture::enabled();
}

void Motion::setIncomingFrameTag(std::uint64_t frame)
{
  Mark2CaptureGraph::incomingMotionFrame = frame;
}

bool Motion::afterFrame()
{
  if(Blackboard::getInstance().exists("JointSensorData"))
  {
    BH_TRACE_MSG("before waitForFrameData");
    BoosterProvider::waitForFrameData();
  }
  else
    Thread::sleep(static_cast<unsigned>(Global::getSettings().motionCycleTime * 1000.f));

  return BHExecutionUnit::afterFrame();
}
