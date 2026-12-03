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
#include "Representations/Infrastructure/CameraImage.h"
#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Representations/Perception/FieldPercepts/LinesPercept.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"
#include <cstdint>
#include <cstdio>

REGISTER_EXECUTION_UNIT(Perception)

bool Perception::beforeFrame()
{
  return (LogDataProvider::isFrameDataComplete()
          && RealSenseProvider::isFrameDataComplete()
          && X5CameraProvider::isFrameDataComplete());
}

void Perception::beforeModules()
{
  BHExecutionUnit::beforeModules();
  // Reset coordinate system for debug field drawing
  DEBUG_DRAWING("perception:Reset", "drawingOnField") // Set the origin to the (0,0,0)
  {
    ORIGIN("perception:Reset", 0, 0, 0);
  }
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
