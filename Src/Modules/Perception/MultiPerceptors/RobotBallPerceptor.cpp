/**
 * @author Krishnen Ganeshakumar
 * @author Steffen Gebhard
 */

#include "RobotBallPerceptor.h"
#include "Debugging/DebugDrawings.h"
#include "Framework/Settings.h"
#include "Math/Geometry.h"
#include "Platform/File.h"
#include "Platform/SystemCall.h"
#include "Tools/Math/Projection.h"
#include "Tools/Math/Transformation.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <cmath>
#include <cstdlib>

MAKE_MODULE(RobotBallPerceptor);

RobotBallPerceptor::RobotBallPerceptor() :
  layout{theCameraInfo.width, theCameraInfo.height}
{
  if(!layout.supported())
  {
    PerceptorDiagnostics::fail("unsupported camera dimensions");
    return;
  }
  if(SystemCall::getMode() == SystemCall::logFileReplay)
    ballPixelRadiusFactor = PerceptorDiagnostics::replayRadiusFactor(ballPixelRadiusFactor);
  if(const char* path = std::getenv("BHUMAN_REPLAY_CANDIDATES"))
    diagnostics.emplace(path);

  // Allocate 'Network'
  model = std::make_unique<NeuralNetworkONNX::Model>(std::string(File::getBHDir())
                                                     + "/Config/NeuralNets/RobotBallPerceptor/ball_robot_"
                                                     + std::to_string(theCameraInfo.width)
                                                     + ".onnx");
  NeuralNetworkONNX::CompilationSettings settings;
  settings.useTensorRT = true;
  settings.fp16 = true;
  settings.useCoreML = true;
  compiled.compile(*model, settings);

  modelReady = compiled.numOfInputs() == 1 && compiled.numOfOutputs() == 1 &&
               layout.accepts(compiled.input(0), compiled.output(0));
  if(!modelReady)
    PerceptorDiagnostics::fail("unexpected detector tensor shape or capacity");
}

void RobotBallPerceptor::update(BallPercept& theBallPercept)
{
  DECLARE_DEBUG_DRAWING("module:RobotBallPerceptor:ballEstimations", "drawingOnImage");
  DECLARE_DEBUG_DRAWING("module:RobotBallPerceptor:field", "drawingOnImage");
  DECLARE_DEBUG_DRAWING("module:RobotBallPerceptor:box", "drawingOnImage");
  if(theCameraMatrix.isValid && processFrameOnce())
  {
    theBallPercept = cachedBallPercept;
  }
  else
  {
    theBallPercept.status = BallPercept::notSeen;
  }
}

void RobotBallPerceptor::update(RobotPercept& theRobotPercept)
{
  DECLARE_DEBUG_DRAWING("module:RobotBallPerceptor:ballEstimations", "drawingOnImage");
  DECLARE_DEBUG_DRAWING("module:RobotBallPerceptor:field", "drawingOnImage");
  DECLARE_DEBUG_DRAWING("module:RobotBallPerceptor:box", "drawingOnImage");
  if(theCameraMatrix.isValid && processFrameOnce())
  {
    theRobotPercept = cachedRobotPercept;
  }
  else
  {
    theRobotPercept.robots.clear();
  }
}

void RobotBallPerceptor::filterPredictions()
{
  Vector2f relativePoint;
  Geometry::Circle ball;
  for(auto prediction = usefulPredicts.begin(); prediction != usefulPredicts.end();)
  {
    if(prediction->type == ObjectType::robot)
    {
      int left   = static_cast<int>(prediction->topLeft.x());
      int right  = static_cast<int>(prediction->bottomRight.x());
      int top    = static_cast<int>(prediction->topLeft.y());
      int bottom = static_cast<int>(prediction->bottomRight.y());

      if(right <= left || bottom <= top)
      {
        prediction = usefulPredicts.erase(prediction);
        continue;
      }

      // If robot is not big enough in comparison to a ball at the same position, skip it
      if(!Transformation::imageToRobotHorizontalPlane(Vector2f((left + right) * 0.5, bottom), 0.f, theCameraMatrix, theCameraInfo, relativePoint)
         || !Projection::calculateBallInImage(relativePoint, theCameraMatrix, theCameraInfo, theBallSpecification.radius, ball)
         || static_cast<float>(right - left) * (bottom - top) < sqr(ball.radius) * 4.f * minObstacleToBallRatio)
      {
        prediction = usefulPredicts.erase(prediction);
        continue;
      }

      // If an robot is too much inside the body contour, it is probably the body itself. Skip it.
      int pixelsAbove = 0;
      for(int i = 0; i < numOfBodyContourSamples; ++i)
      {
        const int x = left + (right - left) * i / (numOfBodyContourSamples - 1);
        int y = bottom;
        theBodyContour.clipBottom(x, y, theCameraInfo.height);
        if(y > top)
          pixelsAbove += y - top;
      }
      if(pixelsAbove < numOfBodyContourSamples * (bottom - top) * minRatioAboveBodyContour)
      {
        prediction = usefulPredicts.erase(prediction);
        continue;
      }
    }
    // keep prediction
    ++prediction;
  }
}

bool RobotBallPerceptor::processFrameOnce()
{
  if(!modelReady)
    return false;
  if(!layout.matches(theCameraInfo.width, theCameraInfo.height, theCameraImage.width, theCameraImage.height))
    return PerceptorDiagnostics::fail("camera dimensions changed or inconsistent YUYV image");
  if(numOfBodyContourSamples < 2 || numOfBodyContourSamples > layout.width)
    return PerceptorDiagnostics::fail("invalid body contour sample count");
  if(lastProcessedTimestamp == theCameraImage.timestamp)
    return true;

  if(diagnostics)
    diagnostics->begin();
  STOPWATCH("module:RobotBallPerceptor:preProcess")
    if(!layout.pack(theCameraImage, compiled.input(0)))
      return PerceptorDiagnostics::fail("incompatible camera input buffer");
  STOPWATCH("module:RobotBallPerceptor:apply") compiled.apply();
  if(diagnostics)
    diagnostics->capture(compiled.input(0), compiled.output(0));

  STOPWATCH("module:RobotBallPerceptor:extractPredictions")
    if(!PerceptorOutput::decode(layout, compiled.output(0), boxConfidenceThreshold, iouThreshold, usefulPredicts))
      return PerceptorDiagnostics::fail("invalid detector output");
  if(diagnostics && !diagnostics->write(theCameraImage.timestamp, usefulPredicts))
    return false;

  COMPLEX_DRAWING("module:RobotBallPerceptor:box")
  {
    for(const Prediction& pred : usefulPredicts)
    {
      DRAW_TEXT("module:RobotBallPerceptor:box", pred.topLeft.x(), pred.topLeft.y(),
                7, ColorRGBA(100, 255, 100, 255),
                (pred.type == ObjectType::ball ? "ball" : "robot") << ": " << pred.probability);

      RECTANGLE("module:RobotBallPerceptor:box",
                pred.topLeft.x(), pred.topLeft.y(),
                pred.bottomRight.x(), pred.bottomRight.y(), 1,
                Drawings::PenStyle::solidPen, ColorRGBA(100, 255, 100, 255));
    }
  }

  STOPWATCH("module:RobotBallPerceptor:filterPredictions") filterPredictions();
  STOPWATCH("module:RobotBallPerceptor:writeBallPercept") writeBallPercept(cachedBallPercept);
  STOPWATCH("module:RobotBallPerceptor:writeRobotPercept") writeRobotPercept(cachedRobotPercept);
  lastProcessedTimestamp = theCameraImage.timestamp;
  return true;
}

void RobotBallPerceptor::writeBallPercept(BallPercept& theBallPercept)
{
  // Set default values
  theBallPercept.status = BallPercept::notSeen;

  theBallPercept.positionInImage = Vector2f::Zero();
  theBallPercept.radiusInImage   = 0.f;

  theBallPercept.radiusOnField   = theBallSpecification.radius;
  theBallPercept.positionOnField = Vector2f::Zero();
  theBallPercept.covarianceOnField = Matrix2f::Zero();

  // Find best ball prediction
  const Prediction* bestBall = nullptr;

  for(const Prediction& prediction : usefulPredicts)
  {
    if(prediction.type == ObjectType::ball
       && (!theFieldBoundary.isValid || theFieldBoundary.getBoundaryY(static_cast<int>(prediction.center.x())) <= prediction.bottomRight.y()))
    {
      bestBall = &prediction;
      break;
    }
  }

  if(bestBall == nullptr)
    return;

  // Camera image bounds
  const float cameraWidth = static_cast<float>(theCameraInfo.width);
  const float cameraHeight = static_cast<float>(theCameraInfo.height);

  // Bounding box center
  Vector2f center = bestBall->center;

  if(center.x() < 0.f || center.y() < 0.f || center.x() >= cameraWidth || center.y() >= cameraHeight)
    return;

  const float radiusPx = 0.5f * std::max(bestBall->width, bestBall->height);

  Vector2f relativePoint;
  Geometry::Circle ball;
  for(uint8_t i = 0; i < 3; ++i)
  {
    if(!(Transformation::imageToRobotHorizontalPlane(center, theBallSpecification.radius, theCameraMatrix, theCameraInfo, relativePoint)
         && Projection::calculateBallInImage(relativePoint, theCameraMatrix, theCameraInfo, theBallSpecification.radius, ball)))
    {
      return;
    }

    if(bestBall->bottomRight.x() >= theCameraInfo.width - 3)
    {
      center.x() = bestBall->topLeft.x() + ball.radius;
    }
    if(bestBall->bottomRight.y() >= theCameraInfo.height - 3)
    {
      center.y() = bestBall->topLeft.y() + ball.radius;
    }
    if(bestBall->topLeft.x() <= 3)
    {
      center.x() = bestBall->bottomRight.x() - ball.radius;
    }
    if(bestBall->topLeft.y() <= 3)
    {
      center.y() = bestBall->bottomRight.y() - ball.radius;
    }
  }

  const float allowedOffs = ball.radius * ballPixelRadiusFactor + ballPixelRadiusBaseOffset;
  if(radiusPx > ball.radius + allowedOffs || radiusPx < ball.radius - allowedOffs)
  {
    RECTANGLE("module:RobotBallPerceptor:box",
              bestBall->topLeft.x(), bestBall->topLeft.y(),
              bestBall->bottomRight.x(), bestBall->bottomRight.y(), 1,
              Drawings::PenStyle::solidPen, ColorRGBA(255, 100, 100, 255));
    return;
  }

  // Fill image percept
  theBallPercept.status = BallPercept::seen;
  theBallPercept.positionInImage = center;
  theBallPercept.radiusInImage   = radiusPx;

  Vector2f posOnField;
  Matrix2f covOnField;
  if(theMeasurementCovariance.transformPointWithCov(center,
                                                    theBallSpecification.radius,
                                                    posOnField,
                                                    covOnField))
  {
    theBallPercept.positionOnField   = posOnField;
    theBallPercept.covarianceOnField = covOnField;
  }
  else
  {
    // Projection failed
    theBallPercept.status = BallPercept::notSeen;
    return;
  }
  DRAW_TEXT("module:RobotBallPerceptor:ballEstimations", bestBall->topLeft.x(),
            bestBall->bottomRight.y() + 20, 10, ColorRGBA(100, 255, 100, 255),
            "Other ball distance: " << sqrt(sqr(posOnField.norm()) + sqr(theCameraMatrix.translation.z() - theBallSpecification.radius)) << "mm");
}

void RobotBallPerceptor::writeRobotPercept(RobotPercept& theRobotPercept)
{
  // Clear previous robots
  theRobotPercept.robots.clear();

  // Camera image bounds
  const float cameraHeight = static_cast<float>(theCameraInfo.height);

  for(const Prediction& p : usefulPredicts)
  {
    if(p.type != ObjectType::robot)
      continue;

    // Clamp bounding box bottom to image borders
    const float leftX   = p.topLeft.x();
    const float rightX  = p.bottomRight.x();
    const float bottomY = p.bottomRight.y();
    const float topY    = p.topLeft.y();

    RECTANGLE("module:RobotBallPerceptor:field",
              p.topLeft.x(), p.topLeft.y(),
              p.bottomRight.x(), p.bottomRight.y(), 1,
              Drawings::PenStyle::solidPen, ColorRGBA(255, 100, 100, 255));

    if(!(bottomY < cameraHeight - 1.f))
      continue;

    // Points of robot in image coordinates
    const Vector2f bottomCenterImg(0.5f * (leftX + rightX), bottomY);
    Vector2f bottomLeftImg(leftX, bottomY);
    Vector2f bottomRightImg(rightX, bottomY);

    RobotPercept::Robot robot;
    robot.type = RobotPercept::Type::unknown;

    // This can often be wrong
    robot.fallen = (p.width > p.height);

    // Perform conversion from image to field coordinates,
    // including heuristic distortion correction based on assumed robot size.

    // Center of box (in image) is assumed to be the actual robot center:
    const float boxCenterX(0.5f * (leftX + rightX));
    const float boxCenterY(0.5f * (bottomY + topY));
    const Vector2f boxCenterImg = Vector2f(boxCenterX, boxCenterY);
    // Computed the assumed height over ground (in field coordinates) of the box center:
    const Settings::RobotType robotType = Global::getSettings().robotType;
    const float assumedRobotHeight = robotType == Settings::k1 ? 950.f : 1180.f;
    const float assumedShoulderHeight = robotType == Settings::k1 ? 950.f - 160.f : 1180.f - 220.f;
    const float assumedCenterHeight = topY == 0.f ? assumedShoulderHeight / 2.f : assumedRobotHeight / 2.f;
    // Project robot center to the ground (in relative field coordinates)...
    Vector2f centerOnGround;
    if(!Transformation::imageToRobotHorizontalPlane(boxCenterImg, assumedCenterHeight, theCameraMatrix, theCameraInfo, centerOnGround))
      continue;
    // ... and the center point back into the the image:
    Vector2f newBottomCenterImage;
    if(!Transformation::robotToImage(centerOnGround, theCameraMatrix, theCameraInfo, newBottomCenterImage))
      continue;
    // Finally compute center point (in relative field coordinates) based on new image x coordinate and
    // the bottom y coordinate of original bounding box, which has less trouble with outliers (but it is still not a really good solution):
    if(!theMeasurementCovariance.transformPointWithCov(Vector2f(newBottomCenterImage.x(), bottomCenterImg.y()), 0.f, robot.center, robot.covariance))
      continue;

    // Heuristic for adapting the outermost left and the right points of the robot (in image coordinates),
    // assuming that both should have the same distance to the center:
    if(!robot.fallen)
    {
      const float widthToLeft = std::abs(newBottomCenterImage.x() - bottomLeftImg.x());
      const float widthToRight = std::abs(newBottomCenterImage.x() - bottomRightImg.x());
      if(widthToRight < widthToLeft)
        bottomLeftImg.x() = newBottomCenterImage.x() - widthToRight;
      else
        bottomRightImg.x() = newBottomCenterImage.x() + widthToLeft;
    }
    // Project robot's left and right points to field coordinates
    if(!Transformation::imageToRobot(bottomLeftImg, theCameraMatrix, theCameraInfo, robot.left))
      continue;
    if(!Transformation::imageToRobot(bottomRightImg, theCameraMatrix, theCameraInfo, robot.right))
      continue;
    // This might happen and produces an unwanted result:
    if(robot.left == robot.right)
      continue;
    // Correction step to prevent super thin robots (might happen, if center point is very close to one side):
    auto adaptDistance = [](const Vector2f& base, Vector2f& side) -> void
    {
      const float minDist = 100.f;
      const Vector2f baseToSide(side - base);
      if(baseToSide.norm() < minDist)
        side = base + baseToSide.normalized(minDist);
    };
    adaptDistance(robot.center, robot.right);
    adaptDistance(robot.center, robot.left);

    // Current approach detects the robot points closest to the observer,
    // move these points a bit away towards the hypothetical robot center:
    robot.center.normalize(robot.center.norm() + theRobotDimensions.robotDepth);
    robot.left.normalize(robot.left.norm() + theRobotDimensions.robotDepth);
    robot.right.normalize(robot.right.norm() + theRobotDimensions.robotDepth);

    // Finally, classify the jersey color and add robot to the list
    if(robot.fallen)
      robot.type = RobotPercept::unknown;
    else
      theJerseyClassifier.detectJersey(robot);
    robot.topLeftInImage = Vector2i(static_cast<int>(leftX), static_cast<int>(topY));
    robot.bottomRightInImage = Vector2i(static_cast<int>(rightX), static_cast<int>(bottomY));
    theRobotPercept.robots.emplace_back(robot);
  }
}
