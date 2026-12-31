#include "MujocoReplayProvider.h"
#include "Framework/Blackboard.h"
#include "Framework/Settings.h"
#include "Math/RotationMatrix.h"
#include "Streaming/Global.h"
#include "Streaming/InStreams.h"
#include "Tools/Math/Transformation.h"
#include <iostream>

MAKE_MODULE(MujocoReplayProvider);

thread_local MujocoReplayProvider* MujocoReplayProvider::theInstance = nullptr;

MujocoReplayProvider::MujocoReplayProvider()
{
  if(modeling())
  {
    InMapFile specification("ballSpecification.cfg");
    specification >> modelingBallSpecification;
  }
  // The detector selects its model during construction, before its first update.
  if(Blackboard::getInstance().exists("CameraInfo"))
    update(static_cast<CameraInfo&>(Blackboard::getInstance()["CameraInfo"]));
  theInstance = this;
}

MujocoReplayProvider::~MujocoReplayProvider()
{
  theInstance = nullptr;
}

bool MujocoReplayProvider::isFrameDataComplete()
{
  if(!theInstance || hasFailed() || theInstance->provided ||
     std::chrono::steady_clock::now() < theInstance->nextFrame)
    return false;
  try
  {
    return input->prepareFrame();
  }
  catch(const std::exception& error)
  {
    std::cerr << "MujocoReplay: " << error.what() << std::endl;
    input->failed = true;
    return false;
  }
}

void MujocoReplayProvider::waitForFrameData()
{
  if(!frameProvided() || hasFailed())
    return;
  theInstance->provided = false;
  if(!live() && delayMs)
    theInstance->nextFrame = std::chrono::steady_clock::now() + std::chrono::milliseconds(delayMs);
  input->advance();
}

void MujocoReplayProvider::update(CameraImage& image)
{
  if(!input->hasFrame())
    return;
  const auto& frame = input->current();
  image.setReference(static_cast<unsigned>(frame.widthPairs), static_cast<unsigned>(frame.height),
                     input->pixels(), frame.timestamp);
  if(!provided)
  {
    provided = true;
    ++input->provided;
  }
}

void MujocoReplayProvider::update(CameraInfo& theCameraInfo)
{
  if(!input->hasFrame())
    return;
  const auto& record = input->current();
  theCameraInfo.width = record.widthPairs * 2;   // CameraInfo counts real pixels
  theCameraInfo.height = record.height;
  theCameraInfo.opticalCenter = Vector2f(record.cx, record.cy);
  theCameraInfo.openingAngleWidth = 2.f * std::atan(theCameraInfo.width / (record.fx * 2.f));
  theCameraInfo.openingAngleHeight = 2.f * std::atan(theCameraInfo.height / (record.fy * 2.f));
  theCameraInfo.updateFocalLength();
}

void MujocoReplayProvider::update(CameraMatrix& theCameraMatrix)
{
  if(hasFailed() || !input->hasFrame())
  {
    theCameraMatrix.isValid = false;
    return;
  }
  const auto& record = input->current();
  Matrix3f rotation;
  for(int r = 0; r < 3; ++r)
    for(int c = 0; c < 3; ++c)
      rotation(r, c) = record.rotation[r * 3 + c];
  theCameraMatrix.rotation = RotationMatrix(rotation);
  theCameraMatrix.translation = Vector3f(record.translation[0], record.translation[1], record.translation[2]);
  theCameraMatrix.isValid = true;
  theCameraMatrix.onRead(); // refresh the cached inverse
}

void MujocoReplayProvider::update(FrameInfo& theFrameInfo)
{
  if(input->hasFrame())
    theFrameInfo.time = input->current().timestamp;
}

void MujocoReplayProvider::update(OdometryData& odometry)
{
  if(input->hasFrame())
  {
    const auto& pose = input->current().odometry;
    static_cast<Pose2f&>(odometry) = Pose2f(pose[2], pose[0], pose[1]);
  }
}

void MujocoReplayProvider::update(MotionInfo& motion)
{
  motion.executedPhase = MotionPhase::stand;
  // The rig cannot contact the ball with its feet. Skip the estimator's contact stage.
  motion.isMotionStable = false;
}

void MujocoReplayProvider::update(GameState& gameState)
{
  gameState.state = GameState::playing;
  gameState.playerState = GameState::active;
  gameState.playerNumber = Global::getSettings().playerNumber;
  if(input->simulated)
  {
    gameState.ownTeam.playerStates.fill(GameState::substitute);
    gameState.ownTeam.playerStates[gameState.playerNumber - Settings::lowestValidPlayerNumber] = GameState::active;
  }
}

void MujocoReplayProvider::update(FallDownState& fallDownState)
{
  fallDownState.state = FallDownState::upright;
}

void MujocoReplayProvider::update(IMUValueState& imu)
{
  if(input->hasFrame())
    imu.gyroValues.mean.z() = input->current().bodyYawRate;
}

void MujocoReplayProvider::update(BallSpecification& specification)
{
  if(modeling())
    specification = modelingBallSpecification;
  if(input->hasFrame())
    specification.radius = input->current().ballRadius;
}

void MujocoReplayProvider::update(RobotDimensions& dimensions)
{
  dimensions.robotDepth = 100.f; // Only used for robot output, not ball perception.
}

void MujocoReplayProvider::update(BodyContour& contour)
{
  contour.lines.clear(); // T2 self silhouette unavailable: explicit replay approximation.
}

void MujocoReplayProvider::update(FieldBoundary& boundary)
{
  boundary.isValid = false; // No native field-boundary extraction in this ball-only graph.
}

void MujocoReplayProvider::update(JerseyClassifier& classifier)
{
  classifier.detectJersey = [](RobotPercept::Robot&) {}; // Ball-only replay.
}

void MujocoReplayProvider::update(MeasurementCovariance& measurement)
{
  measurement.transformPointWithCov = [this](const Vector2f& pixel, float z, Vector2f& position, Matrix2f& covariance)
  {
    CameraInfo info;
    CameraMatrix matrix;
    update(info);
    update(matrix);
    covariance = Matrix2f::Identity(); // Deterministic 1 mm^2 replay covariance, not calibrated sensor noise.
    return Transformation::imageToRobotHorizontalPlane(pixel, z, matrix, info, position);
  };
}
