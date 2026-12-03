/**
 * @file MujocoReplayProvider.cpp
 *
 * This file implements a module that replays a MuJoCo camera bundle into the
 * B-Human vision pipeline.  See MujocoReplayProvider.h for the contract.
 *
 * The manifest consumed here is ``manifest.tsv`` written by robocup_mujoco:
 *
 *   # timestamp_ms width_pairs height fx fy cx cy r00 .. r22 tx ty tz ball_radius_mm yuyv_file
 *
 * ``width_pairs`` is the number of YUYV pixel pairs, i.e. exactly
 * ``CameraImage.width``; the pixel width in ``CameraInfo`` is twice that.
 *
 * @author robocup_mujoco integration
 */

#include "MujocoReplayProvider.h"
#include "Platform/Thread.h"
#include "Platform/Time.h"
#include "Math/RotationMatrix.h"
#include "Tools/Math/Transformation.h"
#include "Framework/Blackboard.h"
#include "Framework/Settings.h"
#include "Streaming/Global.h"
#include "Streaming/InStreams.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

MAKE_MODULE(MujocoReplayProvider);

thread_local MujocoReplayProvider* MujocoReplayProvider::theInstance = nullptr;
std::string MujocoReplayProvider::manifestPathOverride;
bool MujocoReplayProvider::liveMode = false;
bool MujocoReplayProvider::modelingMode = false;
std::atomic<bool> MujocoReplayProvider::replayLoops{false};
std::atomic<bool> MujocoReplayProvider::failed{false};
std::atomic<size_t> MujocoReplayProvider::loadedFrames{0};
std::atomic<size_t> MujocoReplayProvider::completedFrames{0};
std::atomic<size_t> MujocoReplayProvider::providedFrames{0};

/** Report a load failure both on stdout (headless tools have no debug channel)
 *  and via OUTPUT_ERROR (which goes to the framework's debug queue). */
static void reportFailure(const std::string& message)
{
  std::cerr << "[MujocoReplayProvider] " << message << std::endl;
  OUTPUT_ERROR(message.c_str());
}

MujocoReplayProvider::MujocoReplayProvider()
{
  if(modeling())
  {
    InMapFile specification("ballSpecification.cfg");
    if(specification.exists())
      specification >> modelingBallSpecification;
    else
    {
      reportFailure("cannot load the native ballSpecification.cfg for modeling replay");
      failed = true;
    }
  }
  const std::string& path = manifestPathOverride.empty() ? manifestPath : manifestPathOverride;
  manifest.open(path, std::ios::binary);
  if(!manifest.is_open())
  {
    reportFailure("cannot open " + path);
    failed = true;
  }
  else
  {
    const size_t base = path.find_last_of("/\\");
    manifestDirectory = base == std::string::npos ? std::string() : path.substr(0, base + 1);
    replayLoops = loop && !live();
    if(!readManifest() || records.empty())
    {
      if(records.empty())
        reportFailure("no frames in " + path);
      failed = true;
    }
  }
  // RobotBallPerceptor selects its model from the first manifest row's geometry.
  if(Blackboard::getInstance().exists("CameraInfo"))
    update(static_cast<CameraInfo&>(Blackboard::getInstance()["CameraInfo"]));
  theInstance = this;
}

MujocoReplayProvider::~MujocoReplayProvider()
{
  theInstance = nullptr;
}

bool MujocoReplayProvider::decodeRecord(const std::string& line, Record& record, unsigned precedingTimestamp)
{
  std::istringstream fields(line);
  fields >> record.timestamp >> record.widthPairs >> record.height
         >> record.fx >> record.fy >> record.cx >> record.cy;
  for(int r = 0; r < 3; ++r)
    for(int c = 0; c < 3; ++c)
      fields >> record.rotation[r][c];
  fields >> record.translation[0] >> record.translation[1] >> record.translation[2]
         >> record.ballRadius >> record.imageFile;
  if(modeling())
  {
    float yaw = 0.f;
    fields >> record.odometry.translation.x() >> record.odometry.translation.y() >> yaw >> record.bodyYawRate;
    if(!record.odometry.translation.allFinite() || !std::isfinite(yaw) || !std::isfinite(record.bodyYawRate))
      return false;
    record.odometry.rotation = yaw;
  }
  return fields && record.widthPairs > 0 && record.height > 0 && record.fx > 0.f && record.fy > 0.f && record.ballRadius > 0.f
         && (!(live() || modeling()) || record.timestamp > precedingTimestamp);
}

bool MujocoReplayProvider::checkFirstModelingFrame(const std::string& path)
{
  std::ifstream file(path);
  std::string line;
  while(std::getline(file, line))
    if(!line.empty() && line[0] != '#')
    {
      Record record;
      return decodeRecord(line, record, 0);
    }
  return false;
}

bool MujocoReplayProvider::readManifest()
{
  manifest.clear();
  manifest.seekg(readOffset);
  std::string line;
  while(std::getline(manifest, line))
  {
    if(live() && manifest.eof())
      break; // Retry a partially written row on the next poll.
    readOffset += static_cast<std::streamoff>(line.size()) + 1;
    if(line.empty() || line[0] == '#')
      continue;
    Record record;
    if(!decodeRecord(line, record, lastTimestamp))
    {
      reportFailure("malformed manifest line: " + line);
      return false;
    }
    lastTimestamp = record.timestamp;
    record.imageFile.insert(0, manifestDirectory);
    records.push_back(record);
    ++loadedFrames;
  }
  return true;
}

bool MujocoReplayProvider::loadImage(const Record& record)
{
  std::ifstream stream(record.imageFile, std::ios::binary);
  if(!stream.is_open())
  {
    reportFailure("cannot open " + record.imageFile);
    return false;
  }
  const size_t expected = static_cast<size_t>(record.widthPairs) * record.height * 4; // YUYVPixel = {y0,u,y1,v}
  buffer.resize(expected);
  if(!stream.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(expected))
     || stream.peek() != std::char_traits<char>::eof())
  {
    reportFailure(record.imageFile + " does not contain " + std::to_string(expected) + " YUYV bytes");
    return false;
  }
  return true;
}

void MujocoReplayProvider::update(CameraImage& theCameraImage)
{
  if(failed || index >= records.size())
  {
    theCameraImage.setResolution(0, 0);
    return;
  }
  const Record& record = records[index];
  if(!provided && !loadImage(record))
  {
    failed = true;
    theCameraImage.setResolution(0, 0);
    return;
  }

  // Zero copy: the representation references the provider's buffer, exactly like
  // LogDataProvider does for replayed images.  width is the number of YUYV pairs.
  theCameraImage.setReference(static_cast<unsigned>(record.widthPairs), static_cast<unsigned>(record.height),
                              buffer.data(), record.timestamp);
  if(!provided)
  {
    provided = true;
    ++providedFrames;
  }
}

void MujocoReplayProvider::update(CameraInfo& theCameraInfo)
{
  if(index >= records.size())
    return;
  const Record& record = records[index];
  theCameraInfo.width = record.widthPairs * 2;   // CameraInfo counts real pixels
  theCameraInfo.height = record.height;
  theCameraInfo.opticalCenter = Vector2f(record.cx, record.cy);
  theCameraInfo.openingAngleWidth = 2.f * std::atan(theCameraInfo.width / (record.fx * 2.f));
  theCameraInfo.openingAngleHeight = 2.f * std::atan(theCameraInfo.height / (record.fy * 2.f));
  theCameraInfo.updateFocalLength();
}

void MujocoReplayProvider::update(CameraMatrix& theCameraMatrix)
{
  if(failed || index >= records.size())
  {
    theCameraMatrix.isValid = false;
    return;
  }
  const Record& record = records[index];
  Matrix3f rotation;
  for(int r = 0; r < 3; ++r)
    for(int c = 0; c < 3; ++c)
      rotation(r, c) = record.rotation[r][c];
  theCameraMatrix.rotation = RotationMatrix(rotation);
  theCameraMatrix.translation = Vector3f(record.translation[0], record.translation[1], record.translation[2]);
  theCameraMatrix.isValid = true;
  theCameraMatrix.onRead(); // refresh the cached inverse
}

void MujocoReplayProvider::update(FrameInfo& theFrameInfo)
{
  if(index < records.size())
    theFrameInfo.time = records[index].timestamp;
}

void MujocoReplayProvider::update(OdometryData& odometry)
{
  if(index < records.size())
    static_cast<Pose2f&>(odometry) = records[index].odometry;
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
}

void MujocoReplayProvider::update(FallDownState& fallDownState)
{
  fallDownState.state = FallDownState::upright;
}

void MujocoReplayProvider::update(IMUValueState& imu)
{
  if(index < records.size())
    imu.gyroValues.mean.z() = records[index].bodyYawRate;
}

bool MujocoReplayProvider::frameProvided()
{
  return theInstance && theInstance->provided;
}

size_t MujocoReplayProvider::currentFrame()
{
  return theInstance ? theInstance->firstRecordIndex + theInstance->index : 0;
}

bool MujocoReplayProvider::finished()
{
  const size_t total = totalFrames();
  return failed || (total > 0 && !replayLoops && completedFrames >= total);
}

bool MujocoReplayProvider::isFrameDataComplete()
{
  MujocoReplayProvider* self = theInstance;
  if(!self || failed)
    return false;
  if(live() && self->index == self->records.size())
  {
    self->firstRecordIndex += self->index;
    self->index = 0;
    self->records.clear();
    if(!self->readManifest())
    {
      failed = true;
      return false;
    }
  }
  return !self->provided && self->index < self->records.size();
}

void MujocoReplayProvider::waitForFrameData()
{
  MujocoReplayProvider* self = theInstance;
  if(!self || failed || !self->provided)
    return;
  ++completedFrames;
  if(!live() && self->frameDelay > 0)
    Thread::sleep(static_cast<unsigned>(self->frameDelay));

  // The frame that was just processed is done; move on to the next one.
  self->provided = false;
  if(++self->index == self->records.size() && replayLoops)
    self->index = 0;
}

void MujocoReplayProvider::update(BallSpecification& specification)
{
  if(modeling())
    specification = modelingBallSpecification;
  if(index < records.size())
    specification.radius = records[index].ballRadius;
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
