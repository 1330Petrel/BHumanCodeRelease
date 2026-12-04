#include "K1VisionInputProvider.h"
#include "Framework/Blackboard.h"
#include "Framework/Settings.h"
#include "Math/RotationMatrix.h"
#include "Streaming/Global.h"
#include "Streaming/InStreams.h"
#include "Tools/Debugging/Mark2Capture.h"
#include "Tools/Math/Transformation.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

MAKE_MODULE(K1VisionInputProvider);

thread_local K1VisionInputProvider* K1VisionInputProvider::instance = nullptr;
std::filesystem::path K1VisionInputProvider::session;
std::atomic<bool> K1VisionInputProvider::inputFailed{false};
std::atomic<bool> K1VisionInputProvider::reachedEnd{false};
std::atomic<std::size_t> K1VisionInputProvider::readCount{0};
std::atomic<std::size_t> K1VisionInputProvider::completedCount{0};

K1VisionInputProvider::K1VisionInputProvider() :
  manifest(session / "manifest.tsv", std::ios::binary)
{
  instance = this;
  InMapFile specification("ballSpecification.cfg");
  if(specification.exists())
    specification >> ballSpecification;
  else
    fail("could not load ballSpecification.cfg");
  if(!manifest.is_open() || !loadNext())
    fail("could not load the first image");
  // The native detector selects its model from CameraInfo during construction.
  Blackboard& board = Blackboard::getInstance();
  if(board.exists("CameraInfo"))
    update(static_cast<CameraInfo&>(board["CameraInfo"]));
}

K1VisionInputProvider::~K1VisionInputProvider()
{
  instance = nullptr;
}

void K1VisionInputProvider::fail(const char* message)
{
  if(!inputFailed.exchange(true))
    std::cerr << "K1 vision input: " << message << std::endl;
}

std::string K1VisionInputProvider::imageName(std::size_t index)
{
  std::ostringstream stream;
  stream << "yuyv/" << std::setfill('0') << std::setw(8) << index << ".yuyv";
  return stream.str();
}

bool K1VisionInputProvider::decode(const std::string& line, Record& row, unsigned precedingTimestamp, std::size_t index)
{
  std::istringstream fields(line);
  fields >> row.timestamp >> row.widthPairs >> row.height >> row.fx >> row.fy >> row.cx >> row.cy;
  for(int r = 0; r < 3; ++r)
    for(int c = 0; c < 3; ++c)
      fields >> row.rotation(r, c);
  std::string image;
  float yaw = 0.f;
  fields >> row.translation.x() >> row.translation.y() >> row.translation.z() >> row.radius >> image
         >> row.odometry.translation.x() >> row.odometry.translation.y() >> yaw >> row.bodyYawRate
         >> row.timing.receiveNs;
  if(!fields || row.timestamp <= precedingTimestamp || row.widthPairs != 272 || row.height != 448 ||
     image != imageName(index) || !std::isfinite(yaw) || !std::isfinite(row.bodyYawRate) ||
     !(std::isfinite(row.fx) && row.fx > 0 && std::isfinite(row.fy) && row.fy > 0) ||
     !std::isfinite(row.cx) || !std::isfinite(row.cy) ||
     !(std::isfinite(row.radius) && row.radius > 0) || !row.rotation.allFinite() ||
     !row.translation.allFinite() || !row.odometry.translation.allFinite())
    return false;
  if(fields >> image)
    return false;
  row.odometry.rotation = yaw;
  row.timing.index = index;
  return true;
}

int K1VisionInputProvider::firstFrameStatus()
{
  const bool done = std::filesystem::exists(session / "manifest.done");
  std::ifstream input(session / "manifest.tsv", std::ios::binary);
  std::string line;
  while(std::getline(input, line))
  {
    if(input.eof())
      break;
    if(!line.empty() && line.front() != '#')
    {
      Record start;
      return decode(line, start, 0, 0) ? 1 : -1;
    }
  }
  return done ? -1 : 0;
}

bool K1VisionInputProvider::loadNext()
{
  if(inputFailed || reachedEnd)
    return false;
  const bool done = std::filesystem::exists(session / "manifest.done");
  manifest.clear();
  manifest.seekg(readOffset);
  std::string line;
  while(std::getline(manifest, line))
  {
    if(manifest.eof())
    {
      if(done)
        fail("the finished manifest contains a partial row");
      return false;
    }
    readOffset += static_cast<std::streamoff>(line.size()) + 1;
    if(line.empty() || line.front() == '#')
      continue;

    Record next;
    const std::size_t index = readCount.load();
    if(!decode(line, next, lastTimestamp, index))
    {
      fail("malformed manifest row");
      return false;
    }
    next.timing.readStartNs = Mark2Capture::monotonicNs();
    std::ifstream image(session / imageName(index), std::ios::binary);
    pixels.resize(static_cast<std::size_t>(next.widthPairs) * next.height * sizeof(PixelTypes::YUYVPixel));
    if(!image.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size())) ||
       image.peek() != std::char_traits<char>::eof())
    {
      fail("could not read the complete manifest image");
      return false;
    }
    next.timing.readEndNs = Mark2Capture::monotonicNs();
    record = next;
    lastTimestamp = next.timestamp;
    ++readCount;
    return true;
  }
  if(!manifest.eof())
    fail("could not read the manifest");
  else if(done)
    reachedEnd = true;
  return false;
}

bool K1VisionInputProvider::frameIsReady()
{
  return instance && !inputFailed && !instance->provided &&
         (instance->record || instance->loadNext());
}

bool K1VisionInputProvider::frameWasProvided()
{
  return instance && instance->provided;
}

K1VisionInputProvider::FrameTiming K1VisionInputProvider::frameTiming()
{
  return instance->record->timing;
}

void K1VisionInputProvider::acknowledgeFrame()
{
  instance->provided = false;
  instance->record.reset();
  ++completedCount;
}

void K1VisionInputProvider::update(CameraImage& image)
{
  if(record)
  {
    image.setReference(static_cast<unsigned>(record->widthPairs), static_cast<unsigned>(record->height),
                       pixels.data(), record->timestamp);
    provided = true;
  }
}

void K1VisionInputProvider::update(CameraInfo& info)
{
  if(!record)
    return;
  info.width = record->widthPairs * 2;
  info.height = record->height;
  info.opticalCenter = Vector2f(record->cx, record->cy);
  info.openingAngleWidth = 2.f * std::atan(info.width / (record->fx * 2.f));
  info.openingAngleHeight = 2.f * std::atan(info.height / (record->fy * 2.f));
  info.updateFocalLength();
}

void K1VisionInputProvider::update(CameraMatrix& camera)
{
  camera.isValid = record.has_value();
  if(record)
  {
    camera.rotation = RotationMatrix(record->rotation);
    camera.translation = record->translation;
    camera.onRead();
  }
}

void K1VisionInputProvider::update(FrameInfo& frame)
{
  if(record)
    frame.time = record->timestamp;
}

void K1VisionInputProvider::update(OdometryData& odometry)
{
  if(record)
    static_cast<Pose2f&>(odometry) = record->odometry;
}

void K1VisionInputProvider::update(MotionInfo& motion)
{
  motion.executedPhase = MotionPhase::stand;
  motion.isMotionStable = false; // Foot contact is not an input to this estimator.
}

void K1VisionInputProvider::update(GameState& game)
{
  game.state = GameState::playing;
  game.playerState = GameState::active;
  game.playerNumber = Global::getSettings().playerNumber;
}

void K1VisionInputProvider::update(FallDownState& fall)
{
  fall.state = FallDownState::upright;
}

void K1VisionInputProvider::update(IMUValueState& imu)
{
  if(record)
    imu.gyroValues.mean.z() = record->bodyYawRate;
}

void K1VisionInputProvider::update(BallSpecification& ball)
{
  ball = ballSpecification;
  if(record)
    ball.radius = record->radius;
}

void K1VisionInputProvider::update(BodyContour& contour)
{
  contour.lines.clear(); // The vendor camera stream does not carry a robot silhouette.
}

void K1VisionInputProvider::update(MeasurementCovariance& measurement)
{
  measurement.transformPointWithCov = [this](const Vector2f& pixel, float z, Vector2f& position, Matrix2f& covariance)
  {
    CameraInfo info;
    CameraMatrix camera;
    update(info);
    update(camera);
    covariance = Matrix2f::Identity(); // Placeholder, not a calibrated measurement covariance.
    return camera.isValid && Transformation::imageToRobotHorizontalPlane(pixel, z, camera, info, position);
  };
}
