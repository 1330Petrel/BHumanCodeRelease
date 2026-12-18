#pragma once

#include "Network/RoboCupGameControlData.h"
#include "RobotParts/Joints.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace MujocoK1
{
  enum class Vision
  {
    rgb,
    geometry,
    external
  };
  constexpr unsigned clockOrigin = 100001;
  constexpr unsigned motionStepMs = 10;
  constexpr size_t jointCount = Joints::numOfJoints - 1;

  inline Joints::Joint joint(size_t index)
  {
    return static_cast<Joints::Joint>(index + (index >= Joints::waistYaw ? 1 : 0));
  }

  struct Sample
  {
    unsigned step = 0;
    unsigned sourceMs = 0;
    unsigned gameState = 0;
    unsigned kickingTeam = 0;
    int secondsRemaining = 0;
    unsigned penalty = 0;
    int width = 0;
    int height = 0;
    std::array<float, 4> intrinsics{};
    std::array<float, 3> cameraPosition{};
    std::array<float, 9> cameraRotation{};
    std::array<float, 2> ball{};
    int ballStatus = -1;
    std::array<float, 2> footForce{};
    std::array<float, 3> acc{0.f, 0.f, 9.81f};
    std::array<float, 3> gyro{};
    std::array<float, 3> angle{};
    std::array<float, jointCount> angles{};
    std::array<float, jointCount> velocities{};
    std::array<float, jointCount> torques{};
    std::vector<unsigned char> yuyv;

    unsigned timestamp() const { return clockOrigin + sourceMs; }
    bool cameraDue() const { return width != 0 || ballStatus >= 0; }
  };

  struct Result
  {
    int requestedMotion = -1;
    int executedPhase = -1;
    int lastSeenMs = -1;
    int lastKickMs = -1;
    int ballStatus = 0;
    float ballX = 0.f;
    float ballY = 0.f;
    int cognitionMs = -1;
    std::array<float, jointCount> angles{};
    std::array<float, jointCount> stiffness{};
    std::array<float, jointCount> kp{};
    std::array<float, jointCount> kd{};
    std::array<float, jointCount> maxTorque{};
  };

  template<size_t N>
  inline bool readArray(std::istream& input, std::array<float, N>& values)
  {
    return std::all_of(values.begin(), values.end(), [&](float& value)
    { return bool(input >> value) && std::isfinite(value); });
  }

  inline bool readSample(std::istream& input, Sample& sample, Vision vision)
  {
    // The ASCII header identifies one physical step. Only a captured camera frame has a binary payload.
    std::string line;
    if(!std::getline(input, line))
      return false;

    if(input.eof())
      throw std::runtime_error("incomplete STEP header");

    std::istringstream header(line);
    std::string action;
    if(!(header >> action >> sample.step >> sample.sourceMs >> sample.gameState >> sample.kickingTeam >> sample.secondsRemaining >> sample.penalty >> sample.width >> sample.height) ||
       action != "STEP" ||
       !readArray(header, sample.intrinsics) || !readArray(header, sample.cameraPosition) ||
       !readArray(header, sample.cameraRotation) || !readArray(header, sample.ball) ||
       !(header >> sample.ballStatus) || !readArray(header, sample.footForce) ||
       !readArray(header, sample.acc) || !readArray(header, sample.gyro) || !readArray(header, sample.angle) ||
       !readArray(header, sample.angles) || !readArray(header, sample.velocities) || !readArray(header, sample.torques))
      throw std::runtime_error("invalid STEP fields");
    header >> std::ws;
    if(!header.eof())
      throw std::runtime_error("unexpected fields at the end of STEP");

    if(sample.sourceMs > unsigned(std::numeric_limits<int>::max()) - clockOrigin ||
       sample.gameState > STATE_FINISHED || sample.kickingTeam > 255 || sample.penalty > PENALTY_SUBSTITUTE ||
       sample.secondsRemaining < std::numeric_limits<int16_t>::min() ||
       sample.secondsRemaining > std::numeric_limits<int16_t>::max() ||
       sample.footForce[0] < 0.f || sample.footForce[1] < 0.f ||
       sample.ballStatus < -1 || sample.ballStatus > 1 ||
       (vision == Vision::rgb && sample.ballStatus != -1) ||
       (vision == Vision::geometry && sample.width != 0) ||
       (vision == Vision::external && sample.width != 0 && sample.ballStatus < 0))
      throw std::runtime_error("STEP fields are outside the selected observation contract");

    if(sample.width == 0 && sample.height == 0)
      return true;

    if(sample.width != 544 || sample.height != 448 ||
       sample.intrinsics[0] <= 0.f || sample.intrinsics[1] <= 0.f)
      throw std::runtime_error("expected the calibrated K1 544x448 camera frame");

    sample.yuyv.resize(size_t(sample.width) * size_t(sample.height) * 2);
    if(!input.read(reinterpret_cast<char*>(sample.yuyv.data()), std::streamsize(sample.yuyv.size())))
      throw std::runtime_error("incomplete STEP image");
    return true;
  }

  inline std::string reply(const Sample& sample, const Result& result)
  {
    std::ostringstream output;
    output.precision(std::numeric_limits<float>::max_digits10);
    output << "JOINTS " << sample.step << ' ' << sample.sourceMs << ' ' << result.requestedMotion
           << ' ' << result.executedPhase << ' ' << result.lastSeenMs << ' ' << result.lastKickMs
           << ' ' << result.ballStatus << ' ' << result.ballX << ' ' << result.ballY << ' ' << result.cognitionMs;
    for(const auto* values : {&result.angles, &result.stiffness, &result.kp, &result.kd, &result.maxTorque})
      for(float value : *values)
        output << ' ' << value;
    output << '\n';
    return output.str();
  }
}
