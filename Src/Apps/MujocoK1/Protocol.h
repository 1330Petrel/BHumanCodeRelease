#pragma once

#include "Network/RoboCupGameControlData.h"
#include "RobotParts/Joints.h"
#include "Tools/Math/CameraRotation.h"
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace MujocoK1
{
  enum class Vision { rgb, geometry, external };
  enum class Events { none, yuyv, rgb, sharedRgb };
  enum class Action { step, delayed, pipeline, observe, observeRgb };

  constexpr unsigned clockOrigin = 100001;
  constexpr unsigned motionPeriodMs = 10;
  constexpr unsigned width = 544, height = 448;
  constexpr size_t rgbBytes = width * height * 3;
  constexpr size_t yuyvBytes = width * height * 2;
  constexpr size_t jointCount = Joints::numOfJoints - 1;

  inline Joints::Joint joint(size_t index)
  {
    return static_cast<Joints::Joint>(index + (index >= Joints::waistYaw ? 1 : 0));
  }

  struct Sample
  {
    Action action = Action::step;
    unsigned step = 0;
    unsigned sourceMs = 0;
    unsigned captureMs = 0;
    bool chroma420 = false;
    unsigned gameState = 0;
    unsigned kickingTeam = 0;
    int secondsRemaining = 0;
    unsigned penalty = 0;
    bool hasImage = false;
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
    unsigned cameraTimestamp() const { return clockOrigin + captureMs; }
    bool cameraDue() const { return hasImage || ballStatus >= 0; }
    bool observationOnly() const { return action == Action::observe || action == Action::observeRgb; }
  };

  struct ObservationResult
  {
    int requestedMotion = -1;
    int lastSeenMs = -1;
    int ballStatus = 0;
    float ballX = 0.f;
    float ballY = 0.f;
    int cognitionMs = -1;
  };

  struct Result
  {
    ObservationResult observation;
    int executedPhase = -1;
    int lastKickMs = -1;
    std::array<float, jointCount> angles{};
    std::array<float, jointCount> stiffness{};
    std::array<float, jointCount> kp{};
    std::array<float, jointCount> kd{};
    std::array<float, jointCount> maxTorque{};
  };

  // Formatted unsigned extraction accepts negative input modulo 2^32.
  inline unsigned parseUnsigned(std::string_view text, unsigned maximum = std::numeric_limits<unsigned>::max())
  {
    unsigned value;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if(error != std::errc{} || end != text.data() + text.size() || value > maximum)
      throw std::runtime_error("invalid unsigned field: " + std::string(text));
    return value;
  }

  template<size_t N>
  inline void readArray(std::istream& input, std::array<float, N>& values)
  {
    for(float& value : values)
    {
      if(!(input >> value) || !std::isfinite(value))
        throw std::runtime_error("invalid STEP sensor value");
      if(!input.eof() && !std::isspace(input.peek()))
        throw std::runtime_error("missing STEP field separator");
    }
  }

  inline Sample parseHeader(const std::string& line, Vision vision, Events events)
  {
    std::istringstream header(line);
    std::string token;
    const auto number = [&](unsigned max = std::numeric_limits<unsigned>::max())
    {
      if(!(header >> token))
        throw std::runtime_error("incomplete STEP header");
      return parseUnsigned(token, max);
    };
    Sample s;
    header >> token;
    if(token == "STEP_ASYNC") s.action = Action::delayed;
    else if(token == "STEP_PIPE") s.action = Action::pipeline;
    else if(token == "OBS") s.action = Action::observe;
    else if(token == "OBS_RGB") s.action = Action::observeRgb;
    else if(token != "STEP") throw std::runtime_error("invalid STEP command");
    if(s.observationOnly() && (vision != Vision::rgb ||
       (s.action == Action::observe ? events != Events::yuyv : events != Events::rgb && events != Events::sharedRgb)))
      throw std::runtime_error("OBS does not match negotiated camera encoding");
    s.step = number();
    s.sourceMs = number(std::numeric_limits<int>::max() - clockOrigin);
    s.captureMs = s.action == Action::step ? s.sourceMs : number();
    if(s.action == Action::observeRgb)
      s.chroma420 = number(1);
    s.gameState = number(STATE_FINISHED);
    s.kickingTeam = number(255);
    if(!(header >> s.secondsRemaining) || s.secondsRemaining < -32768 || s.secondsRemaining > 32767 ||
       !std::isspace(header.peek()))
      throw std::runtime_error("invalid STEP game clock");
    s.penalty = number(PENALTY_SUBSTITUTE);
    const unsigned w = number(), h = number();
    s.hasImage = w || h;
    if(s.hasImage && (w != width || h != height))
      throw std::runtime_error("expected the calibrated K1 544x448 camera frame");
    readArray(header, s.intrinsics);
    readArray(header, s.cameraPosition);
    readArray(header, s.cameraRotation);
    readArray(header, s.ball);
    if(!(header >> s.ballStatus) || !std::isspace(header.peek()))
      throw std::runtime_error("invalid STEP ball status");
    readArray(header, s.footForce);
    readArray(header, s.acc);
    readArray(header, s.gyro);
    readArray(header, s.angle);
    readArray(header, s.angles);
    readArray(header, s.velocities);
    readArray(header, s.torques);
    if(header >> token)
      throw std::runtime_error("unexpected fields at the end of STEP");
    if((s.action != Action::step && !s.cameraDue()) || s.captureMs > s.sourceMs ||
       s.footForce[0] < 0 || s.footForce[1] < 0 || s.ballStatus < -1 || s.ballStatus > 1 ||
       (vision == Vision::rgb && s.ballStatus != -1) ||
       (vision == Vision::geometry && s.hasImage) ||
       (vision == Vision::external && s.hasImage && s.ballStatus < 0) ||
       (s.hasImage && (s.intrinsics[0] <= 0 || s.intrinsics[1] <= 0 || !CameraRotation::isValid(s.cameraRotation))))
      throw std::runtime_error("STEP fields are outside the selected observation contract");
    return s;
  }

  // The wire has one producer. Hold credit until a JOINTS receipt exposes
  // completion, even if Cognition finishes before the next command arrives.
  class Admission
  {
    unsigned nextStep = 0;
    std::optional<unsigned> lastCapture;
    bool pending = false;

  public:
    void admit(const Sample& s)
    {
      if(s.observationOnly() && (!nextStep || s.step != nextStep - 1))
        throw std::runtime_error("expected OBS against the latest committed Motion tick");
      if((!s.observationOnly() && s.step != nextStep) || s.sourceMs % motionPeriodMs || s.sourceMs / motionPeriodMs != s.step)
        throw std::runtime_error("expected consecutive steps on the 10 ms K1 source clock");
      if(s.cameraDue())
      {
        if(pending)
          throw std::runtime_error("K1 camera already has an observation in flight");
        if(lastCapture && s.captureMs <= *lastCapture)
          throw std::runtime_error("expected strictly increasing K1 camera source times");
        lastCapture = s.captureMs;
        pending = true;
      }
      if(!s.observationOnly())
        ++nextStep;
    }

    void acknowledge(int cognitionMs)
    {
      if(pending && cognitionMs == static_cast<int>(*lastCapture))
        pending = false;
    }
  };

  inline std::string reply(const Sample& sample, const Result& result)
  {
    std::ostringstream output;
    output.precision(std::numeric_limits<float>::max_digits10);
    const auto& observation = result.observation;
    output << "JOINTS " << sample.step << ' ' << sample.sourceMs << ' ' << observation.requestedMotion
           << ' ' << result.executedPhase << ' ' << observation.lastSeenMs << ' ' << result.lastKickMs
           << ' ' << observation.ballStatus << ' ' << observation.ballX << ' ' << observation.ballY << ' ' << observation.cognitionMs;
    for(const auto* values : {&result.angles, &result.stiffness, &result.kp, &result.kd, &result.maxTorque})
      for(float value : *values)
        output << ' ' << value;
    output << '\n';
    return output.str();
  }
}
