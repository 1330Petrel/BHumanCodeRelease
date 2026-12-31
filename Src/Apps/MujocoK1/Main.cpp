/** Runs the native K1 module graph against a sensor/actuator stream owned by MuJoCo. */

#include "Protocol.h"

#include "Debugging/DebugRequest.h"
#include "Framework/Configuration.h"
#include "Framework/Debug.h"
#include "Framework/Module.h"
#include "Framework/ModuleContainer.h"
#include "Framework/Settings.h"
#include "Math/Rotation.h"
#include "MathBase/Random.h"
#include "Platform/File.h"
#include "Platform/SystemCall.h"
#include "Platform/Time.h"
#include "Representations/Communication/GameControllerData.h"
#include "Representations/Configuration/BallSpecification.h"
#include "Representations/Configuration/JointCalibration.h"
#include "Representations/Configuration/MotorParameters.h"
#include "Representations/Infrastructure/CameraImage.h"
#include "Representations/Infrastructure/CameraInfo.h"
#include "Representations/Infrastructure/FrameInfo.h"
#include "Representations/Infrastructure/JoystickState.h"
#include "Representations/Infrastructure/JointRequest.h"
#include "Representations/Infrastructure/SensorData/InertialSensorData.h"
#include "Representations/Infrastructure/SensorData/JointSensorData.h"
#include "Representations/Infrastructure/SensorData/KeyStates.h"
#include "Representations/Infrastructure/SensorData/SystemSensorData.h"
#include "Representations/Modeling/BallModel.h"
#include "Representations/Modeling/RobotPose.h"
#include "Representations/MotionControl/DampingState.h"
#include "Representations/MotionControl/MotionInfo.h"
#include "Representations/MotionControl/MotionRequest.h"
#include "Representations/MotionControl/OdometryData.h"
#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"
#include "Representations/Perception/ObstaclePercepts/RobotPercept.h"
#include "Representations/Sensing/FallDownState.h"
#include "Streaming/FunctionList.h"
#include "Streaming/InStreams.h"
#include "Streaming/Global.h"
#include "Threads/Cognition.h"
#include "Threads/Motion.h"
#include "Threads/Perception.h"

#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <unistd.h>

using namespace MujocoK1;

namespace
{
  struct SettingsArgs
  {
    std::filesystem::path root;
    Vision vision = Vision::rgb;
    unsigned cameraHz = 30;
    bool touchlineBall = false;
    bool diagnostics = false;
    bool touchlineProtocol = false;
    unsigned team = 31;
    unsigned opponent = 32;
    unsigned player = 1;
    unsigned players = 5;
    std::optional<unsigned> seed;
    std::string location = "LField";
    std::vector<unsigned> activePlayers;
    std::vector<unsigned> activeOpponents;
    bool red = false;
  } options;

  struct Exchange
  {
    std::mutex mutex;
    std::condition_variable changed;
    std::shared_ptr<const Sample> sample;
    Result result;
    unsigned initialized = 0;
    bool motionComplete = false;
    bool cognitionComplete = false;

    void begin(std::shared_ptr<const Sample> next)
    {
      std::lock_guard lock(mutex);
      sample = std::move(next);
      motionComplete = cognitionComplete = false;
    }

    std::shared_ptr<const Sample> current(bool camera)
    {
      std::lock_guard lock(mutex);
      if(camera && (!motionComplete || !sample || !sample->cameraDue()))
        return {};
      return sample;
    }

    void wait(bool cognition)
    {
      std::unique_lock lock(mutex);
      const auto complete = [&]
      {
        return cognition ? cognitionComplete : motionComplete;
      };
      if(!changed.wait_for(lock, std::chrono::seconds(30), complete))
        throw std::runtime_error(cognition ? "Color/Cognition timed out" : "Motion timed out");
    }

    void setInitialized(unsigned thread)
    {
      std::lock_guard lock(mutex);
      initialized |= thread;
      changed.notify_one();
    }

    void waitUntilInitialized()
    {
      std::unique_lock lock(mutex);
      const auto allInitialized = [&] { return initialized == 7; };
      if(!changed.wait_for(lock, std::chrono::seconds(60), allInitialized))
        throw std::runtime_error("default K1 module graph did not initialize");
    }

    Result read()
    {
      std::lock_guard lock(mutex);
      return result;
    }
  } exchange;

  thread_local std::shared_ptr<const Sample> active;
  const Sample startup;

  void seedThread(unsigned offset)
  {
    static thread_local bool seeded = false;
    if(options.seed && !seeded)
    {
      Random::getGenerator().seed(*options.seed + offset);
      seeded = true;
    }
  }

  const Sample& sample()
  {
    return active ? *active : startup;
  }

  bool uprightForHeading(float roll, float pitch)
  {
    // Vertical component of the torso Z axis in the ground frame.
    return std::cos(roll) * std::cos(pitch) > std::cos(pi_4);
  }

  unsigned timestamp()
  {
    return active ? active->timestamp() : clockOrigin - 1;
  }

  template<typename T>
  const T& representation(const char* name)
  {
    return static_cast<const T&>(Blackboard::getInstance()[name]);
  }

  int sourceStamp(unsigned time)
  {
    return time >= clockOrigin ? int(time - clockOrigin) : -1;
  }
}

MODULE(MujocoK1Provider,
{,
  REQUIRES(BallSpecification),
  PROVIDES_WITHOUT_MODIFY(CameraImage),
  PROVIDES(CameraInfo),
  PROVIDES(CameraMatrix),
  PROVIDES(FrameInfo),
  PROVIDES(BallPercept),
  PROVIDES(RobotPercept),
  PROVIDES(GameControllerData),
  PROVIDES(InertialSensorData),
  PROVIDES(JointSensorData),
  PROVIDES(DampingState),
  PROVIDES(JoystickState),
  PROVIDES(KeyStates),
  PROVIDES(SystemSensorData),
});

class MujocoK1Provider : public MujocoK1ProviderBase
{
  // CameraImage is a view. Keep its bytes for the lifetime of this provider.
  std::vector<unsigned char> pixels = blankImage();

  static std::vector<unsigned char> blankImage()
  {
    std::vector<unsigned char> blank(544 * 448 * 2, 128);
    for(size_t index = 0; index < blank.size(); index += 2)
      blank[index] = 16;
    return blank;
  }

  void update(CameraImage& image) override
  {
    if(!sample().yuyv.empty())
    {
      backingFrame = active;
      image.setReference(272, 448, const_cast<unsigned char*>(backingFrame->yuyv.data()), timestamp());
    }
    else
    {
      backingFrame.reset();
      image.setReference(272, 448, pixels.data(), timestamp());
    }
  }

  std::shared_ptr<const Sample> backingFrame;

  void update(CameraInfo& camera) override
  {
    const Sample& data = sample();
    camera.width = 544;
    camera.height = 448;
    camera.frameRate = static_cast<int>(options.cameraHz);
    constexpr std::array<float, 4> startupIntrinsics{420.f, 420.f, 272.f, 224.f};
    const auto& [fx, fy, cx, cy] = data.width == 0 ? startupIntrinsics : data.intrinsics;
    camera.opticalCenter = Vector2f(cx, cy);
    camera.openingAngleWidth = 2.f * std::atan(camera.width / (fx * 2.f));
    camera.openingAngleHeight = 2.f * std::atan(camera.height / (fy * 2.f));
    camera.updateFocalLength();
  }

  void update(CameraMatrix& camera) override
  {
    const Sample& data = sample();
    camera.isValid = data.width != 0;
    if(!camera.isValid)
      return;
    camera.rotation = RotationMatrix(Eigen::Map<const Eigen::Matrix<float, 3, 3, Eigen::RowMajor>>(data.cameraRotation.data()));
    camera.translation = Eigen::Map<const Vector3f>(data.cameraPosition.data());
    camera.onRead();
  }

  void update(FrameInfo& frame) override { frame.time = timestamp(); }

  void update(BallPercept& ball) override
  {
    ball = BallPercept();
    ball.radiusOnField = theBallSpecification.radius;
    if(sample().ballStatus != 1)
      return;
    ball.status = BallPercept::seen;
    ball.positionOnField = 1000.f * Eigen::Map<const Vector2f>(sample().ball.data());
    ball.covarianceOnField = Matrix2f::Identity() * 2500.f;
  }

  void update(RobotPercept& robots) override { robots = RobotPercept(); }

  void update(GameControllerData& game) override
  {
    const Sample& data = sample();
    game.packetNumber = static_cast<uint8_t>(data.step);
    game.timeLastPacketReceived = timestamp();
    game.isTrueData = true;
    game.playersPerTeam = static_cast<uint8_t>(options.players);
    game.competitionType = options.location == "MField" ? COMPETITION_TYPE_MIDDLE :
                           options.location == "SField" ? COMPETITION_TYPE_SMALL : COMPETITION_TYPE_LARGE;
    game.gamePhase = GAME_PHASE_NORMAL;
    game.state = static_cast<uint8_t>(data.gameState);
    game.setPlay = SET_PLAY_NONE;
    game.firstHalf = true;
    game.kickingTeam = data.kickingTeam ? static_cast<uint8_t>(data.kickingTeam) : KICKING_TEAM_NONE;
    game.secsRemaining = static_cast<int16_t>(data.secondsRemaining);
    game.teams[0].teamNumber = static_cast<uint8_t>(options.team);
    game.teams[1].teamNumber = static_cast<uint8_t>(options.opponent);
    game.teams[0].fieldPlayerColor = game.teams[0].goalkeeperColor = options.red ? TEAM_RED : TEAM_BLUE;
    game.teams[1].fieldPlayerColor = game.teams[1].goalkeeperColor = options.red ? TEAM_BLUE : TEAM_RED;
    game.teams[0].messageBudget = game.teams[1].messageBudget = 1200;
    const auto setRoster = [](RoboCup::TeamInfo& team, const std::vector<unsigned>& roster)
    {
      // GameState reads every official slot. Unused slots would become agents after its message timeout.
      for(auto& player : team.players)
        player.penalty = PENALTY_SUBSTITUTE;
      for(unsigned number : roster)
        team.players[number - 1].penalty = PENALTY_NONE;
      team.goalkeeper = std::find(roster.begin(), roster.end(), 1) != roster.end() ? 1 : 0;
    };
    setRoster(game.teams[0], options.activePlayers);
    setRoster(game.teams[1], options.activeOpponents);
    game.teams[0].players[options.player - 1].penalty = static_cast<uint8_t>(data.penalty);
  }

  void update(InertialSensorData& imu) override
  {
    const Sample& data = sample();
    for(int axis = 0; axis < 3; ++axis)
    {
      imu.acc[axis] = data.acc[axis];
      imu.gyro[axis] = data.gyro[axis];
      imu.angle[axis] = data.angle[axis];
    }
  }

  void update(JointSensorData& sensors) override
  {
    const Sample& data = sample();
    for(size_t i = 0; i < jointCount; ++i)
    {
      const auto id = joint(i);
      sensors.angles[id] = data.angles[i];
      sensors.velocity[id] = data.velocities[i];
      sensors.torque[id] = data.torques[i];
    }
    sensors.timestamp = timestamp();
  }

  void update(DampingState& damping) override { damping.isDamping = false; }
  void update(JoystickState& joystick) override { joystick = JoystickState(); }
  void update(KeyStates& keys) override { keys = KeyStates(); }
  void update(SystemSensorData& system) override { system = SystemSensorData(); }
};

MAKE_MODULE(MujocoK1Provider);

class MujocoK1Motion : public Motion
{
  std::optional<Quaternionf> previousOrientation;
  float heading = 0.f;
  bool trackingTilt = false;
  unsigned lastTimestamp = 0;
  bool completed = false;
  bool initialized = false;

  bool beforeFrame() override
  {
    // beforeFrame precedes module construction and execution on this thread.
    seedThread(0);
    active = exchange.current(false);
    if(active && active->timestamp() != lastTimestamp)
      return true;
    active.reset();
    return false;
  }

  void beforeModules() override
  {
    Motion::beforeModules();
    if(!active)
      return;

    const auto& [roll, pitch, yaw] = active->angle;
    const Quaternionf orientation = Rotation::Euler::fromAngles(roll, pitch, yaw);
    // Use the previous completed frame's state. Crossing the tilt threshold
    // briefly while still picked up is not a recovery.
    if(!uprightForHeading(roll, pitch))
      trackingTilt = true;
    else if(representation<FallDownState>("FallDownState").state == FallDownState::upright)
      trackingTilt = false;

    if(!trackingTilt || !previousOrientation)
      heading = yaw;
    else
    {
      // Near vertical pitch, roll and yaw can change together by large
      // angles with almost no physical rotation, even before fall detection.
      // Use the twist of the relative rotation about the ground Z axis.
      Quaternionf turn;
      Rotation::splitOffZRotation((orientation * previousOrientation->conjugate()).normalized(), turn);
      heading = Angle::normalize(heading + Rotation::Euler::getZAngle(turn));
    }
    previousOrientation = orientation;

    // The preview subtracts this offset from its own Euler decomposition.
    // Preserve its normal upright path, translation and fall-state handling.
    const float offset = Angle::normalize(Rotation::Euler::getZAngle(orientation) - heading);
    auto& preview = static_cast<OdometryDataPreview&>(Blackboard::getInstance()["OdometryDataPreview"]);
    preview.rotationOffsetAtStart = trackingTilt || std::abs(offset) > pi_2 ? offset : 0.f;
  }

  void afterModules() override
  {
    if(!initialized)
    {
      exchange.setInitialized(1);
      initialized = true;
    }
    if(!active)
      return;
    if(options.diagnostics)
    {
      const auto& ball = representation<BallSpecification>("BallSpecification");
      const auto& imu = representation<InertialSensorData>("InertialSensorData");
      const auto& odometry = representation<OdometryData>("OdometryData");
      const auto& fall = representation<FallDownState>("FallDownState");
      const auto& preview = representation<OdometryDataPreview>("OdometryDataPreview");
      std::fprintf(stderr, "K1 Motion step=%u time=%u yaw=%g odometry=%g radius=%g mass=%g roll=%g pitch=%g fall=%d offset=%g\n",
                   active->step, representation<FrameInfo>("FrameInfo").time, float(imu.angle.z()),
                   float(odometry.rotation), ball.radius, ball.mass, float(imu.angle.x()), float(imu.angle.y()),
                   int(fall.state), float(preview.rotationOffsetAtStart));
    }
    const auto& request = representation<JointRequest>("JointRequest");
    const auto& motors = representation<MotorParameters>("MotorParameters");
    const auto& calibration = representation<JointCalibration>("JointCalibration");
    const auto& motion = representation<MotionInfo>("MotionInfo");
    std::lock_guard lock(exchange.mutex);
    Result& result = exchange.result;
    for(size_t i = 0; i < jointCount; ++i)
    {
      const auto id = joint(i);
      const auto& param = motors.controlParameters[request.jointStiffnessMapping][id];
      const bool targetAvailable = request.angles[id] != JointAngles::off && request.angles[id] != JointAngles::ignore;
      const float stiffness = targetAvailable ? std::clamp(request.stiffnessData.stiffnesses[id] / 100.f, 0.f, 1.f) : 0.f;
      result.angles[i] = targetAvailable ? float(request.angles[id] + calibration.offsets[id]) : active->angles[i];
      result.stiffness[i] = stiffness;
      result.kp[i] = stiffness * param.p;
      result.kd[i] = stiffness * param.d;
      result.maxTorque[i] = param.maxTorque;
    }
    result.executedPhase = int(motion.executedPhase);
    result.lastKickMs = sourceStamp(motion.lastKickTimestamp);
    lastTimestamp = active->timestamp();
    completed = true;
  }

  bool afterFrame() override
  {
    if(completed)
    {
      // Inter-thread packets have been sent when ModuleContainer reaches this hook.
      std::lock_guard lock(exchange.mutex);
      exchange.motionComplete = true;
      completed = false;
      exchange.changed.notify_one();
    }
    active.reset();
    return true;
  }
};

class MujocoK1Color : public Perception
{
  unsigned lastTimestamp = 0;
  bool initialized = false;

  bool beforeFrame() override
  {
    seedThread(1);
    active = exchange.current(true);
    if(active && active->timestamp() != lastTimestamp)
      return true;
    active.reset();
    return false;
  }

  void afterModules() override
  {
    if(!initialized)
    {
      exchange.setInitialized(2);
      initialized = true;
    }
    if(!active)
      return;
    const auto& percept = representation<BallPercept>("BallPercept");
    if(options.diagnostics)
    {
      const auto& ball = representation<BallSpecification>("BallSpecification");
      const auto& camera = representation<CameraInfo>("CameraInfo");
      std::fprintf(stderr, "K1 Color step=%u hz=%d radius=%g mass=%g perceptRadius=%g\n",
                   active->step, camera.frameRate, ball.radius, ball.mass, percept.radiusOnField);
    }
    std::lock_guard lock(exchange.mutex);
    exchange.result.ballStatus = int(percept.status);
    exchange.result.ballX = percept.positionOnField.x() * 0.001f;
    exchange.result.ballY = percept.positionOnField.y() * 0.001f;
    lastTimestamp = active->timestamp();
  }

  bool afterFrame() override
  {
    active.reset();
    return true;
  }
};

class MujocoK1Cognition : public Cognition
{
  bool completed = false;
  bool initialized = false;

  bool beforeFrame() override
  {
    seedThread(2);
    active = exchange.current(true);
    if(active && Cognition::beforeFrame())
      return true;
    active.reset();
    return false;
  }

  void beforeModules() override
  {
    Cognition::beforeModules();
    // Activate the player on startup just as the native SimRobot scene does.
    if(!initialized)
      Global::getDebugRequestTable().addRequest(DebugRequest("module:GameStateProvider:active"));
  }

  void afterModules() override
  {
    Cognition::afterModules();
    if(!initialized)
    {
      exchange.setInitialized(4);
      initialized = true;
    }
    if(!active)
      return;
    const auto& frame = representation<FrameInfo>("FrameInfo");
    if(frame.time != active->timestamp())
      return;
    if(options.diagnostics)
    {
      const auto& spec = representation<BallSpecification>("BallSpecification");
      const auto& pose = representation<RobotPose>("RobotPose");
      const auto& game = representation<GameControllerData>("GameControllerData");
      std::fprintf(stderr, "K1 Cognition step=%u poseX=%g poseY=%g poseYaw=%g competition=%u radius=%g mass=%g\n",
                   active->step, pose.translation.x(), pose.translation.y(), float(pose.rotation),
                   unsigned(game.competitionType), spec.radius, spec.mass);
    }
    const auto& request = representation<MotionRequest>("MotionRequest");
    const auto& ball = representation<BallModel>("BallModel");
    std::lock_guard lock(exchange.mutex);
    exchange.result.requestedMotion = int(request.motion);
    exchange.result.lastSeenMs = sourceStamp(ball.timeWhenLastSeen);
    exchange.result.cognitionMs = sourceStamp(frame.time);
    completed = true;
  }

  bool afterFrame() override
  {
    if(completed)
    {
      std::lock_guard lock(exchange.mutex);
      exchange.cognitionComplete = true;
      completed = false;
      exchange.changed.notify_one();
    }
    active.reset();
    return true;
  }
};

REGISTER_EXECUTION_UNIT(MujocoK1Motion)
REGISTER_EXECUTION_UNIT(MujocoK1Color)
REGISTER_EXECUTION_UNIT(MujocoK1Cognition)

namespace
{
  class HeadlessDebug : public Debug
  {
    DebugReceiver<MessageQueue> sink;

  public:
    HeadlessDebug(const Settings& settings, const Configuration& config) : Debug(settings, "MujocoK1", config), sink(this, "Debug", MAX_PACKAGE_RECEIVE_SIZE)
    {
      debugSender->setReceiver(sink);
    }

  protected:
    bool main() override
    {
      const bool wait = Debug::main();
      sink.receivePacket();
      sink.clear();
      return wait;
    }
  };

  void replaceProvider(Configuration::Thread& thread, const std::string& representation, const char* provider = "MujocoK1Provider")
  {
    const auto item = std::find_if(thread.representationProviders.begin(), thread.representationProviders.end(),
                                   [&](const auto& entry)
    { return entry.representation == representation; });
    if(item == thread.representationProviders.end())
      throw std::runtime_error("K1 graph is missing " + thread.name + "/" + representation);
    item->provider = provider;
  }

  Configuration loadConfig(const std::filesystem::path& root)
  {
    InMapFile file((root / "Config/Scenarios/Default/K1/threads.cfg").string());
    if(!file.exists())
      throw std::runtime_error("expected the default K1 threads.cfg under --root");
    Configuration config;
    file >> config;
    std::erase_if(config.threads, [](const auto& thread)
    { return thread.name == "Audio"; });
    if(config.threads.size() != 3)
      throw std::runtime_error("expected Color, Cognition and Motion on the K1 graph");
    config.defaultRepresentations.emplace_back("Whistle");
    for(auto& thread : config.threads)
    {
      thread.priority = 0;
      if(thread.name == "Motion")
      {
        thread.executionUnit = "MujocoK1Motion";
        for(const char* rep : {"FrameInfo", "JointSensorData", "InertialSensorData", "DampingState", "JoystickState", "KeyStates", "SystemSensorData"})
          replaceProvider(thread, rep);
      }
      else if(thread.name == "Color")
      {
        thread.executionUnit = "MujocoK1Color";
        for(const char* rep : {"CameraImage", "CameraInfo", "CameraMatrix", "FrameInfo"})
          replaceProvider(thread, rep);
        replaceProvider(thread, "CameraIntrinsics", "ConfigurationDataProvider");
        if(options.vision != Vision::rgb)
          replaceProvider(thread, "BallPercept");
        if(options.vision == Vision::geometry)
          replaceProvider(thread, "RobotPercept");
      }
      else if(thread.name == "Cognition")
      {
        thread.executionUnit = "MujocoK1Cognition";
        replaceProvider(thread, "GameControllerData");
      }
      else
        throw std::runtime_error("unsupported K1 thread " + thread.name);
    }
    return config;
  }

  class NativeRobot
  {
    HeadlessDebug debug;
    std::vector<std::unique_ptr<ModuleContainer>> threads;

  public:
    NativeRobot(const Settings& settings, const Configuration& config) : debug(settings, config)
    {
      for(size_t index = 0; index < config.threads.size(); ++index)
        threads.push_back(std::make_unique<ModuleContainer>(settings, "MujocoK1", config, index, nullptr));
      for(size_t index = 0; index < threads.size(); ++index)
      {
        for(const auto& sender : threads)
          if(sender != threads[index])
            threads[index]->connectWithSender(sender.get(), config);
        threads[index]->connectWithDebug(&debug, config.threads[index]);
      }
      debug.start();
      for(const auto& thread : threads)
        thread->start();
    }

    ~NativeRobot()
    {
      debug.announceStop();
      for(const auto& thread : threads)
        thread->announceStop();
      debug.stop();
      for(const auto& thread : threads)
        thread->stop();
    }

    void trigger(const char* name)
    {
      const auto target = std::find_if(threads.begin(), threads.end(), [&](const auto& thread)
      { return static_cast<const ThreadFrame&>(*thread).getName() == name; });
      if(target == threads.end())
        throw std::runtime_error(std::string("missing K1 thread: ") + name);
      (*target)->trigger();
    }
  };

  unsigned parseNumber(const std::string& value, unsigned maximum = 255)
  {
    unsigned number = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if(parsed.ec != std::errc() || parsed.ptr != end || number > maximum)
      throw std::runtime_error("invalid unsigned option value: " + value);
    return number;
  }

  void parseArgs(int argc, char** argv)
  {
    if(argc % 2 != 1)
      throw std::runtime_error("expected a value for each option");
    for(int index = 1; index < argc; index += 2)
    {
      const std::string option = argv[index];
      const std::string value = argv[index + 1];
      if(option == "--root")
        options.root = std::filesystem::absolute(value);
      else if(option == "--vision" && value == "rgb")
        options.vision = Vision::rgb;
      else if(option == "--vision" && value == "geometry")
        options.vision = Vision::geometry;
      else if(option == "--vision" && value == "external")
        options.vision = Vision::external;
      else if(option == "--camera-hz")
      {
        options.cameraHz = parseNumber(value);
        if(!options.cameraHz || options.cameraHz > 1000 / motionStepMs)
          throw std::runtime_error("--camera-hz must be in the range 1..100");
      }
      else if(option == "--ball-profile")
      {
        if(value != "default" && value != "touchline")
          throw std::runtime_error("expected --ball-profile default or touchline");
        options.touchlineBall = value == "touchline";
      }
      else if(option == "--protocol" && value == "touchline-v1")
        options.touchlineProtocol = true;
      else if(option == "--diagnostics" && (value == "on" || value == "off"))
        options.diagnostics = value == "on";
      else if(option == "--team")
        options.team = parseNumber(value);
      else if(option == "--opponent-team")
        options.opponent = parseNumber(value);
      else if(option == "--player")
        options.player = parseNumber(value);
      else if(option == "--players")
        options.players = parseNumber(value);
      else if(option == "--seed")
        options.seed = parseNumber(value, std::numeric_limits<unsigned>::max());
      else if(option == "--location")
        options.location = value;
      else if(option == "--active-players" || option == "--opponent-active-players")
      {
        auto& players = option == "--active-players" ? options.activePlayers : options.activeOpponents;
        if(option == "--active-players" && value.empty())
          throw std::runtime_error("--active-players cannot be empty");
        players.clear();
        if(value.ends_with(','))
          throw std::runtime_error("trailing comma in " + option);
        std::istringstream roster(value);
        for(std::string number; std::getline(roster, number, ',');)
        {
          const unsigned player = parseNumber(number);
          if(std::find(players.begin(), players.end(), player) != players.end())
            throw std::runtime_error("duplicate player in " + option);
          players.push_back(player);
        }
      }
      else if(option == "--side" && (value == "blue" || value == "red"))
        options.red = value == "red";
      else
        throw std::runtime_error("unknown option or value: " + option + ' ' + value);
    }
    if(options.root.empty() || !options.team || options.team > 255 || !options.opponent ||
       options.opponent > 255 || options.team == options.opponent ||
       !options.player || options.player > options.players || options.players > MAX_NUM_PLAYERS)
      throw std::runtime_error("expected --root, distinct team IDs and a player on the K1 roster");
    if(options.activePlayers.empty())
      options.activePlayers.push_back(options.player);
    const auto outsideRoster = [](unsigned number) { return !number || number > options.players; };
    if(std::any_of(options.activePlayers.begin(), options.activePlayers.end(), outsideRoster) ||
       std::any_of(options.activeOpponents.begin(), options.activeOpponents.end(), outsideRoster) ||
       std::find(options.activePlayers.begin(), options.activePlayers.end(), options.player) == options.activePlayers.end())
      throw std::runtime_error("active players must belong to the K1 roster and contain --player");
    if(options.location.empty() || options.location == "." || options.location == ".." ||
       std::filesystem::path(options.location).has_parent_path() ||
       !std::filesystem::is_directory(options.root / "Config/Locations" / options.location))
      throw std::runtime_error("unknown B-Human location: " + options.location);
  }
}

SystemCall::Mode SystemCall::getMode()
{
  return SystemCall::simulatedRobot;
}

int main(int argc, char** argv)
{
  try
  {
    parseArgs(argc, argv);
    // Each simulated player runs a separate process. Keep the per-player pool small by default.
    if(setenv("BH_ONNX_THREADS", "1", 0) != 0)
      throw std::runtime_error("could not configure the ONNX thread pool");
    // Libraries also write to stdout. Reserve the inherited stream for replies.
    std::unique_ptr<std::FILE, decltype(&std::fclose)> wire(fdopen(dup(STDOUT_FILENO), "w"), &std::fclose);
    if(!wire || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
      throw std::runtime_error("could not isolate the joint protocol output");
    std::filesystem::current_path(options.root);
    FunctionList::execute();
    const Configuration config = loadConfig(options.root);
    Settings settings("SimulatedK1", motionStepMs / 1000.f, Settings::k1, options.team,
                      options.red ? Settings::red : Settings::blue,
                      options.red ? Settings::red : Settings::blue,
                      options.player, options.location, "Default", 0);
    if(options.touchlineBall)
    {
      // Search the simulation profile before location defaults. All native
      // threads, including Color and Cognition, must use the same ball.
      const auto profile = options.root / "Config/Scenarios/MujocoK1Touchline/K1";
      if(!std::filesystem::is_regular_file(profile / "ballSpecification.cfg"))
        throw std::runtime_error("missing Touchline ball specification");
      settings.searchPath.insert(settings.searchPath.begin(), profile.string() + "/");
    }
    File::setSearchPath(settings.searchPath);
    Time::initialize();
    Time::setSimulatedTime(true);
    Time::addSimulatedTime(int(clockOrigin) - int(Time::getCurrentSystemTime()));
    {
      NativeRobot robot(settings, config);
      File::clearSearchPath();
      exchange.waitUntilInitialized();
      const char* ready = options.touchlineProtocol ? "READY touchline-v1\n" : "READY\n";
      if(std::fputs(ready, wire.get()) < 0 || std::fflush(wire.get()) != 0)
        throw std::runtime_error("could not publish native readiness");
      unsigned previousStep = 0;
      unsigned previousSourceMs = 0;
      bool started = false;
      double initialYaw = 0.;
      while(true)
      {
        auto next = std::make_shared<Sample>();
        if(!readSample(std::cin, *next, options.vision))
          break;
        if(started && (next->step != previousStep + 1 || next->sourceMs != previousSourceMs + motionStepMs))
          throw std::runtime_error("expected consecutive steps on the 10 ms K1 source clock");
        // Startup runs the graph with zero IMU yaw before READY. Make the first
        // real STEP that same heading, even if the client sends world ZYX angles.
        auto& [roll, pitch, yaw] = next->angle;
        // An oblique recovery can end on the other ZYX branch. Once upright
        // (torso Z within 45 degrees of vertical) the horizontal projection of
        // the forward axis is well conditioned again. Canonicalize before
        // anchoring, including when the first packet is already on that branch.
        if(std::cos(pitch) < 0.f && uprightForHeading(roll, pitch))
        {
          roll = Angle::normalize(roll + pi);
          pitch = Angle::normalize(pi - pitch);
          yaw = Angle::normalize(yaw + pi);
        }
        if(!started)
          initialYaw = yaw;
        yaw = static_cast<float>(std::remainder(yaw - initialYaw, pi2));
        started = true;
        previousStep = next->step;
        Time::addSimulatedTime(int(next->sourceMs) - int(previousSourceMs));
        previousSourceMs = next->sourceMs;
        exchange.begin(next);
        robot.trigger("Motion");
        exchange.wait(false);
        if(next->cameraDue())
        {
          robot.trigger("Color");
          exchange.wait(true);
        }
        const auto line = reply(*next, exchange.read());
        if(std::fputs(line.c_str(), wire.get()) < 0 || std::fflush(wire.get()) != 0)
          throw std::runtime_error("could not publish joint request");
      }
    }
    Time::deinitialize();
  }
  catch(const std::exception& error)
  {
    std::cerr << "MujocoK1: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
