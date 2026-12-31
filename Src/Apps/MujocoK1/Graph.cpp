/** Runs the native K1 module graph against a sensor/actuator stream owned by MuJoCo. */

#include "Graph.h"
#include "Heading.h"
#include "Transport.h"
#include "Modules/Perception/MultiPerceptors/PerceptorDiagnostics.h"
#include "Representations/Sensing/SensorDataHistory.h"

#include "Debugging/DebugRequest.h"
#include "Framework/Configuration.h"
#include "Framework/Debug.h"
#include "Framework/Module.h"
#include "Framework/ModuleContainer.h"
#include "Framework/Settings.h"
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
#include "Representations/MotionControl/DampingState.h"
#include "Representations/MotionControl/MotionInfo.h"
#include "Representations/MotionControl/MotionRequest.h"
#include "Representations/MotionControl/OdometryData.h"
#include "Representations/Sensing/FallDownState.h"
#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"
#include "Representations/Perception/ObstaclePercepts/RobotPercept.h"
#include "Streaming/FunctionList.h"
#include "Streaming/InStreams.h"
#include "Streaming/Global.h"
#include "Threads/Cognition.h"
#include "Threads/Motion.h"
#include "Threads/Perception.h"

#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <mutex>

using namespace MujocoK1;

namespace
{
  SettingsArgs options;

  struct MotionSample
  {
    int sourceMs = -1;
    bool inWindow = false;
  };

  struct CameraTiming
  {
    uint64_t received = 0;
    uint64_t admitted = 0;
    uint64_t colorModulesDone = 0;
    MotionSample color, cognition;
  };

  struct Exchange
  {
    std::mutex mutex;
    std::condition_variable changed;
    std::shared_ptr<const Sample> motionSample;
    std::shared_ptr<const Sample> cameraSample;
    Result result;
    ObservationResult pendingObservation;
    CameraTiming cameraTiming;
    unsigned initialized = 0;
    bool motionComplete = false;

    void begin(std::shared_ptr<const Sample> next)
    {
      std::lock_guard lock(mutex);
      motionSample = std::move(next);
      motionComplete = false;
    }

    void admitCamera(std::shared_ptr<const Sample> next, uint64_t received)
    {
      std::lock_guard lock(mutex);
      if(cameraSample)
        throw std::runtime_error("K1 camera already has an observation in flight");
      cameraSample = std::move(next);
      pendingObservation = ObservationResult();
      if(options.traceTiming)
        cameraTiming = CameraTiming{received, timingNs(), 0, {}, {}};
    }

    std::shared_ptr<const Sample> current(bool camera)
    {
      std::lock_guard lock(mutex);
      return camera ? cameraSample : motionSample;
    }

    void wait(bool cognition)
    {
      std::unique_lock lock(mutex);
      const auto complete = [&]
      {
        return cognition ? !cameraSample : motionComplete;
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
  thread_local unsigned activeTimestamp = clockOrigin - 1;
  const Sample startup;

  // Snapshot admission before draining packets. Work admitted during a drain
  // has its own trigger and must see the packets published before that trigger.
  class K1Container : public ModuleContainer
  {
    const bool camera;

  public:
    K1Container(const Settings& settings, const Configuration& config, size_t index) :
      ModuleContainer(settings, "MujocoK1", config, index, nullptr),
      camera(config.threads[index].name != "Motion")
    {}

    bool main() override
    {
      active = exchange.current(camera);
      if(active)
        activeTimestamp = camera ? active->cameraTimestamp() : active->timestamp();
      return ModuleContainer::main();
    }
  };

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

  unsigned timestamp()
  {
    return active ? activeTimestamp : clockOrigin - 1;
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

  void checkPerceptor()
  {
    if(PerceptorDiagnostics::failed())
      throw std::runtime_error("perceptor diagnostics failed");
  }

  MotionSample motionAt(unsigned exposure)
  {
    const auto& board = Blackboard::getInstance();
    if(!board.exists("SensorDataHistory") || !board.exists("JointAngles"))
      return {};
    const auto& history = representation<SensorDataHistory>("SensorDataHistory").sensorData;
    if(history.empty())
      return {};
    // Observe the tick delivered by MotionProvider, independently of its selection rule.
    const auto& joints = representation<JointAngles>("JointAngles");
    return {sourceStamp(joints.timestamp), history.front().timestamp <= exposure && exposure <= history.back().timestamp};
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
    std::vector<unsigned char> blank(yuyvBytes, 128);
    for(size_t index = 0; index < blank.size(); index += 2)
      blank[index] = 16;
    return blank;
  }

  void update(CameraImage& image) override
  {
    if(!sample().yuyv.empty())
    {
      backingFrame = active;
      image.setReference(width / 2, height, const_cast<unsigned char*>(backingFrame->yuyv.data()), timestamp());
    }
    else
    {
      backingFrame.reset();
      image.setReference(width / 2, height, pixels.data(), timestamp());
    }
  }

  std::shared_ptr<const Sample> backingFrame;

  void update(CameraInfo& camera) override
  {
    const Sample& data = sample();
    camera.width = width;
    camera.height = height;
    camera.frameRate = static_cast<int>(options.cameraHz);
    constexpr std::array<float, 4> startupIntrinsics{420.f, 420.f, 272.f, 224.f};
    const auto& [fx, fy, cx, cy] = !data.hasImage ? startupIntrinsics : data.intrinsics;
    camera.opticalCenter = Vector2f(cx, cy);
    camera.openingAngleWidth = 2.f * std::atan(camera.width / (fx * 2.f));
    camera.openingAngleHeight = 2.f * std::atan(camera.height / (fy * 2.f));
    camera.updateFocalLength();
  }

  void update(CameraMatrix& camera) override
  {
    const Sample& data = sample();
    if(!data.hasImage)
    {
      // A marker-only observation has no camera pose or visibility evidence.
      camera = CameraMatrix();
      return;
    }
    camera.isValid = true;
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
  unsigned lastTimestamp = 0;
  unsigned tracedRequestTimestamp = 0;
  Heading heading;
  bool completed = false;
  bool initialized = false;

  bool beforeFrame() override
  {
    // beforeFrame precedes module construction and execution on this thread.
    seedThread(0);
    if(active && timestamp() != lastTimestamp)
    {
      if(options.traceTiming)
      {
        // The module container has already imported the Cognition MotionRequest.
        const auto& request = representation<MotionRequest>("MotionRequest");
        const unsigned frame = request.ballEstimateTimestamp;
        if(frame >= clockOrigin && frame > tracedRequestTimestamp)
        {
          tracedRequestTimestamp = frame;
          std::fprintf(stderr, "MujocoK1 timing {\"stage\":\"first_motion\",\"step\":%u,\"source_ms\":%u,"
                               "\"capture_ms\":%u,\"monotonic_ns\":%" PRIu64 "}\n",
                       active->step, active->sourceMs, frame - clockOrigin, timingNs());
        }
      }
      return true;
    }
    active.reset();
    return false;
  }

  void beforeModules() override
  {
    Motion::beforeModules();
    if(!active)
      return;
    const bool upright = representation<FallDownState>("FallDownState").state == FallDownState::upright;
    auto& preview = static_cast<OdometryDataPreview&>(Blackboard::getInstance()["OdometryDataPreview"]);
    preview.rotationOffsetAtStart = heading.previewOffset(active->angle, upright);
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
      const auto& odometry = representation<OdometryData>("OdometryData");
      std::fprintf(stderr, "MujocoK1 diagnostic {\"stage\":\"motion\",\"step\":%u,\"odometry\":%.9g,"
                           "\"radius_mm\":%g,\"mass_kg\":%g}\n",
                   active->step, float(odometry.rotation), ball.radius, ball.mass);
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
    lastTimestamp = timestamp();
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
    if(active && timestamp() != lastTimestamp)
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
      std::fprintf(stderr, "MujocoK1 diagnostic {\"stage\":\"color\",\"step\":%u,\"camera_hz\":%d,"
                           "\"radius_mm\":%g,\"percept_radius_mm\":%g}\n",
                   active->step, int(representation<CameraInfo>("CameraInfo").frameRate),
                   representation<BallSpecification>("BallSpecification").radius, percept.radiusOnField);
    std::lock_guard lock(exchange.mutex);
    exchange.pendingObservation.ballStatus = int(percept.status);
    exchange.pendingObservation.ballX = percept.positionOnField.x() * 0.001f;
    exchange.pendingObservation.ballY = percept.positionOnField.y() * 0.001f;
    if(options.traceTiming)
    {
      exchange.cameraTiming.colorModulesDone = timingNs();
      exchange.cameraTiming.color = motionAt(timestamp());
    }
    lastTimestamp = timestamp();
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
  uint64_t startedNs = 0;

  bool beforeFrame() override
  {
    seedThread(2);
    if(active && Cognition::beforeFrame())
    {
      if(options.traceTiming)
        startedNs = timingNs();
      return true;
    }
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
    if(frame.time != timestamp())
      return;
    const auto& request = representation<MotionRequest>("MotionRequest");
    const auto& ball = representation<BallModel>("BallModel");
    if(options.diagnostics)
      std::fprintf(stderr, "MujocoK1 diagnostic {\"stage\":\"cognition\",\"step\":%u,\"radius_mm\":%g,\"competition\":%u}\n",
                   active->step, representation<BallSpecification>("BallSpecification").radius,
                   unsigned(representation<GameControllerData>("GameControllerData").competitionType));
    std::lock_guard lock(exchange.mutex);
    exchange.pendingObservation.requestedMotion = int(request.motion);
    exchange.pendingObservation.lastSeenMs = sourceStamp(ball.timeWhenLastSeen);
    exchange.pendingObservation.cognitionMs = sourceStamp(frame.time);
    if(options.traceTiming)
      exchange.cameraTiming.cognition = motionAt(frame.time);
    completed = true;
  }

  bool afterFrame() override
  {
    if(completed)
    {
      // Publish the entire visual receipt only after the MotionRequest packet.
      const uint64_t finishedNs = options.traceTiming ? timingNs() : 0;
      CameraTiming stages;
      {
        std::lock_guard lock(exchange.mutex);
        if(options.traceTiming)
          stages = exchange.cameraTiming;
        exchange.result.observation = exchange.pendingObservation;
        exchange.cameraSample.reset();
        completed = false;
        exchange.changed.notify_one();
      }
      if(options.traceTiming)
        std::fprintf(stderr, "MujocoK1 timing {\"stage\":\"cognition\",\"step\":%u,\"source_ms\":%u,\"capture_ms\":%u,"
                             "\"received_ns\":%" PRIu64 ",\"admitted_ns\":%" PRIu64 ",\"color_modules_done_ns\":%" PRIu64
                             ",\"started_ns\":%" PRIu64 ",\"monotonic_ns\":%" PRIu64
                             ",\"motion_sample_ms\":%d,\"motion_in_window\":%s"
                             ",\"cognition_motion_sample_ms\":%d,\"cognition_motion_in_window\":%s}\n",
                     active->step, active->sourceMs, active->captureMs,
                     stages.received, stages.admitted, stages.colorModulesDone, startedNs, finishedNs,
                     stages.color.sourceMs, stages.color.inWindow ? "true" : "false",
                     stages.cognition.sourceMs, stages.cognition.inWindow ? "true" : "false");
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
}

struct MujocoK1::Graph::Robot
{
  HeadlessDebug debug;
  std::vector<std::unique_ptr<ModuleContainer>> threads;

  Robot(const Settings& settings, const Configuration& config) : debug(settings, config)
  {
    for(size_t index = 0; index < config.threads.size(); ++index)
      threads.push_back(std::make_unique<K1Container>(settings, config, index));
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

  ~Robot()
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

SystemCall::Mode SystemCall::getMode()
{
  return SystemCall::simulatedRobot;
}

Graph::Graph(const SettingsArgs& args)
{
  options = args;
  std::filesystem::current_path(options.root);
  FunctionList::execute();
  const Configuration config = loadConfig(options.root);
  Settings settings("SimulatedK1", motionPeriodMs / 1000.f, Settings::k1, options.team,
                    options.red ? Settings::red : Settings::blue,
                    options.red ? Settings::red : Settings::blue,
                    options.player, options.location, "Default", 0);
  if(options.touchlineBall)
  {
    const auto profile = options.root / "Config/Scenarios/MujocoK1Touchline/K1";
    if(!std::filesystem::is_regular_file(profile / "ballSpecification.cfg"))
      throw std::runtime_error("missing Touchline ball specification");
    settings.searchPath.insert(settings.searchPath.begin(), profile.string() + "/");
  }
  File::setSearchPath(settings.searchPath);
  Time::initialize();
  Time::setSimulatedTime(true);
  Time::addSimulatedTime(int(clockOrigin) - int(Time::getCurrentSystemTime()));
  robot = std::make_unique<Robot>(settings, config);
  File::clearSearchPath();
  exchange.waitUntilInitialized();
  checkPerceptor();
}

Graph::~Graph()
{
  robot.reset();
  Time::deinitialize();
}

void Graph::motion(std::shared_ptr<const Sample> next)
{
  if(next->step)
    Time::addSimulatedTime(motionPeriodMs);
  exchange.begin(std::move(next));
  robot->trigger("Motion");
  exchange.wait(false);
}

void Graph::camera(std::shared_ptr<const Sample> next, uint64_t received)
{
  exchange.admitCamera(std::move(next), received);
  robot->trigger("Color");
}

void Graph::drain()
{
  exchange.wait(true);
  checkPerceptor();
}

Result Graph::snapshot()
{
  const auto result = exchange.read();
  checkPerceptor();
  return result;
}
