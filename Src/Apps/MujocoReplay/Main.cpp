/** Replay a calibrated YUYV manifest through Color and optionally Cognition. */
#include "Framework/Configuration.h"
#include "Framework/Debug.h"
#include "Framework/Logger.h"
#include "Framework/ModuleContainer.h"
#include "Framework/ModuleGraphCreator.h"
#include "Framework/Settings.h"
#include "Modules/Infrastructure/MujocoReplayProvider/MujocoReplayProvider.h"
#include "Platform/File.h"
#include "Platform/SystemCall.h"
#include "Platform/Thread.h"
#include "Streaming/FunctionList.h"
#include "Streaming/InStreams.h"
#include "Threads/MujocoReplay.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef MUJOCO_REPLAY_OBSERVER
#include "MicroObserver.h"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

static std::atomic_flag stopRequested;
static bool simulated = false;

SystemCall::Mode SystemCall::getMode()
{
  return simulated ? SystemCall::simulatedRobot : SystemCall::logFileReplay;
}

/**
 * The tool is usually started with --threads <repo>/Config/Scenarios/<scenario>/threads.cfg.
 * File::getBHDir() cannot derive the repository from this binary's location
 * (Build/Linux/<Target>/<Config>/), so the configuration directory is taken from
 * the threads path and put in front of the search path instead.
 */
static std::string configDirFromThreadsFile(const std::string& threadsConfig)
{
  for(const char* marker : {"/Scenarios/", "\\Scenarios\\"})
  {
    const std::size_t pos = threadsConfig.rfind(marker);
    if(pos != std::string::npos)
      return threadsConfig.substr(0, pos + 1); // keep the trailing separator
  }
  return {};
}

static void prependConfigDirs(Settings& settings, const std::string& configDir, const std::string& scenario)
{
  if(configDir.empty())
    return;
  std::vector<std::string> extra =
  {
    configDir + "Scenarios/" + scenario + "/",
    configDir + "Locations/Default/",
    configDir + "Scenarios/Default/",
    configDir + "Robots/" + settings.robotName + "/",
    configDir + "Robots/Default/",
  };
  settings.searchPath.insert(settings.searchPath.begin(), extra.begin(), extra.end());
}

/** Attach the console endpoint that SimRobot normally supplies to Debug. */
class HeadlessReplayDebug : public Debug
{
  DebugReceiver<MessageQueue> consoleSink;

public:
  HeadlessReplayDebug(const Settings& settings, const Configuration& config) :
    Debug(settings, "MujocoReplay", config), consoleSink(this, "Debug", MAX_PACKAGE_RECEIVE_SIZE)
  {
    debugSender->setReceiver(consoleSink);
  }

protected:
  bool main() override
  {
    const bool wait = Debug::main();
    consoleSink.receivePacket();
    consoleSink.clear();
    return wait;
  }
};

namespace
{
  struct Options
  {
    std::string manifest, threads, output, estimates;
    std::string scenario = "MujocoReplay";
    std::optional<unsigned> delay, seed;
    bool live = false;
  };

  unsigned parseUnsigned(std::string_view value, const std::string& key)
  {
    unsigned result;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if(parsed.ec != std::errc() || parsed.ptr != end)
      throw std::invalid_argument(key + " must be an unsigned decimal integer");
    return result;
  }

  Options parse(int argc, char** argv)
  {
    Options options;
    for(int i = 1; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if(arg == "--live")
        options.live = true;
      else if(arg == "--simulated")
        simulated = true;
      else
      {
        if(++i == argc || !argv[i][0] || std::string_view(argv[i]).starts_with("--"))
          throw std::invalid_argument("missing value for " + arg);
        if(arg == "--manifest")
          options.manifest = argv[i];
        else if(arg == "--threads")
          options.threads = fs::absolute(argv[i]).string();
        else if(arg == "--output")
          options.output = argv[i];
        else if(arg == "--modeling-output")
          options.estimates = argv[i];
        else if(arg == "--scenario")
          options.scenario = argv[i];
        else if(arg == "--frame-delay-ms")
          options.delay = parseUnsigned(argv[i], arg);
        else
          throw std::invalid_argument("unknown option " + arg);
      }
    }
    if(options.manifest.empty() || options.threads.empty() || options.output.empty())
      throw std::invalid_argument("expected --manifest, --threads and --output");
    if(options.live && !options.estimates.empty())
      throw std::invalid_argument("modeling requires offline input");
    if(const char* seed = std::getenv("BHUMAN_REPLAY_SEED"))
      options.seed = parseUnsigned(seed, "BHUMAN_REPLAY_SEED");
    return options;
  }

  Configuration loadGraph(const std::string& path, const ReplayManifest& input)
  {
    const bool modeling = input.modeling;
    Configuration config;
    InMapFile file(path);
    if(!file.exists())
      throw std::runtime_error("cannot open thread configuration: " + path);
    file >> config;
    const auto& threads = config.threads;
    if(threads.size() != (modeling ? 2u : 1u) || threads[0].executionUnit != "MujocoReplay" ||
       (modeling && (threads[0].name != "Color" || threads[1].name != "Cognition" ||
                     threads[1].executionUnit != "MujocoReplayCognition")))
      throw std::runtime_error("thread graph does not match the requested replay mode");
    auto require = [&](size_t thread, const char* name, const char* provider = nullptr)
    {
      const auto& providers = threads[thread].representationProviders;
      if(std::none_of(providers.begin(), providers.end(), [&](const auto& entry)
         { return entry.representation == name && (!provider || entry.provider == provider); }))
        throw std::runtime_error(threads[thread].name + " requires " + name);
    };
    for(const char* name : {"CameraImage", "CameraInfo", "CameraMatrix", "FrameInfo"})
      require(0, name, "MujocoReplayProvider");
    require(0, "BallPercept");
    if(modeling)
    {
      require(0, "OdometryData", "MujocoReplayProvider");
      require(1, "FrameInfo", "ColorFrameInfoProvider");
      for(const char* name : {"BallModel", "FilteredBallPercepts", "RobotPose", "PerceptRegistration", "FieldBall"})
        require(1, name);
    }
#ifdef MUJOCO_REPLAY_OBSERVER
    MicroObserver::configure(config, input, require);
#endif
    InMapFile graph(path);
    ModuleGraphCreator validator(config);
    if(!validator.update(graph))
      throw std::runtime_error("invalid module graph: " + path);
    return config;
  }

  unsigned configuredDelay(ReplayManifest& input, const Options& options)
  {
    File provider("mujocoReplayProvider.cfg", "rb");
    if(!provider.exists())
      throw std::runtime_error("missing mujocoReplayProvider.cfg");
    input.protect(provider.getFullName());
    InMapFile stream(provider.getFullName());
    MujocoReplayProviderModule::Parameters parameters{};
    stream >> parameters;
    if(parameters.loop)
      throw std::runtime_error("loop would reuse exposure timestamps");
    if(parameters.frameDelay < 0 || !parameters.provideCameraMatrix)
      throw std::runtime_error("expected nonnegative frameDelay and provideCameraMatrix = true");
    if(input.modeling)
    {
      File ball("ballSpecification.cfg", "rb");
      if(!ball.exists())
        throw std::runtime_error("missing ballSpecification.cfg");
      input.protect(ball.getFullName());
    }
    return input.live ? 0 : options.delay.value_or(static_cast<unsigned>(parameters.frameDelay));
  }

  void waitForInput(ReplayManifest& input)
  {
    const auto deadline = Clock::now() + 10s;
    while(!input.prepareFrame())
    {
      if(stopRequested.test() || Clock::now() >= deadline)
        throw std::runtime_error("stopped or timed out waiting for the first complete live frame");
      Thread::sleep(20);
    }
  }

  bool waitForCompletion(ReplayManifest& input, unsigned delay)
  {
    size_t completed = 0;
    auto progress = Clock::now();
    while(!input.failed && !MujocoReplay::outputFailed() && !input.finished())
    {
      if(stopRequested.test())
        input.stopping = true;
      const size_t count = input.completed;
      // An idle live reader has no outstanding work. A stop requests one last
      // scan, so a complete row already on disk cannot be lost on termination.
      if(count != completed || (input.live && !input.stopping && count == input.loaded))
      {
        completed = count;
        progress = Clock::now();
      }
      if(Clock::now() - progress > (completed ? 30s + std::chrono::milliseconds(delay) : 10s))
      {
        std::cerr << "MujocoReplay: no progress after " << completed << " frames\n";
        return false;
      }
      Thread::sleep(10);
    }
    return input.finished();
  }

  bool run(const Options& options)
  {
    if(options.live)
    {
      std::signal(SIGINT, [](int) {stopRequested.test_and_set();});
      std::signal(SIGTERM, [](int) {stopRequested.test_and_set();});
    }
    if(!std::getenv("BH_ONNX_THREADS"))
    {
#ifdef WINDOWS
      _putenv_s("BH_ONNX_THREADS", "2");
#else
      setenv("BH_ONNX_THREADS", "2", 0);
#endif
    }

    const std::string summary = options.output + ".summary.json";
    std::vector<fs::path> outputs{options.output, summary};
    if(!options.estimates.empty())
      outputs.emplace_back(options.estimates);
    if(const char* candidates = std::getenv("BHUMAN_REPLAY_CANDIDATES"))
      outputs.emplace_back(candidates);
    ReplayManifest input(options.manifest, outputs, options.live, !options.estimates.empty(), simulated);
    input.protect(options.threads);
    FunctionList::execute();
    const Configuration config = loadGraph(options.threads, input);
    Settings settings("MujocoReplay", 0.01f, Settings::k1, 1, Settings::blue, Settings::blue,
                      input.modeling ? 5 : 1, "Default", options.scenario, 0);
    prependConfigDirs(settings, configDirFromThreadsFile(options.threads), options.scenario);
    File::setSearchPath(settings.searchPath);
    const unsigned delay = configuredDelay(input, options);
    waitForInput(input);
    const auto& modules = config.threads[0].representationProviders;
    const auto uses = [&](const char* module)
    {
      return std::any_of(modules.begin(), modules.end(), [module](const auto& entry) { return entry.provider == module; });
    };
    // The Color-only detector reads YUYV directly. Field extraction in the
    // modeling graph needs ECImage, which ignores the first ten milliseconds.
    if(input.modeling && uses("ECImageProvider") && input.current().timestamp <= 10)
      throw std::runtime_error("ECImageProvider requires a first modeling timestamp greater than 10 ms");
    if(uses("RobotBallPerceptor"))
    {
      const auto model = fs::path(File::getBHDir()) / "Config/NeuralNets/RobotBallPerceptor" /
                         ("ball_robot_" + std::to_string(input.current().widthPairs * 2) + ".onnx");
      if(!fs::is_regular_file(model))
        throw std::runtime_error("missing detector model: " + model.string());
      input.protect(model);
    }
    input.initializeOutputs();
    MujocoReplayProvider::bind(input, delay);
    MujocoReplay::setOutput(options.output);
    MujocoReplay::setSummary(summary);
    MujocoReplayCognition::setOutput(options.estimates);
    if(options.seed)
      MujocoReplayCognition::setSeed(*options.seed);

    std::cout << "MujocoReplay: graph=" << options.threads << " manifest=" << options.manifest
              << " simulated=" << simulated << " frameDelay=" << delay << std::endl;
    for(const auto& path : settings.searchPath)
      std::cout << "  " << path << std::endl;

    HeadlessReplayDebug debug(settings, config);
    Logger logger(config);
    std::vector<std::unique_ptr<ModuleContainer>> containers;
    for(size_t index = 0; index < config.threads.size(); ++index)
      containers.push_back(std::make_unique<ModuleContainer>(settings, "MujocoReplay", config, index, &logger));
    for(size_t index = 0; index < containers.size(); ++index)
    {
      auto& container = containers[index];
      for(const auto& other : containers)
        if(other != container)
          container->connectWithSender(other.get(), config);
      container->connectWithDebug(&debug, config.threads[index]);
    }
    File::clearSearchPath();

    debug.start();
    for(const auto& container : containers)
      container->start();
    const bool drained = waitForCompletion(input, delay);
    for(const auto& container : containers)
      container->announceStop();
    debug.announceStop();
    // Debug senders refer to the containers' receiver queues.
    debug.stop();
    for(const auto& container : containers)
      container->stop();

    const size_t total = input.loaded;
    std::cout << "MujocoReplay: provided " << input.provided << "/" << total << " frames, wrote "
              << MujocoReplay::writtenPercepts() << " ball percepts to " << options.output << std::endl;
    return drained && !input.failed && !MujocoReplay::outputFailed() && total > 0 &&
           total == input.provided && total == MujocoReplay::writtenPercepts() &&
           (!input.modeling || total == MujocoReplayCognition::writtenEstimates());
  }
}

int main(int argc, char** argv)
{
  try
  {
    return run(parse(argc, argv)) ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  catch(const std::exception& error)
  {
    std::cerr << "MujocoReplay: " << error.what() << std::endl;
    return EXIT_FAILURE;
  }
}
