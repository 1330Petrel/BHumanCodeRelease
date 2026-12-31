/**
 * @file Main.cpp
 *
 * Headless driver for the MuJoCo replay provider.  It builds the module graph
 * from a threads configuration, replays every frame of a robocup_mujoco bundle
 * and (when the scenario provides BallPercept) writes one JSON object per frame.
 *
 * Build (inside the B-Human checkout):
 *   cd Make/Linux && ./generate && ./compile Develop MujocoReplay
 *
 * Run:
 *   MujocoReplay --manifest <bundle>/manifest.tsv \
 *                --threads Config/Scenarios/MujocoReplay/threads.cfg \
 *                --output <bundle>/ball_percepts.jsonl
 *
 * Exit codes: 0 ok, 1 usage/configuration/IO error.
 *
 * @author robocup_mujoco integration
 */

#include "Framework/Configuration.h"
#include "Framework/Debug.h"
#include "Framework/Logger.h"
#include "Framework/ModuleContainer.h"
#include "Framework/Settings.h"
#include "Modules/Infrastructure/MujocoReplayProvider/MujocoReplayProvider.h"
#include "Platform/File.h"
#include "Platform/SystemCall.h"
#include "Platform/Thread.h"
#include "Streaming/FunctionList.h"
#include "Streaming/InStreams.h"
#include "Streaming/Output.h"
#include "Threads/MujocoReplay.h"

#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static volatile std::sig_atomic_t stopRequested = 0;

static bool manifestHasFrame(const std::string& path)
{
  std::ifstream manifest(path);
  std::string line;
  while(std::getline(manifest, line) && !manifest.eof())
    if(!line.empty() && line[0] != '#')
      return true;
  return false;
}

SystemCall::Mode SystemCall::getMode()
{
  return SystemCall::logFileReplay;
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

int main(int argc, char** argv)
{
  std::string manifest;
  std::string threadsConfig;
  std::string output;
  std::string modelingOutput;
  std::string scenario = "MujocoReplay";
  bool live = false;

  for(int i = 1; i < argc; ++i)
  {
    const std::string arg = argv[i];
    const bool hasNext = i + 1 < argc;
    if(arg == "--manifest" && hasNext)
      manifest = argv[++i];
    else if(arg == "--threads" && hasNext)
      threadsConfig = argv[++i];
    else if(arg == "--output" && hasNext)
      output = argv[++i];
    else if(arg == "--modeling-output" && hasNext)
      modelingOutput = argv[++i];
    else if(arg == "--scenario" && hasNext)
      scenario = argv[++i];
    else if(arg == "--live")
      live = true;
    else
    {
      std::cerr << "Usage: MujocoReplay --manifest <manifest.tsv> --threads <threads.cfg> "
                   "--output <ball_percepts.jsonl> [--modeling-output <estimates.jsonl>] [--scenario <name>] [--live]\n";
      return EXIT_FAILURE;
    }
  }
  if(manifest.empty() || threadsConfig.empty() || output.empty())
  {
    OUTPUT_ERROR("MujocoReplay needs --manifest, --threads and --output.");
    return EXIT_FAILURE;
  }

  const std::string summaryPath = output + ".summary.json";
  if(!modelingOutput.empty() && (live || output == modelingOutput || summaryPath == modelingOutput))
  {
    std::cerr << "Modeling replay requires offline input and a separate output file.\n";
    return EXIT_FAILURE;
  }

  if(!std::ofstream(output, std::ios::trunc) ||
     (!modelingOutput.empty() && !std::ofstream(modelingOutput, std::ios::trunc)))
  {
    std::cerr << output << ": could not open the percept output.\n";
    return EXIT_FAILURE;
  }

  if(!std::getenv("BH_ONNX_THREADS"))
  {
#ifdef WINDOWS
    _putenv_s("BH_ONNX_THREADS", "2");
#else
    setenv("BH_ONNX_THREADS", "2", 0);
#endif
  }

  constexpr unsigned maxWaitForLoad = 500; // 10 s
  if(live)
  {
    std::signal(SIGINT, [](int) {stopRequested = 1;});
    std::signal(SIGTERM, [](int) {stopRequested = 1;});
    unsigned waited = 0;
    while(waited++ < maxWaitForLoad && !stopRequested && !manifestHasFrame(manifest))
      Thread::sleep(20);
    if(stopRequested)
      return EXIT_SUCCESS;
    if(!manifestHasFrame(manifest))
    {
      std::cerr << manifest << ": timed out waiting for the first complete live frame.\n";
      return EXIT_FAILURE;
    }
  }

  // Picked up by the provider/execution unit before the module graph is created.
  MujocoReplayProvider::setManifest(manifest);
  MujocoReplayProvider::setLive(live);
  MujocoReplayProvider::setModeling(!modelingOutput.empty());
  MujocoReplay::setOutput(output);
  MujocoReplayCognition::setOutput(modelingOutput);
  MujocoReplay::setSummary(summaryPath);

  FunctionList::execute();

  Configuration config;
  {
    InMapFile stream(threadsConfig);
    if(!stream.exists())
    {
      OUTPUT_ERROR(threadsConfig << ": could not open the threads configuration.");
      return EXIT_FAILURE;
    }
    stream >> config;
    if(config().empty())
    {
      OUTPUT_ERROR(threadsConfig << ": could not parse the threads configuration.");
      return EXIT_FAILURE;
    }
  }

  const bool hasModelingThread = config().size() == 2 && config()[0].name == "Color" && config()[0].executionUnit == "MujocoReplay" &&
                                config()[1].name == "Cognition" && config()[1].executionUnit == "MujocoReplayCognition";
  if(hasModelingThread != MujocoReplayProvider::modeling() || (!hasModelingThread && config().size() != 1))
  {
    std::cerr << "Use --modeling-output with the Color/Cognition replay configuration.\n";
    return EXIT_FAILURE;
  }
  // Perception modules compile their models from the first frame's camera mode.
  if(hasModelingThread && !MujocoReplayProvider::checkFirstModelingFrame(manifest))
  {
    std::cerr << manifest << ": expected a first camera frame with capture-time odometry.\n";
    return EXIT_FAILURE;
  }

  Settings settings("MujocoReplay", 0.01f, Settings::k1, 1, Settings::blue, Settings::blue, hasModelingThread ? 5 : 1,
                    "Default", scenario, 0);
  settings.updateSearchPath();
  prependConfigDirs(settings, configDirFromThreadsFile(threadsConfig), scenario);

  std::cout << "MujocoReplay: manifest=" << manifest << std::endl
            << "              scenario=" << threadsConfig << std::endl
            << "              search path:" << std::endl;
  for(const std::string& path : settings.searchPath)
    std::cout << "                " << path << std::endl;

  // Same bootstrap as Framework/Robot.cpp: Debug owns the debug queues and, in
  // its own thread, Debug::init() computes the module graph and broadcasts the
  // initial idModuleRequest to every connected container -- that message is what
  // makes ModuleGraphRunner create the modules.  The container is therefore
  // connected before the Debug thread is started.
  File::setSearchPath(settings.searchPath);
  HeadlessReplayDebug debug(settings, config);
  Logger logger(config);
  std::vector<std::unique_ptr<ModuleContainer>> containers;
  for(std::size_t index = 0; index < config().size(); ++index)
    containers.push_back(std::make_unique<ModuleContainer>(settings, "MujocoReplay", config, index, &logger));
  for(std::size_t index = 0; index < containers.size(); ++index)
  {
    auto& container = containers[index];
    for(const auto& other : containers)
      if(other != container)
        container->connectWithSender(other.get(), config);
    container->connectWithDebug(&debug, config()[index]);
  }
  File::clearSearchPath();

  debug.start();
  for(const auto& container : containers)
    container->start();

  // The container drives its own thread (ThreadFrame::threadMain -> init/main/
  // terminate), so the app only waits: first for the provider to load the
  // manifest, then for the replay to finish.  Bounded so a broken graph cannot
  // hang the tool forever.
  constexpr unsigned maxWaitForFrames = 15000; // 300 s
  for(unsigned waited = 0; waited < maxWaitForLoad && !stopRequested && !MujocoReplayProvider::hasFailed()
      && MujocoReplayProvider::totalFrames() == 0; ++waited)
    Thread::sleep(20);
  if(MujocoReplayProvider::totalFrames() > 0)
  {
    if(live)
      while(!stopRequested && !MujocoReplayProvider::hasFailed() && !MujocoReplay::outputFailed())
        Thread::sleep(20);
    else
      for(unsigned waited = 0; waited < maxWaitForFrames && !MujocoReplayProvider::finished()
          && !MujocoReplay::outputFailed(); ++waited)
        Thread::sleep(20);
  }

  for(const auto& container : containers)
    container->announceStop();
  debug.announceStop();
  // Debug owns senders referring to the container's receivers. Stop it before
  // container.stop() destroys the receiver queues (especially on error output).
  debug.stop();
  for(const auto& container : containers)
    container->stop();

  const size_t provided = MujocoReplayProvider::framesProvided();
  const size_t total = MujocoReplayProvider::totalFrames();
  std::cout << "MujocoReplay: provided " << provided << "/" << total << " frames, wrote "
            << MujocoReplay::writtenPercepts() << " ball percepts to " << output << std::endl;
  if(MujocoReplayProvider::hasFailed() || MujocoReplay::outputFailed())
    return EXIT_FAILURE;
  if(live)
    return stopRequested ? EXIT_SUCCESS : EXIT_FAILURE;
  return MujocoReplayProvider::finished() && total > 0 && provided == total && MujocoReplay::writtenPercepts() == total
         ? EXIT_SUCCESS : EXIT_FAILURE;
}
