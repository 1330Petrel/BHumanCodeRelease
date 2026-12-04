#include "K1VisionOnly.h"
#include "Framework/Configuration.h"
#include "Framework/Debug.h"
#include "Framework/ModuleContainer.h"
#include "Framework/Settings.h"
#include "Modules/Infrastructure/K1VisionInputProvider/K1VisionInputProvider.h"
#include "Platform/File.h"
#include "Platform/Thread.h"
#include "Streaming/FunctionList.h"
#include "Streaming/InStreams.h"
#include "Threads/K1Vision.h"
#include "Tools/Debugging/K1VisionDetectionTrace.h"
#include "Tools/Debugging/Mark2Capture.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string_view>
#include <sys/stat.h>

namespace
{
  constexpr std::string_view scenario = "K1VisionOnly";
  volatile std::sig_atomic_t stopRequested = 0;

  void stopSignal(int)
  {
    stopRequested = 1;
  }

  bool readOnlyGraph(const Configuration& graph)
  {
    constexpr std::array allowedProviders{
      "K1VisionInputProvider", "RobotBallPerceptor", "JerseyClassifierProvider",
      "ECImageProvider", "FieldBoundaryProvider", "ConfigurationDataProvider", "MeasurementCovarianceProvider",
      "ScanGridProvider", "RelativeFieldColorsProvider", "ScanLineRegionizer",
      "LinePerceptor", "IntersectionsCandidatesProvider", "IntersectionsClassifier",
      "FieldLinesProvider", "CenterCircleWithLinePerceptor", "PenaltyMarkRegionsProvider",
      "BallAndPenaltyMarkPerceptor", "ColorFrameInfoProvider", "ExtendedGameStateProvider",
      "OdometerProvider", "SetupPosesProvider", "StaticInitialPoseProvider",
      "SideInformationProvider", "AlternativeRobotPoseProvider", "PerceptRegistrationProvider",
      "WorldModelPredictor", "SelfLocator", "BallPerceptFilter", "BallStateEstimator", "FieldBallProvider"
    };
    if(graph().size() != 2 || graph()[0].name != "Color" || graph()[1].name != "Cognition" ||
       graph()[0].executionUnit != "K1VisionColor" || graph()[1].executionUnit != "K1VisionCognition")
      return false;
    for(const auto& thread : graph())
    {
      if(thread.priority != 0 || thread.representationProviders.empty())
        return false;
      for(const auto& representation : thread.representationProviders)
        if(std::find(allowedProviders.begin(), allowedProviders.end(), representation.provider) == allowedProviders.end())
          return false;
    }
    return true;
  }
}

int runK1VisionOnly(int argc, char** argv)
{
  if(argc == 2 && std::string_view(argv[1]) == "--help")
  {
    std::cout << "Usage: bhuman --vision-only --session ABS_DIR --config-root ABS_CHECKOUT" << std::endl;
    return 0;
  }

  const std::string_view first = argc == 5 ? argv[1] : "";
  const std::string_view second = argc == 5 ? argv[3] : "";
  std::filesystem::path session;
  std::filesystem::path root;
  if(first == "--session" && second == "--config-root")
  {
    session = argv[2];
    root = argv[4];
  }
  else if(first == "--config-root" && second == "--session")
  {
    root = argv[2];
    session = argv[4];
  }
  if(!session.is_absolute() || !root.is_absolute())
  {
    std::cerr << "K1 vision requires --session ABS_DIR and --config-root ABS_CHECKOUT" << std::endl;
    return 2;
  }

  if(!std::filesystem::is_directory(session))
  {
    std::cerr << "K1 vision requires an existing private session directory" << std::endl;
    return 2;
  }
  for(const char* name : {"native-summary.json", "percepts.jsonl", "detections.jsonl", "estimates.jsonl"})
    if(std::filesystem::exists(session / name))
    {
      std::cerr << "K1 vision session already contains native output" << std::endl;
      return 2;
    }
  const auto graphPath = root / "Config/Scenarios/K1VisionOnly/threads.cfg";
  if(!std::filesystem::is_regular_file(graphPath))
  {
    std::cerr << "K1 vision could not find its threads.cfg under --config-root" << std::endl;
    return 2;
  }
  std::error_code err;
  std::filesystem::current_path(root, err);
  if(err)
  {
    std::cerr << "K1 vision configuration directory: " << err.message() << std::endl;
    return 2;
  }
  umask(0077);
  std::signal(SIGINT, stopSignal);
  std::signal(SIGTERM, stopSignal);

  const auto appStart = Mark2Capture::monotonicNs();
  K1VisionInputProvider::setSession(session);
  FunctionList::execute();
  Configuration graph;
  InMapFile graphFile(graphPath.string());
  graphFile >> graph;
  if(!readOnlyGraph(graph))
  {
    std::cerr << "K1 vision rejected a graph outside its read-only Color and Cognition configuration" << std::endl;
    return 2;
  }

  // CameraInfo must be present when the detector module selects the native model.
  constexpr unsigned startupChecks = 3000;
  int status = 0;
  for(unsigned i = 0; i < startupChecks && status == 0 && !stopRequested; ++i)
  {
    status = K1VisionInputProvider::firstFrameStatus();
    if(status == 0)
      Thread::sleep(10);
  }
  if(status != 1)
  {
    std::cerr << "K1 vision never received a complete first camera row" << std::endl;
    return 1;
  }
  if(!K1VisionColor::openOutputs(session) || !K1VisionCognition::openOutput(session))
  {
    std::cerr << "K1 vision could not create the native result files" << std::endl;
    return 1;
  }

  K1VisionDetectionTrace::enabled = true;
  const Settings settings("K1VisionOnly", 0.01f, Settings::k1, 1, Settings::blue, Settings::blue, 5,
                          "Default", std::string(scenario), 0);

  // No Robot, SDK, network debug listener, logger, or hardware execution units.
  Debug debug(settings, "K1VisionOnly", graph, false);
  auto color = std::make_unique<ModuleContainer>(settings, "K1VisionOnly", graph, 0, nullptr);
  auto cognition = std::make_unique<ModuleContainer>(settings, "K1VisionOnly", graph, 1, nullptr);
  color->connectWithSender(cognition.get(), graph);
  cognition->connectWithSender(color.get(), graph);
  color->connectWithDebug(&debug, graph()[0]);
  cognition->connectWithDebug(&debug, graph()[1]);
  File::clearSearchPath();
  debug.start();
  color->start();
  cognition->start();

  // Progress can pause during the ONNX cold start, but an abandoned feed must not run forever.
  using Clock = std::chrono::steady_clock;
  constexpr auto idleLimit = std::chrono::seconds(120);
  auto progress = Clock::now();
  std::size_t completed = 0;
  while(!stopRequested && !K1VisionInputProvider::failed() && !K1VisionInputProvider::finished() &&
        !K1VisionColor::failed() && Clock::now() - progress < idleLimit)
  {
    const std::size_t frames = K1VisionInputProvider::framesCompleted();
    if(frames != completed)
    {
      completed = frames;
      progress = Clock::now();
    }
    Thread::sleep(20);
  }

  color->announceStop();
  cognition->announceStop();
  debug.announceStop();
  debug.stop();
  color->stop();
  cognition->stop();

  const bool colorClosed = K1VisionColor::closeOutputs();
  const bool cognitionClosed = K1VisionCognition::closeOutput();
  const auto read = K1VisionInputProvider::framesRead();
  const auto acknowledged = K1VisionInputProvider::framesCompleted();
  const auto colorFrames = K1VisionColor::writtenFrames();
  const auto cognitionFrames = K1VisionCognition::writtenFrames();
  const bool closed = K1VisionInputProvider::finished() && !stopRequested && !K1VisionInputProvider::failed() &&
                      !K1VisionColor::failed() && colorClosed && cognitionClosed &&
                      read > 0 && read == acknowledged && read == colorFrames && read == cognitionFrames;
  std::ofstream summary(session / "native-summary.json");
  summary << "{\"schema\":1,\"closed\":" << (closed ? "true" : "false")
          << ",\"clock\":\"CLOCK_MONOTONIC\",\"app_start_ns\":" << appStart
          << ",\"app_end_ns\":" << Mark2Capture::monotonicNs()
          << ",\"backend\":\"onnxruntime_cpu\",\"threads\":[\"Color\",\"Cognition\"]"
          << ",\"frames_read\":" << read << ",\"color_frames\":" << colorFrames
          << ",\"detections_frames\":" << colorFrames << ",\"cognition_frames\":" << cognitionFrames
          << ",\"frames_acknowledged\":" << acknowledged
          << ",\"game_state\":\"synthetic_playing\",\"motion_state\":\"synthetic_stand\","
          << "\"fall_state\":\"synthetic_upright\",\"body_contour\":\"missing\","
          << "\"projection_covariance\":\"native_standing_model\",\"location\":\"Default\"}\n";
  summary.close();
  if(!closed || !summary)
    std::cerr << "K1 vision stopped without a complete aligned archive" << std::endl;
  return closed && summary ? 0 : 1;
}
