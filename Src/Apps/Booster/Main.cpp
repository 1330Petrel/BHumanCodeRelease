/**
 * @file Main.cpp
 * Implementation of the main() function for starting and stopping the module framework.
 * @author Colin Graf
 * @author Thomas Röfer
 */

#include <booster/idl/b1/ButtonEvent.h>
#include <booster/idl/b1/LowCmd.h>
#include <booster/idl/b1/LowState.h>
#include <booster/idl/b1/RobotStatusDdsMsg.h>
#include <booster/robot/b1/b1_loco_client.hpp>
#include <booster/robot/channel/channel_publisher.hpp>
#include <booster/robot/channel/channel_subscriber.hpp>
#include <booster/robot/device/light/light_control_client.hpp>
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <new>
#include <string>
#include <sys/file.h> // flock
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "K1VisionOnly.h"
#include "Framework/Robot.h"
#include "Framework/Robots.h"
#include "Framework/Settings.h"
#include "Math/Constants.h"
#include "Modules/Infrastructure/BoosterProvider/BoosterStatus.h"
#include "Platform/File.h"
#include "Platform/Semaphore.h"
#include "Platform/SystemCall.h"
#include "Platform/Thread.h"
#include "Platform/Time.h"
#include "Representations/Infrastructure/GameState.h"
#include "Streaming/AutoStreamable.h"
#include "Streaming/FunctionList.h"
#include "Streaming/InStreams.h"
#include "Tools/Debugging/Mark2Capture.h"
#include "Tools/Motion/MotionPhase.h"

static pid_t bhumanPid = 0;
static Robot* robot = nullptr;
static bool run = true;
static bool visionOnly = false;
static pthread_t mainThread;
static Settings::RobotType robotType = Settings::k1;
static BoosterStatus localBoosterStatus; /**< Used if the shared memory cannot be mapped. */

// Used by BoosterProvider
namespace Main
{
  booster::robot::b1::B1LocoClient client;
  booster::robot::light::LightControlClient ledControl;
  BoosterStatus* boosterStatus = &localBoosterStatus; /**< Shared between the main and the B-Human process. */

  /** Terminate the B-Human process with exitCodeRestart, so that systemd restarts it (only called if the body was never connected). */
  void requestRestart()
  {
    boosterStatus->restartRequested = true;
    pthread_kill(mainThread, SIGTERM);
  }
}
using namespace Main;

/**
 * Exit code if B-Human never got a body connection and wants to be restarted (EX_TEMPFAIL).
 * Only this exit code is restarted by systemd. Other failures (exit code 1, crashes) are not
 * restarted, so that a human reads the log.
 */
static constexpr int exitCodeRestart = 75;

/** Parameters the main process reads from boosterProvider.cfg (shared with the BoosterProvider). */
STREAMABLE(MainParameters,
{,
  (int)(30000) noBodyConnectionTimeout, /**< Terminate (to be restarted) if no low state was ever received this long after start (in ms). */
});

/** Give the sound player time to say the last message before the process ends (at most 5 s). */
static void waitForSpeech()
{
  Thread::sleep(500);
  for(int i = 0; i < 45 && SystemCall::soundIsPlaying(); ++i)
    Thread::sleep(100);
}

static bool ledControlAvailable = false;
static unsigned timeWhenAskedToTerminate = 0;

SystemCall::Mode SystemCall::getMode()
{
  return visionOnly ? logFileReplay : physicalRobot;
}

static void bhumanStart(const Settings& settings)
{
  fprintf(stderr, "B-Human: Start.\n");

  robot = new Robot(settings, std::string());
  robot->start();
}

static void bhumanStop()
{
  fprintf(stderr, "B-Human: Stop.\n");
  robot->announceStop();
  robot->stop();
  delete robot;
  robot = nullptr;
}

static void sigHandlerShutdown(int sig)
{
  if(run)
    fprintf(stderr, "Caught signal %i\nShutting down...\n", sig);
  run = false;
}

static void sigHandlerRedirect(int)
{
  timeWhenAskedToTerminate = Time::getCurrentSystemTime();
  run = false;
}

static void sigHandlerIgnore(int)
{
}

class EmergencyHandler : public Thread
{
  Semaphore stateChangedSignal; /**< Semaphore is triggered when the state has been changed. */
  Semaphore lowStateSignal; /**< Semaphore is triggered when a low state was received. */
  booster_interface::msg::LowCmd lowCmd; /**< Command to deactivate all joints. */
  booster::robot::ChannelPublisher<booster_interface::msg::LowCmd> lowCmdPublisher{booster::robot::b1::kTopicJointCtrl}; /**< Publisher for it. */
  Settings::RobotType robotType = Settings::k1; /**< Type of this robot. */

  std::atomic<bool> lowStateEverReceived{false}; /**< Was a low state received at least once since start? */
  unsigned refusedSince = 0; /**< When did Booster start refusing the custom mode in the current attempt (0 = it does not)? */
  unsigned refusalPrinted = 0; /**< When was the refusal printed last? */
  bool refusalSaid = false; /**< Was the refusal already said in the current attempt? */
  bool modeServiceAnswered = false; /**< Did GetMode answer in the current attempt, i.e. is the mode service up? */
  unsigned modeServiceChecked = 0; /**< When was GetMode last called to check the mode service? */

  /**
   * Booster refused to switch to the custom mode. If this lasts longer than 2 s, report it:
   * print the error code (repeated at most every 10 s), say it once per attempt and set the
   * flag for the state file.
   * @param result The error code returned by ChangeMode.
   */
  void noteRefusal(const int result)
  {
    if(!refusedSince)
    {
      refusedSince = std::max(1u, Time::getCurrentSystemTime());
      return;
    }
    if(Time::getTimeSince(refusedSince) < 2000)
      return;

    // It is only a refusal if the mode service answers. Otherwise, it is not up yet (e.g. during a slow boot).
    if(!modeServiceAnswered)
    {
      if(modeServiceChecked && Time::getTimeSince(modeServiceChecked) < 2000)
        return;
      modeServiceChecked = std::max(1u, Time::getCurrentSystemTime());
      booster::robot::b1::GetModeResponse modeResponse;
      if(client.GetMode(modeResponse))
        return;
      modeServiceAnswered = true;
    }

    boosterStatus->boosterRefusing = true;
    const int battery = boosterStatus->batteryPercent;
    if(!refusalPrinted || Time::getTimeSince(refusalPrinted) >= 10000)
    {
      fprintf(stderr, "Booster refuses custom mode for %d s, ChangeMode failed with error %d, battery %d%%\n",
              Time::getTimeSince(refusedSince) / 1000, result, battery);
      refusalPrinted = std::max(1u, Time::getCurrentSystemTime());
    }
    if(!refusalSaid)
    {
      // Booster refuses mode switches at low battery. Mention it then.
      if(battery >= 0 && battery < 45)
        SystemCall::say(("Booster refuses control, battery " + std::to_string(battery) + " percent").c_str(), true);
      else
        SystemCall::say("Booster refuses control", true);
      refusalSaid = true;
    }
  }

  /** The current attempt to switch to the custom mode ended (succeeded or given up). */
  void endRefusal()
  {
    refusedSince = 0;
    refusalPrinted = 0;
    refusalSaid = false;
    modeServiceAnswered = false;
    modeServiceChecked = 0;
    if(boosterStatus->boosterRefusing)
      boosterStatus->boosterRefusing = false;
  }

  /** The handler that switches between client modes for the K1. */
  void handler()
  {
    booster::robot::b1::GetModeResponse modeResponse;
    setPriority(21);
    while(isRunning())
    {
      // If state was changed or no low state was received recently.
      if(stateChangedSignal.wait(100) || !lowStateSignal.wait(10))
        while(isRunning())
        {
          if(state != noEmergency)
            endRefusal();
          switch(state)
          {
            case noEmergency:
            {
              if(lowStateSignal.wait(10))
              {
                const int result = client.ChangeMode(booster::robot::RobotMode::kCustom);
                if(!result)
                {
                  endRefusal();
                  goto success; // Leave switch and inner loop
                }
                noteRefusal(result);
                break;
              }
              else
                continue;
            }
            case emergencyPressed:
              // On the T1, wait for the Motion PC to switch to damping mode, then switch to emergencyReleased.
              if(robotType == Settings::t1 && !client.GetMode(modeResponse) && modeResponse.mode_ == booster::robot::RobotMode::kDamping)
              {
                resetMotorCommands();
                state = emergencyReleased;
                goto success;
              }
              [[fallthrough]];
            case emergencyReleased:
              // On the K1, switch to damping mode, both in emergencyPressed and emergencyReleased.
              // Nothing happens here for the T1, but the robotStatusHandler below waits for the joints
              // to reconnect.
              if(robotType == Settings::k1 && !client.ChangeMode(booster::robot::RobotMode::kDamping))
              {
                resetMotorCommands();
                goto success; // Leave switch and inner loop
              }
          }
          Thread::sleep(10);
        }
      success: ;
      }
  }

public:
  enum State {noEmergency, emergencyPressed, emergencyReleased} state = noEmergency;

  /**
   * Initialize the instance for the current robot type.
   * @param robotType The robot type.
   */
  void init(const Settings::RobotType robotType)
  {
    this->robotType = robotType;

    // Prepare motor commands with zero p and d values, i.e. motors off.
    lowCmd.cmd_type(booster_interface::msg::SERIAL);
    const size_t numOfJoints = booster::robot::b1::kJointCnt - (robotType == Settings::k1 ? 1 : 0);
    lowCmd.motor_cmd(std::vector<booster_interface::msg::MotorCmd>(numOfJoints));

    lowCmdPublisher.InitChannel();
  }

  /** Reset motor commands so that the robot does not move when activating the custom mode. */
  bool resetMotorCommands()
  {
    return lowCmdPublisher.Write(&lowCmd);
  }

  /**
   * Start handler.
   * @param robotType The type of robot the handler is required for.
   */
  void start()
  {
    Thread::start(this, &EmergencyHandler::handler);
  }

  /** Stop handler. */
  void stop()
  {
    announceStop();
    stateChangedSignal.post();
    Thread::stop();
    lowCmdPublisher.CloseChannel();
  }

  /**
   * Set state of handler.
   * @param state The new state.
   * @param trigger Will the handler be triggered to process the new state?
   */
  void setState(const State state, const bool trigger = true)
  {
    this->state = state;
    if(trigger)
      stateChangedSignal.post();
  }

  /** Was a low state received at least once since start? */
  bool hasReceivedLowState() const {return lowStateEverReceived;}

  /** A low state was received. */
  void lowStateReceived()
  {
    lowStateEverReceived = true;
    while(lowStateSignal.tryWait());
    lowStateSignal.post();
  }
};

static EmergencyHandler emergencyHandler;

/**
 * Mark2: Writes /dev/shm/bhuman-state about once per second (key=value lines, see below). It runs in
 * the main process (the watchdog parent, or the only process without -w) at normal priority, so it
 * never delays the motion loop. The B-Human process contributes its keys through the BoosterStatus
 * in shared memory, so there is a single file. The file is replaced atomically (tmp + rename), never
 * synced. A failed write is skipped. If the B-Human process stops updating its part for more than
 * 3 s after it had started, the file is no longer updated, i.e. readers see it as stale.
 * Keys: updated (unix epoch s), pid (this process), control, battery (percent or unknown),
 * motion, player, booster_refusing (0|1), wifi_ip (IPv4 or none).
 */
class StateFileWriter : public Thread
{
  static constexpr const char* fileName = "/dev/shm/bhuman-state";
  static constexpr const char* tempFileName = "/dev/shm/bhuman-state.tmp";
  Semaphore wakeUp; /**< Wakes the handler up early when stopping. */
  unsigned startTime = 0; /**< When was the writer started? */

  void handler()
  {
    std::string wirelessAddress;
    unsigned lastHeartbeat = 0;
    int ticksWithoutHeartbeat = 0;
    for(unsigned tick = 0; isRunning(); ++tick)
    {
      if(tick % 5 == 0)
      {
        wirelessAddress = BoosterStatus::getWirelessAddress();
        boosterStatus->publishWirelessAddress(wirelessAddress); // For the BoosterProvider to say it.
      }

      const unsigned heartbeat = boosterStatus->heartbeat.load(std::memory_order_acquire);
      if(heartbeat != lastHeartbeat)
        ticksWithoutHeartbeat = 0;
      else
        ++ticksWithoutHeartbeat;
      lastHeartbeat = heartbeat;

      if(!heartbeat || ticksWithoutHeartbeat <= 3)
        write(heartbeat != 0, wirelessAddress);
      wakeUp.wait(1000);
    }
  }

  /**
   * Write the state file once.
   * @param bhumanRunning Does the B-Human process report its state?
   * @param wirelessAddress The IPv4 address of the Wi-Fi interface (or empty).
   */
  void write(const bool bhumanRunning, const std::string& wirelessAddress) const
  {
    const char* control;
    const char* motion = nullptr;
    const char* player = nullptr;
    if(bhumanRunning)
    {
      control = BoosterStatus::getName(boosterStatus->control);
      const int motionPhase = boosterStatus->motionPhase;
      if(motionPhase >= 0 && motionPhase < MotionPhase::numOfTypes)
        motion = TypeRegistry::getEnumName(static_cast<MotionPhase::Type>(motionPhase));
      const int playerState = boosterStatus->playerState;
      if(playerState >= 0 && playerState < GameState::numOfPlayerStates)
        player = TypeRegistry::getEnumName(static_cast<GameState::PlayerState>(playerState));
    }
    else // Only this process is running yet
      control = BoosterStatus::getName(boosterStatus->boosterRefusing ? BoosterStatus::boosterHasControl
                                       : !emergencyHandler.hasReceivedLowState() && Time::getTimeSince(startTime) > 8000 ? BoosterStatus::noLowState
                                       : BoosterStatus::starting);

    const int battery = boosterStatus->batteryPercent;
    char buffer[384];
    const int length = std::snprintf(buffer, sizeof(buffer),
                                     "updated=%lld\npid=%d\ncontrol=%s\nbattery=%s\nmotion=%s\nplayer=%s\nbooster_refusing=%d\nwifi_ip=%s\n",
                                     static_cast<long long>(std::time(nullptr)), static_cast<int>(getpid()), control,
                                     battery >= 0 ? std::to_string(battery).c_str() : "unknown",
                                     motion ? motion : "unknown", player ? player : "unknown",
                                     boosterStatus->boosterRefusing ? 1 : 0,
                                     wirelessAddress.empty() ? "none" : wirelessAddress.c_str());
    if(length <= 0 || length >= static_cast<int>(sizeof(buffer)))
      return;
    const int fd = ::open(tempFileName, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if(fd == -1)
      return;
    const bool written = ::write(fd, buffer, length) == length;
    close(fd);
    if(written)
      rename(tempFileName, fileName);
  }

public:
  void start()
  {
    startTime = Time::getCurrentSystemTime();
    Thread::start(this, &StateFileWriter::handler);
  }

  /** Stop writing and remove the state file (does nothing if not started). */
  void stop()
  {
    if(isRunning())
    {
      announceStop();
      wakeUp.post();
      Thread::stop();
      unlink(fileName);
    }
  }
};

static StateFileWriter stateFileWriter;

static void buttonEventHandler(const void* msg)
{
  const booster_interface::msg::ButtonEventMsg& buttonEvent = *reinterpret_cast<const booster_interface::msg::ButtonEventMsg*>(msg);
  if(buttonEvent.button() == 0) // F1
  {
    switch(emergencyHandler.state)
    {
      case EmergencyHandler::noEmergency:
        if(buttonEvent.event() == booster_interface::msg::PRESS_DOWN)
          emergencyHandler.setState(EmergencyHandler::emergencyPressed);
        break;
      case EmergencyHandler::emergencyPressed:
        if(buttonEvent.event() == booster_interface::msg::PRESS_UP)
          emergencyHandler.setState(EmergencyHandler::emergencyReleased, false);
        break;
      case EmergencyHandler::emergencyReleased:
        if(buttonEvent.event() == booster_interface::msg::LONG_PRESS_START)
          emergencyHandler.setState(EmergencyHandler::noEmergency);
    }
  }
}

static void lowStateHandler(const void*)
{
  emergencyHandler.lowStateReceived();
}

static void robotStatusHandler(const void* msg)
{
  const booster_interface::msg::RobotStatusDdsMsg& robotStatus = *reinterpret_cast<const booster_interface::msg::RobotStatusDdsMsg*>(msg);

  // Mark2: battery level for the refusal message and the state file. soc = 0 means unknown (not reported yet).
  for(const booster_interface::msg::RobotDdsBatteryStatus& battery : robotStatus.battery_vec())
    if(battery.soc() > 0.f)
    {
      boosterStatus->batteryPercent = static_cast<int>(std::min(battery.soc(), 100.f) + 0.5f);
      break;
    }

  // The emergency handling below is only used for the T1.
  if(robotType != Settings::t1)
    return;

  int connectedJoints = 0;
  for(const booster_interface::msg::RobotDdsJointStatus& joint : robotStatus.joint_vec())
    if(joint.is_connected())
      ++connectedJoints;

  switch(emergencyHandler.state)
  {
    case EmergencyHandler::noEmergency:
      if(!connectedJoints)
        emergencyHandler.setState(EmergencyHandler::emergencyPressed);
      break;
    case EmergencyHandler::emergencyReleased:
      if(connectedJoints == booster::robot::b1::kJointCnt)
        emergencyHandler.setState(EmergencyHandler::noEmergency);
  }
}

static Settings::RobotType getRobotType(const std::string& robotName)
{
  const std::string bhdir = File::getBHDir();
  InMapFile robotsStream(bhdir + "/Config/Robots/robots.cfg");
  if(!robotsStream.exists())
    fprintf(stderr, "Could not load robots.cfg\n");
  else
  {
    Robots robots;
    robotsStream >> robots;
    for(const Robots::RobotId& robot : robots.robotsIds)
      if(robot.name == robotName)
        return robot.robotType;
    fprintf(stderr, "Could not find robot name \"%s\" in robots.cfg!\n", robotName.c_str());
  }
  return Settings::k1;
}

static bool initInstance()
{
  // Initialize connection to robot at realtime priority.
  sched_param param;
  param.sched_priority = 21; // One more than Motion
  if(pthread_setschedparam(pthread_self(), SCHED_FIFO, &param))
  {
    fprintf(stderr, "Raising priority failed!\n");
    return false;
  }
  booster::robot::ChannelFactory::Instance()->Init(0);
  param.sched_priority = 0;
  if(pthread_setschedparam(pthread_self(), SCHED_OTHER, &param))
  {
    fprintf(stderr, "Lowering priority failed!\n");
    return false;
  }
  return true;
}

int main(int argc, char* argv[])
{
  if(argc > 1 && !strcmp(argv[1], "--vision-only"))
  {
    // Enter before creating the physical application or initializing its channels.
    visionOnly = true;
    SystemCall::mute(true);
    std::fputs("K1_VISION_ONLY_V1\n", stderr);
    return runK1VisionOnly(argc - 1, argv + 1);
  }

  struct CaptureShutdown
  {
    ~CaptureShutdown() {Mark2Capture::stop();}
  } captureShutdown;
  booster::robot::ChannelSubscriber<booster_interface::msg::ButtonEventMsg> buttonEventSubscriber("rt/button_even2", &buttonEventHandler);
  booster::robot::ChannelSubscriber<booster_interface::msg::LowState> lowStateSubscriber(booster::robot::b1::kTopicLowState, &lowStateHandler);
  booster::robot::ChannelSubscriber<booster_interface::msg::RobotStatusDdsMsg> robotStatusSubscriber("rt/device_gateway", &robotStatusHandler);
  bool watchdog = false;
  {
    // Set stdout to be unbuffered.
    // This has previously been done using stdbuf, but this does not work for a 64-bit program on a 32-bit system.
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    mainThread = pthread_self();

    // Status shared with the B-Human process after forking (falls back to process-local memory).
    void* sharedMemory = mmap(nullptr, sizeof(BoosterStatus), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if(sharedMemory != MAP_FAILED)
      boosterStatus = new(sharedMemory) BoosterStatus;
    else
      fprintf(stderr, "Mapping shared memory failed, state file will lack B-Human's state!\n");

    // parse command-line arguments
    const char* bhDir = "/home/booster";

    for(int i = 1; i < argc; ++i)
      if(!strcmp(argv[i], "-c") && i + 1 < argc)
        bhDir = argv[++i];
      else if(!strcmp(argv[i], "-w"))
        watchdog = true;
      else
      {
        fprintf(stderr, "Usage: %s [-c <dir>] [-w]\n\
    -c <dir>      used bh directory (default is /home/booster)\n\
    -w            use a watchdog for crash recovery and creating trace dumps\n", argv[0]);
        exit(EXIT_FAILURE);
      }

    // avoid duplicated instances
    int fd = open("/tmp/bhuman", O_CREAT, 0600);
    if(fd == -1 || flock(fd, LOCK_EX | LOCK_NB) == -1)
    {
      fprintf(stderr, "There is already an instance of this process!\n");
      exit(EXIT_FAILURE);
    }

    // change working directory
    if(*bhDir && chdir(bhDir) != 0)
    {
      fprintf(stderr, "chdir to config directory failed!\n");
      exit(EXIT_FAILURE);
    }

    BH_TRACE_INIT("main");

    // Acquire static data, e.g. about types
    FunctionList::execute();

    const std::string name = SystemCall::getHostName();
    Settings settings(name, Constants::motionCycleTime, getRobotType(name));
    if(settings.playerNumber < 0 || settings.robotName.empty())
      return EXIT_FAILURE;
    robotType = settings.robotType;

    // Read the parameters of the main process from the BoosterProvider's configuration.
    MainParameters mainParameters;
    {
      File::setSearchPath(settings.searchPath);
      InMapFile stream("boosterProvider.cfg", ~((1u << InMap::missingAttribute) | (1u << InMap::unusedAttribute)));
      if(stream.exists())
        stream >> mainParameters;
      File::clearSearchPath();
    }

    // print status information
    printf("Hi, I am %s.\n", settings.robotName.c_str());
    printf("teamNumber %d\n", settings.teamNumber);
    printf("fieldPlayerColor %s\n", TypeRegistry::getEnumName(settings.fieldPlayerColor));
    printf("goalkeeperColor %s\n", TypeRegistry::getEnumName(settings.goalkeeperColor));
    printf("playerNumber %d\n", settings.playerNumber);
    printf("location %s\n", settings.location.c_str());
    printf("scenario %s\n", settings.scenario.c_str());
    printf("magicNumber %d\n", settings.magicNumber);

    struct Signal
    {
      const char* signalName = "/bhuman_body_connected";
      sem_t* signal;
      Signal() : signal(sem_open(signalName, O_CREAT, 0600, 0)) {}
      ~Signal() {if(signal) sem_unlink(signalName);}
    } connected;

    if(connected.signal == SEM_FAILED)
    {
      fprintf(stderr, "Creating semaphore failed!\n");
      return EXIT_FAILURE;
    }

    // the watchdog
    if(watchdog)
    {
      bhumanPid = fork();
      if(bhumanPid == -1)
        exit(EXIT_FAILURE);
    }

    if(bhumanPid)
    {
      signal(SIGTERM, sigHandlerRedirect);
      signal(SIGINT, sigHandlerRedirect);
      signal(SIGCHLD, sigHandlerIgnore);
    }

    if(!initInstance())
    {
      if(bhumanPid)
      {
        kill(bhumanPid, SIGTERM);
        sem_post(connected.signal);
      }
      return EXIT_FAILURE;
    }

    // Initialize the only instances in this process
    client.Init();
    Thread::sleep(100);
    if(settings.robotType == Settings::k1)
    {
      ledControl.Init();
      ledControlAvailable = true;
    }

    if(!watchdog || bhumanPid)
    {
      stateFileWriter.start();
      emergencyHandler.init(settings.robotType);

      // Deactivate all motors before switching to custom mode, because robot would otherwise apply previous commands.
      if(!emergencyHandler.resetMotorCommands())
      {
        fprintf(stderr, "Resetting motor commands failed!\n");
        stateFileWriter.stop();
        if(bhumanPid)
        {
          kill(bhumanPid, SIGTERM);
          sem_post(connected.signal);
        }
        return EXIT_FAILURE;
      }

      // Listen to the F1 button on the K1 or to disconnected joints on the T1.
      // The robot status also provides the battery level (both robot types).
      if(settings.robotType == Settings::k1)
      {
        buttonEventSubscriber.InitChannel();
        emergencyHandler.setState(EmergencyHandler::noEmergency);
      }
      else
        emergencyHandler.state = EmergencyHandler::emergencyReleased;
      robotStatusSubscriber.InitChannel();
      lowStateSubscriber.InitChannel();

      // Start handler for handling emergency states.
      emergencyHandler.start();

      // Wait until the handler switched to custom mode.
      const unsigned startTime = Time::getCurrentSystemTime();
      booster::robot::b1::GetModeResponse modeResponse;
      bool waitingForBody = false;
      while(Time::getTimeSince(startTime) < 60000)
      {
        Thread::sleep(100);
        if(!client.GetMode(modeResponse) && modeResponse.mode_ == booster::robot::RobotMode::kCustom)
        {
          // When booting up, custom mode might be disabled again after a while. Wait a bit.
          if(waitingForBody)
            Thread::sleep(5000);
          goto success;
        }
        else if(!waitingForBody)
        {
          SystemCall::say("Waiting for robot body");
          waitingForBody = true;
        }

        // Mark2: startup watchdog. Never received a low state, so the motors cannot have been driven.
        // Fail visibly and terminate with an error, so that systemd restarts B-Human.
        if(!emergencyHandler.hasReceivedLowState() && Time::getTimeSince(startTime) > mainParameters.noBodyConnectionTimeout)
        {
          fprintf(stderr, "No low state received within %d ms after start, terminating to be restarted.\n", mainParameters.noBodyConnectionTimeout);
          SystemCall::say("No body connection, restarting", true);
          boosterStatus->restartRequested = true;
          goto failure;
        }
      }

      SystemCall::say("Failed to connect to robot body. Terminating.");
    failure:
      waitForSpeech();
      stateFileWriter.stop();
      if(bhumanPid)
      {
        kill(bhumanPid, SIGTERM);
        sem_post(connected.signal);
      }
      return boosterStatus->restartRequested ? exitCodeRestart : EXIT_FAILURE;

    success:
      // Switch K1 back into damping mode
      if(settings.robotType == Settings::k1)
      {
        Thread::sleep(100);
        emergencyHandler.setState(EmergencyHandler::emergencyReleased);
      }
    }

    if(bhumanPid)
    {
      // Signal successful connection
      sem_post(connected.signal);

      sigset_t sigSet = {0};
      sigemptyset(&sigSet);
      sigaddset(&sigSet, SIGCHLD);
      siginfo_t sigInfo;
      const timespec timeout =
      {
        .tv_sec = 1,
        .tv_nsec = 0,
      };

      // Wait for main bhuman process to terminate
      while(!timeWhenAskedToTerminate || Time::getTimeSince(timeWhenAskedToTerminate) < 5000)
      {
        std::memset(&sigInfo, 0, sizeof(sigInfo));
        if(sigtimedwait(&sigSet, &sigInfo, &timeout) != -1 || errno == EINTR)
          break;
        else if(errno != EAGAIN)
        {
          kill(bhumanPid, SIGTERM);
          return EXIT_FAILURE;
        }
      }

      signal(SIGTERM, SIG_DFL);
      signal(SIGINT, SIG_DFL);
      signal(SIGCHLD, SIG_DFL);

      // Did B-Human terminate to be restarted? (The exit code is also checked in case the memory is not shared.)
      const bool restart = boosterStatus->restartRequested || (sigInfo.si_code == CLD_EXITED && sigInfo.si_status == exitCodeRestart);
      const int failureCode = restart ? exitCodeRestart : EXIT_FAILURE;

      // detect requested or normal exit
      bool normalExit = !run || restart || (WIFEXITED(sigInfo.si_status) && WEXITSTATUS(sigInfo.si_status) == EXIT_SUCCESS);

      // dump trace and assert trace
      if(!normalExit)
      {
        // Dump to file first, because writing to stderr may fail for various reasons.
        Assert::logDump(false, WIFSIGNALED(sigInfo.si_status) ? int(WTERMSIG(sigInfo.si_status)) : 0);
        Assert::logDump(true, WIFSIGNALED(sigInfo.si_status) ? int(WTERMSIG(sigInfo.si_status)) : 0);
      }

      // These calls are allowed even if the handlers were not started.
      stateFileWriter.stop();
      buttonEventSubscriber.CloseChannel();
      lowStateSubscriber.CloseChannel();
      robotStatusSubscriber.CloseChannel();
      emergencyHandler.stop();

      // Switch Booster back to damping mode.
      const int result = client.ChangeMode(booster::robot::RobotMode::kDamping);
      if(result)
      {
        fprintf(stderr, "Switching robot back to damping mode failed with error %d!\n", result);
        return failureCode;
      }

      // Deactivate custom LED control.
      if(ledControlAvailable)
      {
        const int result = ledControl.StopLEDLightControl();
        if(result)
        {
          fprintf(stderr, "Deactivating custom LED control failed with error %d!\n", result);
          return failureCode;
        }
      }

      // quit (with exitCodeRestart if B-Human terminated because it never got a body connection)
      if(restart)
        exit(exitCodeRestart);
      exit(WIFEXITED(sigInfo.si_status) && normalExit ? WEXITSTATUS(sigInfo.si_status) : EXIT_FAILURE);
    }

    // This part is only reachable in the main bhuman process

    // register signal handler for ctrl+c and termination signal
    signal(SIGTERM, sigHandlerShutdown);
    signal(SIGINT, sigHandlerShutdown);

    // Wait for successful connection if established by the watchdog
    if(watchdog && sem_wait(connected.signal) < 0)
      return EXIT_FAILURE;

    if(run)
    {
      if(settings.robotType == Settings::k1)
        Mark2Capture::start(std::getenv("BHUMAN_MARK2_CAPTURE_DIR"));
      bhumanStart(settings);
    }

    // settings go out of scope here, but everything that needs it later makes a copy.
  }

  while(run)
    pause();

  if(boosterStatus->restartRequested)
    waitForSpeech();

  if(robot)
    bhumanStop();

  if(!watchdog)
  {
    const int failureCode = boosterStatus->restartRequested ? exitCodeRestart : EXIT_FAILURE;

    // These calls are allowed even if the handlers were not started.
    stateFileWriter.stop();
    buttonEventSubscriber.CloseChannel();
    lowStateSubscriber.CloseChannel();
    robotStatusSubscriber.CloseChannel();
    emergencyHandler.stop();

    // Switch Booster back to damping mode.
    const int result = client.ChangeMode(booster::robot::RobotMode::kDamping);
    if(result)
    {
      fprintf(stderr, "Switching robot back to damping mode failed with error %d!\n", result);
      return failureCode;
    }

    // Deactivate custom LED control.
    if(ledControlAvailable)
    {
      const int result = ledControl.StopLEDLightControl();
      if(result)
      {
        fprintf(stderr, "Deactivating custom LED control failed with error %d!\n", result);
        return failureCode;
      }
    }
  }

  return boosterStatus->restartRequested ? exitCodeRestart : EXIT_SUCCESS;
}
