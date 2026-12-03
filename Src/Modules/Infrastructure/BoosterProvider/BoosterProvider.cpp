/**
 * @file BoosterProvider.cpp
 *
 * This file implements a module that connects to the Booster robot.
 * In playDead, the damping mode is commanded. In any other case,
 * the custom mode is used. When waiting for a connection to the
 * robot, the custom mode is requested as well, because the robot
 * seems to accept the damping mode when it is not completely ready.
 *
 * @author Thomas Röfer
 */

#include "BoosterProvider.h"
#include "BoosterStatus.h"
#include "Framework/Settings.h"
#include "Platform/File.h"
#include "Platform/SystemCall.h"
#include "Platform/Time.h"
#ifdef TARGET_ROBOT
#include "Tools/Debugging/Mark2Capture.h"
#include "Tools/Debugging/Mark2CaptureGraph.h"
#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <linux/input.h>
#include <unistd.h>
#include <booster/robot/device/light/light_control_client.hpp>
#endif

MAKE_MODULE(BoosterProvider);

// Use instances initialized in main function
#ifdef TARGET_ROBOT
namespace Main
{
  extern booster::robot::b1::B1LocoClient client;
  extern booster::robot::light::LightControlClient ledControl;
  extern BoosterStatus* boosterStatus;
  void requestRestart();
}
using namespace Main;
#endif

thread_local BoosterProvider* BoosterProvider::theInstance = nullptr;

BoosterProvider::BoosterProvider()
#ifdef TARGET_ROBOT
  : lowCmdPublisher(booster::robot::b1::kTopicJointCtrl),
    buttonEventSubscriber("rt/button_even2", [this](const void* msg)
      {buttonEventHandler(*reinterpret_cast<const booster_interface::msg::ButtonEventMsg*>(msg));}),
    lowStateSubscriber(booster::robot::b1::kTopicLowState, [this](const void* msg)
      {lowStateHandler(*reinterpret_cast<const booster_interface::msg::LowState*>(msg));}),
    remoteControllerStateSubscriber("rt/remote_controller_stat2", [this](const void* msg)
      {remoteControllerStateHandler(*reinterpret_cast<const booster_interface::msg::RemoteControllerState*>(msg));}),
    robotStatusSubscriber("rt/device_gateway", [this](const void* msg)
      {robotStatusHandler(*reinterpret_cast<const booster_interface::msg::RobotStatusDdsMsg*>(msg));})
#endif
{
  theInstance = this;
#ifdef TARGET_ROBOT
  lowCmdPublisher.InitChannel();
  lowStateSubscriber.InitChannel();
  remoteControllerStateSubscriber.InitChannel();
  robotStatusSubscriber.InitChannel();
  lowCmd.cmd_type(booster_interface::msg::SERIAL);
  lowCmd.motor_cmd(std::vector<booster_interface::msg::MotorCmd>(jointMapping.size()));
  systemSensorData.emergencyMode = true;
  connectedJoints = lowCmd.motor_cmd().size();
  if(Global::getSettings().robotType == Settings::k1)
  {
    buttonEventSubscriber.InitChannel();

    // Force to set LEDs at least once.
    ledState.r = 1;
  }
  startTime = std::max(1u, Time::getRealSystemTime());
  start(this, &BoosterProvider::dampingModeHandler);

  char zoneTemperaturePath[] = "/sys/devices/virtual/thermal/thermal_zone0/temp";
  for(size_t i = 0; i < numOfThermalZones; ++i)
  {
    zoneTemperatureFiles[i] = ::open(zoneTemperaturePath, O_RDONLY);
    ASSERT(zoneTemperatureFiles[i] >= 0);
    ++zoneTemperaturePath[41];
  }
#endif
}

BoosterProvider::~BoosterProvider()
{
#ifdef TARGET_ROBOT
  stop();
  for(size_t i = 0; i < numOfThermalZones; ++i)
    close(zoneTemperatureFiles[i]);
  if(Global::getSettings().robotType == Settings::k1)
    buttonEventSubscriber.CloseChannel();
  robotStatusSubscriber.CloseChannel();
  remoteControllerStateSubscriber.CloseChannel();
  lowStateSubscriber.CloseChannel();
  lowCmdPublisher.CloseChannel();
#endif
  theInstance = nullptr;
}

void BoosterProvider::update([[maybe_unused]] KeyStates& theKeyStates)
{
#ifdef TARGET_ROBOT
  {
    SYNC;
    theKeyStates = buttonKeyStates;
  }

  FOREACH_ENUM(KeyStates::Key, key)
    theKeyStates.pressed[key] |= joystickKeyStates.pressed[key];

  // Overlay provided key states with press of F1 in emergency mode to force switch to playDead.
  if(systemSensorData.emergencyMode && (!theMotionInfo.isMotion(MotionPhase::playDead) || theMotionRequest.motion != MotionRequest::playDead))
    theKeyStates.pressed[KeyStates::f1] = true;
#endif
}

void BoosterProvider::update(SystemSensorData& theSystemSensorData)
{
#ifdef TARGET_ROBOT
  if(theFrameInfo.getTimeSince(timeWhenTemperatureRead) >= timeBetweenTemperatureUpdates)
  {
    theSystemSensorData.cpuTemperature = readTemperature(0);
    theSystemSensorData.gpuTemperature = readTemperature(1);
    timeWhenTemperatureRead = theFrameInfo.time;
  }
#endif

  SYNC;
  theSystemSensorData.batteryLevel = systemSensorData.batteryLevel;
  theSystemSensorData.emergencyMode = systemSensorData.emergencyMode;
}

#ifdef TARGET_ROBOT
void BoosterProvider::buttonEventHandler(const booster_interface::msg::ButtonEventMsg& buttonEvent)
{
  const booster_interface::msg::ButtonEventType event = buttonEvent.event();
  if(event == booster_interface::msg::PRESS_DOWN || event == booster_interface::msg::PRESS_UP)
  {
    const int button = buttonEvent.button();
    SYNC;
    buttonKeyStates.pressed[button == 2 ? KeyStates::walk
                                   : button == 1 ? KeyStates::stand
                                   : KeyStates::f1] = event == booster_interface::msg::PRESS_DOWN;
  }
}

namespace
{
  void traceLowState(const booster_interface::msg::LowState& lowState, unsigned bhumanMs, uint64_t timeNs)
  {
    const auto& serial = lowState.motor_state_serial();
    const auto& parallel = lowState.motor_state_parallel();
    const auto& imu = lowState.imu_state();
    std::string fields = "\"source_ns\":null,\"bhuman_ms\":" + std::to_string(bhumanMs);
    const auto array = [&fields](const char* name, size_t size, auto value)
    {
      fields += ",\"";
      fields += name;
      fields += "\":[";
      for(size_t i = 0; i < size; ++i)
      {
        if(i)
          fields += ',';
        fields += Mark2Capture::number(value(i));
      }
      fields += ']';
    };
    array("q_rad", serial.size(), [&](size_t i) { return serial[i].q(); });
    array("dq_rad_s", serial.size(), [&](size_t i) { return serial[i].dq(); });
    array("tau_nm", serial.size(), [&](size_t i) { return parallel[i].tau_est(); });
    array("gyro", 3, [&](size_t i) { return imu.gyro()[i]; });
    array("acc", 3, [&](size_t i) { return imu.acc()[i]; });
    array("rpy", 3, [&](size_t i) { return imu.rpy()[i]; });
    Mark2Capture::event("low_state", 0, fields, timeNs);
  }
}

void BoosterProvider::lowStateHandler(const booster_interface::msg::LowState& lowState)
{
  const uint64_t captureTime = Mark2Capture::enabled() ? Mark2Capture::monotonicNs() : 0;
  // During termination, the low state might be empty
  if(lowState.motor_state_serial().size() != jointMapping.size() ||
     lowState.motor_state_parallel().size() != jointMapping.size())
  {
    if(captureTime)
      Mark2Capture::event("low_state_rejected", 0,
                          "\"serial_joint_count\":" + std::to_string(lowState.motor_state_serial().size()) +
                          ",\"parallel_joint_count\":" + std::to_string(lowState.motor_state_parallel().size()),
                          captureTime);
    return;
  }

  unsigned bhumanMs;
  {
    SYNC;
    for(size_t joint = 0; joint < lowState.motor_state_serial().size(); ++joint)
    {
      const size_t index = jointMapping[joint];
      ASSERT(index != Joints::numOfJoints); // This is not reported correctly, because this thread has no BH_TRACE_INIT
      jointSensorData.angles[index] = lowState.motor_state_serial()[joint].q();
      jointSensorData.velocity[index] = lowState.motor_state_serial()[joint].dq();
      jointSensorData.torque[index] = lowState.motor_state_parallel()[joint].tau_est();
      const unsigned char temperature = lowState.motor_state_parallel()[joint].temperature();
      jointSensorData.temperatures[index] = temperature;
      jointSensorData.status[index] = temperature < minHot ?  JointSensorData::regular
                                      : temperature < minVeryHot ? JointSensorData::hot
                                      : temperature < minCriticallyHot ? JointSensorData::veryHot
                                      : JointSensorData::criticallyHot;
    }

    if(!armPositionsOK)
    {
      if(!shoulderPitchRangeAtStart.isInside(jointSensorData.angles[Joints::lShoulderPitch]) || !shoulderPitchRangeAtStart.isInside(jointSensorData.angles[Joints::rShoulderPitch]))
      {
        if(theFrameInfo.getTimeSince(armPositionWarning) > armsWarningTime)
        {
          armPositionWarning = theFrameInfo.time;
          SystemCall::playSound("siren.wav", true);
          SystemCall::say("Wrong Arm Position");
          if(!shoulderPitchRangeAtStart.isInside(jointSensorData.angles[Joints::lShoulderPitch]))
            SystemCall::say("Left Arm");
          if(!shoulderPitchRangeAtStart.isInside(jointSensorData.angles[Joints::rShoulderPitch]))
            SystemCall::say("Right Arm");
        }
      }
      else
      {
        armPositionsOK = true;
        if(armPositionWarning != 0)
          SystemCall::say("Arms are correct");
      }
    }

    inertialSensorData.gyro = {lowState.imu_state().gyro()[0], lowState.imu_state().gyro()[1], lowState.imu_state().gyro()[2]};
    inertialSensorData.acc = {lowState.imu_state().acc()[0], lowState.imu_state().acc()[1], lowState.imu_state().acc()[2]};
    inertialSensorData.angle = {lowState.imu_state().rpy()[0], lowState.imu_state().rpy()[1], lowState.imu_state().rpy()[2]};

    jointSensorData.timestamp = Time::getRealSystemTime();
    bhumanMs = jointSensorData.timestamp;
    frameDataSignal.post();
  }
  if(captureTime)
    traceLowState(lowState, bhumanMs, captureTime);
}

void BoosterProvider::remoteControllerStateHandler(const booster_interface::msg::RemoteControllerState& remoteControllerState)
{
  SYNC;
  if(remoteControllerState.event() == booster::robot::b1::REMOVE)
    joystickState = JoystickState();
  else
  {
    joystickState.axes[0] = -remoteControllerState.lx();
    joystickState.axes[1] = -remoteControllerState.ly();
    joystickState.axes[2] = -remoteControllerState.rx();
    joystickState.axes[3] = -remoteControllerState.ry();
    joystickState.axes[6] = (remoteControllerState.hat_l() || remoteControllerState.hat_lu() || remoteControllerState.hat_ld() ? 1.f : 0.f)
                          - (remoteControllerState.hat_r() || remoteControllerState.hat_ru() || remoteControllerState.hat_rd() ? 1.f : 0.f);
    joystickState.axes[7] = (remoteControllerState.hat_u() || remoteControllerState.hat_lu() || remoteControllerState.hat_ru() ? 1.f : 0.f)
                          - (remoteControllerState.hat_d() || remoteControllerState.hat_ld() || remoteControllerState.hat_rd() ? 1.f : 0.f);
    joystickState.buttons = (remoteControllerState.x() ? 1 : 0)       // X
                          | (remoteControllerState.a() ? 2 : 0)       // A
                          | (remoteControllerState.b() ? 4 : 0)       // B
                          | (remoteControllerState.y() ? 8 : 0)       // Y
                          | (remoteControllerState.lb() ? 16 : 0)     // left shoulder
                          | (remoteControllerState.rb() ? 32 : 0)     // right shoulder
                          | (remoteControllerState.lt() ? 64 : 0)     // left trigger
                          | (remoteControllerState.rt() ? 128 : 0)    // right trigger
                          | (remoteControllerState.back() ? 256 : 0)  // -
                          | (remoteControllerState.start() ? 512 : 0) // +
                          | (remoteControllerState.ls() ? 1024 : 0)   // left stick
                          | (remoteControllerState.rs() ? 2048 : 0);  // right right
    joystickState.valid = true;
  }
}

void BoosterProvider::update(JoystickState& theJoystickState)
{
  SYNC;
  theJoystickState = joystickState;
  joystickKeyStates.pressed.fill(false);
  if(theJoystickState.pressed(rtButtonCode))
  {
    for(const ButtonMapping& buttonMapping : buttonMappings)
      joystickKeyStates.pressed[buttonMapping.key] |= theJoystickState.pressed(buttonMapping.code);
  }
}

void BoosterProvider::update(DampingState& theDampingState)
{
  theDampingState.isDamping = robotMode != booster::robot::RobotMode::kCustom;
}

void BoosterProvider::robotStatusHandler(const booster_interface::msg::RobotStatusDdsMsg& robotStatus)
{
  SYNC;

  // Mark2: The state of charge (in %) of the first battery reporting one. Right after start, Booster reports
  // soc = 0 until the BMS value arrived. This is treated as unknown (SensorData::off), not as empty.
  const std::vector<booster_interface::msg::RobotDdsBatteryStatus>& batteryStatuses = robotStatus.battery_vec();
  const auto battery = std::find_if(batteryStatuses.begin(), batteryStatuses.end(),
                                    [](const booster_interface::msg::RobotDdsBatteryStatus& battery) {return battery.soc() > 0.f;});
  if(battery != batteryStatuses.end())
  {
    systemSensorData.batteryLevel = std::min(battery->soc(), 100.f) * 0.01f;
    if(!batterySourceLogged)
    {
      std::printf("BoosterProvider: battery level from rt/device_gateway battery_vec[%d].soc: %.1f%%\n",
                  static_cast<int>(battery - batteryStatuses.begin()), battery->soc());
      batterySourceLogged = true;
    }
  }
  else if(!batteryUnknownLogged && !batterySourceLogged)
  {
    if(batteryStatuses.empty())
      std::printf("BoosterProvider: battery level unknown, rt/device_gateway has no battery_vec entries\n");
    else
      std::printf("BoosterProvider: battery level unknown, rt/device_gateway battery_vec[0] soc %.1f, voltage %.2f V\n",
                  batteryStatuses.front().soc(), batteryStatuses.front().voltage());
    batteryUnknownLogged = true;
  }

  connectedJoints = 0;
  for(const booster_interface::msg::RobotDdsJointStatus& joint : robotStatus.joint_vec())
    if(joint.is_connected())
      ++connectedJoints;
}

void BoosterProvider::dampingModeHandler()
{
  booster::robot::b1::GetModeResponse modeResponse;
  int failedGetMode = 0;
  while(isRunning())
  {
    sleep(10);
    if(client.GetMode(modeResponse))
    {
      SYNC;
      if(++failedGetMode >= failedGetModeThreshold)
        robotMode = booster::robot::RobotMode::kUnknown;
    }
    else
    {
      SYNC;
      robotMode = modeResponse.mode_;
      failedGetMode = 0;
    }
  }
}

float BoosterProvider::readTemperature(const size_t zone) const
{
  char buffer[8];
  ssize_t length = ::pread(zoneTemperatureFiles[zone], buffer, 8, 0);
  if(length > 1)
  {
    ASSERT(buffer[length - 1] == '\n');
    return static_cast<float>(std::atoi(buffer)) / 1000.f;
  }
  else
    return SensorData::off;
}
#else
void BoosterProvider::update(JoystickState& theJoystickState)
{
  SYNC;
  theJoystickState = joystickState;
}

void BoosterProvider::update(DampingState& theDampingState)
{
  theDampingState.isDamping = false;
}
#endif

void BoosterProvider::waitForFrameData()
{
  if(theInstance)
    theInstance->waitForFrameData2();
}

void BoosterProvider::waitForFrameData2()
{
#ifdef TARGET_ROBOT
  bool lowStateReceived = false;
  if(frameDataSignal.wait(maxDelayForFrameData))
  {
    while(frameDataSignal.tryWait());
    lowStateReceived = true;
  }

  size_t connectedJoints;
  booster::robot::RobotMode robotMode;
  {
    SYNC; // both values are set in other threads
    connectedJoints = this->connectedJoints;
    robotMode = this->robotMode;
  }

  bool canLeaveEmergencyMode = false;

  const bool emergencyDetected = !connectedJoints || !lowStateReceived
                                 || robotMode != booster::robot::RobotMode::kCustom;
  if(!systemSensorData.emergencyMode && emergencyDetected)
  {
    if(!connectedJoints)
      SystemCall::say("Emergency, no joints", true);
    else if(!lowStateReceived)
      SystemCall::say("Emergency, no low state", true);
    else if(robotMode == booster::robot::RobotMode::kUnknown)
      SystemCall::say("Emergency, no robot mode", true);
    else
      SystemCall::say("Emergency", true);
    systemSensorData.emergencyMode = true;
  }
  else if(systemSensorData.emergencyMode && !emergencyDetected && connectedJoints == lowCmd.motor_cmd().size())
  {
    // Only leave emergency mode if the motion request is play dead and the requested stiffness is zero for all joints.
    canLeaveEmergencyMode = theMotionInfo.isMotion(MotionPhase::playDead) && theMotionRequest.motion == MotionRequest::playDead;
    for(size_t joint = 0; joint < lowCmd.motor_cmd().size(); ++joint)
    {
      const size_t index = jointMapping[joint];
      ASSERT(index != Joints::numOfJoints);
      if(theJointRequest.angles[index] != SensorData::off && theJointRequest.stiffnessData.stiffnesses[index] > 0)
        canLeaveEmergencyMode = false;
    }
    if(canLeaveEmergencyMode)
    {
      // Real state: low state received, all joints connected, Booster confirmed B-Human's custom mode,
      // body unstiff. Holding the stand button works from now on.
      SystemCall::say("Ready for stand", true);
      std::printf("BoosterProvider: body under B-Human control, ready for stand\n");
      systemSensorData.emergencyMode = false;
    }
  }

  // While in emergency (also right after start), announce the real state:
  // - B-Human is connected to the body (low state, all joints) and Booster is in damping: "Hold F1 for control".
  // - Otherwise, after 8 s, say what is missing.
  const bool connectedAndDamping = lowStateReceived && connectedJoints == lowCmd.motor_cmd().size()
                                   && robotMode == booster::robot::RobotMode::kDamping;
  if(!systemSensorData.emergencyMode)
  {
    emergencySince = 0;
    emergencyReasonSaid = false;
    holdF1Said = false;
  }
  else if(!emergencySince)
    emergencySince = std::max(1u, Time::getRealSystemTime());
  else if(connectedAndDamping)
  {
    if(!holdF1Said)
    {
      SystemCall::say("Hold F1 for control", true);
      std::printf("BoosterProvider: connected to body, Booster in damping, hold F1 for control\n");
      holdF1Said = true;

      // The robot has finished booting now. Tell once per start how to reach it.
      if(!wirelessAddressSaid)
      {
        sayWirelessAddress();
        wirelessAddressSaid = true;
      }
    }
  }
  else if(!emergencyReasonSaid && !holdF1Said && Time::getRealTimeSince(emergencySince) > 8000)
  {
    const char* reason = !lowStateReceived ? "Not ready, no low state"
                         : connectedJoints != lowCmd.motor_cmd().size() ? "Not ready, joints missing"
                         : robotMode == booster::robot::RobotMode::kUnknown ? "Not ready, no mode service"
                         : robotMode != booster::robot::RobotMode::kCustom ? "Not ready, Booster has control"
                         : "Not ready, waiting for body";
    SystemCall::say(reason, true);
    std::printf("BoosterProvider: %s (joints %zu/%zu, low state %d, mode %d)\n", reason, connectedJoints,
                lowCmd.motor_cmd().size(), lowStateReceived ? 1 : 0, static_cast<int>(robotMode));
    emergencyReasonSaid = true;
  }

  // Mark2: startup watchdog. If the body never sent a low state since start (e.g. DDS discovery
  // failed while Booster restarted its services), B-Human can never control the robot. Fail
  // visibly and terminate, so that systemd restarts it. Never done once a low state was received,
  // i.e. the motors cannot have been driven by this process.
  if(lowStateReceived)
    lowStateEverReceived = true;
  else if(!lowStateEverReceived && !restartRequested && Time::getRealTimeSince(startTime) > noBodyConnectionTimeout)
  {
    std::printf("BoosterProvider: no low state received within %d ms after start, terminating to be restarted\n", noBodyConnectionTimeout);
    SystemCall::say("No body connection, restarting", true);
    restartRequested = true;
    requestRestart();
  }

  publishStatus(lowStateReceived, connectedJoints, robotMode);
#else
  Thread::yield();
#endif
}

#ifdef TARGET_ROBOT
void BoosterProvider::publishStatus(bool lowStateReceived, size_t connectedJoints, booster::robot::RobotMode robotMode)
{
  BoosterStatus::Control control = BoosterStatus::starting;
  if(!systemSensorData.emergencyMode)
  {
    control = BoosterStatus::ready;
    for(size_t joint = 0; joint < lowCmd.motor_cmd().size(); ++joint)
    {
      const size_t index = jointMapping[joint];
      if(theJointRequest.angles[index] != SensorData::off && theJointRequest.stiffnessData.stiffnesses[index] > 0)
        control = BoosterStatus::active;
    }
  }
  else if(!lowStateReceived)
    control = lowStateEverReceived || Time::getRealTimeSince(startTime) > 8000 ? BoosterStatus::noLowState : BoosterStatus::starting;
  else if(connectedJoints != lowCmd.motor_cmd().size())
    control = BoosterStatus::jointsMissing;
  else if(robotMode == booster::robot::RobotMode::kUnknown)
    control = BoosterStatus::noModeService;
  else if(robotMode == booster::robot::RobotMode::kDamping)
    control = BoosterStatus::holdF1;
  else if(robotMode != booster::robot::RobotMode::kCustom)
    control = BoosterStatus::boosterHasControl;

  boosterStatus->control.store(control, std::memory_order_relaxed);
  boosterStatus->motionPhase.store(static_cast<int>(theMotionInfo.executedPhase), std::memory_order_relaxed);
  boosterStatus->playerState.store(static_cast<int>(theGameState.playerState), std::memory_order_relaxed);
  boosterStatus->heartbeat.fetch_add(1, std::memory_order_release);
}

void BoosterProvider::sayWirelessAddress()
{
  // The main process determines the address every 5 s, so that the motion thread does not have to.
  // Only if it could not be read from there (e.g. no shared memory), it is determined here.
  std::string address;
  if(!boosterStatus->getPublishedWirelessAddress(address))
    address = BoosterStatus::getWirelessAddress();
  if(address.empty())
  {
    std::printf("BoosterProvider: no Wi-Fi address\n");
    return;
  }
  std::printf("BoosterProvider: Wi-Fi address %s\n", address.c_str());

  // Spell it out so that the speech synthesis does not read the parts as numbers.
  static const char* digits[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
  std::string text = "Wireless address";
  for(const char c : address)
    if(c >= '0' && c <= '9')
      text += std::string(" ") + digits[c - '0'];
    else if(c == '.')
      text += ", dot,";
  SystemCall::say(text.c_str(), true);
}
#endif

void BoosterProvider::finishFrame()
{
  if(theInstance)
    theInstance->finishFrame2();
}

void BoosterProvider::finishFrame2()
{
  DEBUG_RESPONSE("module:BoosterProvider:segfault") *static_cast<volatile char*>(nullptr) = 0;

#ifdef TARGET_ROBOT
  ASSERT(lowCmd.motor_cmd().size() == jointMapping.size());
  FOREACH_ENUM(JointStiffnessMapping::Type, type)
    ASSERT(lowCmd.motor_cmd().size() <= theMotorParameters.controlParameters[type].size());
  for(size_t joint = 0; joint < lowCmd.motor_cmd().size(); ++joint)
  {
    booster_interface::msg::MotorCmd& motorCmd = lowCmd.motor_cmd()[joint];
    const size_t index = jointMapping[joint];
    ASSERT(index != Joints::numOfJoints);
    if(systemSensorData.emergencyMode
       || theJointRequest.angles[index] == SensorData::off
       || theJointRequest.stiffnessData.stiffnesses[index] <= 0)
    {
      motorCmd.q(jointSensorData.angles[index]);
      motorCmd.kp(0.f);
      motorCmd.kd(theMotorParameters.dDamping[index]);
      motorCmd.tau(0.f);
    }
    else if(!theJointRequest.isTorqueControl || index == Joints::headYaw || index == Joints::headPitch)
    {
      motorCmd.q(theJointRequest.angles[index] + theJointCalibration.offsets[index]);
      const float stiffness = Rangef::ZeroOneRange().limit(theJointRequest.stiffnessData.stiffnesses[index] * 0.01f);
      motorCmd.kp(theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].p * stiffness);
      motorCmd.kd(theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].d * stiffness);
      motorCmd.tau(0.f);
      if(index == Joints::headPitch)
      {
        const Angle headDiff = std::max(0.f, theJointRequest.angles[index] + theJointCalibration.offsets[index] - startHeadPitchTorque);
        motorCmd.tau(Rangef(-theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].maxTorque * stiffness, theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].maxTorque * stiffness).limit(headDiff * headPitchTorqueDiff * theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].p * stiffness));
      }
    }
    else
    {
      motorCmd.q(jointSensorData.angles[index]);
      const float stiffness = Rangef::ZeroOneRange().limit(theJointRequest.stiffnessData.stiffnesses[index] * 0.01f);
      motorCmd.kp(0.f);
      motorCmd.kd(theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].d * stiffness);
      motorCmd.tau(Rangef(-theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].maxTorque, theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].maxTorque).limit((theJointRequest.angles[index] + theJointCalibration.offsets[index] - jointSensorData.angles[index]) * theMotorParameters.controlParameters[theJointRequest.jointStiffnessMapping][index].p * stiffness));
    }
    motorCmd.weight(1.f);
  }

  const uint64_t captureFrame = Mark2CaptureGraph::firstMotionRequestFrame();
  const uint64_t beforeSubmit = captureFrame ? Mark2Capture::monotonicNs() : 0;
  const bool submitted = lowCmdPublisher.Write(&lowCmd);
  if(captureFrame)
  {
    const uint64_t returned = Mark2Capture::monotonicNs();
    Mark2Capture::event("lowcmd_submit", captureFrame,
                        "\"returned_ns\":" + std::to_string(returned) +
                        ",\"ok\":" + (submitted ? "true" : "false") +
                        ",\"emergency_mode\":" + (systemSensorData.emergencyMode ? "true" : "false"),
                        beforeSubmit);
  }
  VERIFY(submitted);

  if(Global::getSettings().robotType == Settings::k1)
  {
    if(!systemSensorData.emergencyMode)
    {
      const bool on = (jointSensorData.timestamp / 400 & 1) == 1;
      const bool fastOn = (jointSensorData.timestamp / 80 & 1) == 0;
      bool changed = false;
      FOREACH_ENUM(LEDRequest::LED, led)
      {
        const LEDRequest::State state = theLEDRequest.ledStates[led];
        const uint8_t newValue = state == LEDRequest::on
        || (state == LEDRequest::blinking && on)
        || (state == LEDRequest::fastBlinking && fastOn)
        ? 255
        : state == LEDRequest::half
        || (state == LEDRequest::halfBlinking && on)
        || (state == LEDRequest::halfFastBlinking && fastOn)? 128 : 0;
        uint8_t& value = (&ledState.r)[led];
        if(newValue != value)
        {
          value = newValue;
          changed = true;
        }
      }
      if(changed)
        VERIFY(!ledControl.SetLEDLightColor(ledState.r, ledState.g, ledState.b));
    }
    else if(ledState.r != 1)
    {
      ledControl.StopLEDLightControl();
      ledState.r = 1;
    }
  }
#endif
}
