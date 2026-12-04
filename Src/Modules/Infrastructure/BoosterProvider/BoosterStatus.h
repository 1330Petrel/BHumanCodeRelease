/**
 * @file BoosterStatus.h
 *
 * Mark2: Status shared between the main (watchdog) process in Src/Apps/Booster/Main.cpp and the
 * B-Human process (BoosterProvider). Main.cpp maps it into anonymous shared memory before it forks,
 * so both processes access the same instance (without the watchdog, it is just ordinary memory).
 * Only lock-free atomics are used, so neither process ever waits for the other. The main process
 * writes /dev/shm/bhuman-state from it (see StateFileWriter in Main.cpp).
 */

#pragma once

#include <atomic>
#include <string>

#ifdef TARGET_ROBOT
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <cstring>
#endif

struct BoosterStatus
{
  /** The state of the connection to the body (key "control" in /dev/shm/bhuman-state). */
  enum Control : int
  {
    starting,
    noLowState,
    jointsMissing,
    noModeService,
    boosterHasControl,
    holdF1,
    ready, /**< B-Human has the body, unstiff, waiting for stand. */
    active, /**< B-Human drives the motors. */
    numOfControls
  };

  /**
   * The name of a control state as written to the state file.
   * @param control The control state.
   * @return Its name.
   */
  static const char* getName(int control)
  {
    static const char* names[numOfControls] =
    {
      "starting", "no-low-state", "joints-missing", "no-mode-service", "booster-has-control", "hold-f1", "ready", "active"
    };
    return control >= 0 && control < numOfControls ? names[control] : "starting";
  }

  // Written by the B-Human process (BoosterProvider).
  std::atomic<unsigned> heartbeat{0}; /**< Incremented in every motion frame. 0: B-Human process not running yet. */
  std::atomic<int> control{starting}; /**< The control state as seen by the B-Human process. */
  std::atomic<int> motionPhase{-1}; /**< The MotionPhase::Type executed. -1: unknown. */
  std::atomic<int> playerState{-1}; /**< The GameState::PlayerState. -1: unknown. */
  std::atomic<bool> restartRequested{false}; /**< B-Human never got a body connection and terminates to be restarted. */

  // Written by the main process.
  std::atomic<int> batteryPercent{-1}; /**< Battery state of charge in percent. -1: unknown. */
  std::atomic<bool> boosterRefusing{false}; /**< Booster keeps refusing to switch to the custom mode. */
  std::atomic<unsigned> wirelessAddressVersion{0}; /**< Sequence lock for wirelessAddress: odd while written, 0: never written. */
  std::atomic<char> wirelessAddress[16] = {}; /**< The IPv4 address of the Wi-Fi interface (zero-terminated, empty if none). */

  /**
   * Publishes the Wi-Fi address (only called by the main process).
   * @param address The address or an empty string.
   */
  void publishWirelessAddress(const std::string& address)
  {
    const unsigned version = wirelessAddressVersion.load(std::memory_order_relaxed);
    wirelessAddressVersion.store(version + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for(size_t i = 0; i < sizeof(wirelessAddress); ++i)
      wirelessAddress[i].store(i < address.size() && i + 1 < sizeof(wirelessAddress) ? address[i] : '\0', std::memory_order_relaxed);
    wirelessAddressVersion.store(version + 2, std::memory_order_release);
  }

  /**
   * Reads the Wi-Fi address published by the main process.
   * @param address The address read (empty if there is none).
   * @return Was an address published and could be read consistently?
   */
  bool getPublishedWirelessAddress(std::string& address) const
  {
    for(int attempt = 0; attempt < 3; ++attempt)
    {
      const unsigned version = wirelessAddressVersion.load(std::memory_order_acquire);
      if(!version)
        return false;
      if(version & 1)
        continue;
      char buffer[sizeof(wirelessAddress)];
      for(size_t i = 0; i < sizeof(buffer); ++i)
        buffer[i] = wirelessAddress[i].load(std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_acquire);
      if(wirelessAddressVersion.load(std::memory_order_relaxed) == version)
      {
        buffer[sizeof(buffer) - 1] = '\0';
        address = buffer;
        return true;
      }
    }
    return false;
  }

  /**
   * Determines the IPv4 address of the wireless interface (name starts with "wl").
   * @return The address or an empty string if there is none.
   */
  static std::string getWirelessAddress()
  {
    std::string address;
#ifdef TARGET_ROBOT
    ifaddrs* interfaces;
    if(!getifaddrs(&interfaces))
    {
      for(const ifaddrs* i = interfaces; i && address.empty(); i = i->ifa_next)
        if(i->ifa_addr && i->ifa_addr->sa_family == AF_INET && i->ifa_name && !std::strncmp(i->ifa_name, "wl", 2))
        {
          char buffer[INET_ADDRSTRLEN];
          if(inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in*>(i->ifa_addr)->sin_addr, buffer, sizeof(buffer)))
            address = buffer;
        }
      freeifaddrs(interfaces);
    }
#endif
    return address;
  }
};
