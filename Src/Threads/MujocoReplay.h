/**
 * @file Threads/MujocoReplay.h
 * Execution units for the headless MuJoCo camera replay.
 *
 * @author robocup_mujoco integration
 */

#pragma once

#include "Tools/Framework/BHExecutionUnit.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <iosfwd>
#include <optional>
#include <string>

class Blackboard;

/** One camera frame at a time, optionally awaiting feedback from Cognition. */
class MujocoReplay : public BHExecutionUnit
{
public:
  using Record = void (*)(const Blackboard&, unsigned);
  using Report = void (*)(std::ostream&, const Blackboard&);

  static void setOutput(const std::string& path) {outputPath = path;}
  /** Live reports the first exposure, offline reports the last. */
  static void setSummary(const std::string& path) {summaryPath = path;}
  /** Configure before starting either thread. The optional report writes the opening brace and a comma-terminated prefix. */
  static void setObserver(Record record, Report report);

  static std::size_t writtenPercepts() {return written.load();}
  static bool outputFailed() {return writeFailed.load();}
  static void markOutputFailed() {writeFailed = true;}

  bool beforeFrame() override;
  void beforeModules() override;
  void afterModules() override;
  bool afterFrame() override;

private:
  inline static std::string outputPath;
  inline static std::string summaryPath;
  inline static std::atomic<std::size_t> written{0};
  inline static std::atomic<bool> writeFailed{false};

  std::chrono::steady_clock::time_point frameStarted;
  unsigned pendingModelTimestamp = 0;
};

/** Publish completion only after the estimate is written and feedback has been sent. */
class MujocoReplayCognition : public BHExecutionUnit
{
public:
  static void setOutput(const std::string& path) {outputPath = path;}
  static void setSeed(unsigned seed) {initialSeed = seed;}
  static std::size_t writtenEstimates() {return written.load();}
  static unsigned lastCompletedTimestamp() {return completedTimestamp.load();}

  bool beforeFrame() override;
  void afterModules() override;
  bool afterFrame() override;

private:
  inline static std::string outputPath;
  inline static std::optional<unsigned> initialSeed;
  inline static std::atomic<std::size_t> written{0};
  inline static std::atomic<unsigned> completedTimestamp{0};
  unsigned lastTimestamp = 0;
  unsigned pendingTimestamp = 0;
};
