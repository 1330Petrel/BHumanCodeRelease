/**
 * @file Threads/MujocoReplay.h
 *
 * This file declares the execution unit for the MuJoCo replay thread.
 *
 * @author robocup_mujoco integration
 */

#pragma once

#include "Tools/Framework/BHExecutionUnit.h"

#include <atomic>
#include <chrono>
#include <string>

/**
 * @class MujocoReplay
 *
 * The execution unit of a thread that replays MuJoCo camera frames.  It mirrors
 * the way \c Perception frames are driven, but uses the replay provider as the
 * frame clock instead of the camera providers:
 *
 *   beforeFrame(): a new replayed frame is ready
 *   afterFrame():  advance to the next frame (and optionally pause)
 */
class MujocoReplay : public BHExecutionUnit
{
private:
  static std::string outputPath; /**< Optional BallPercept JSONL output. */
  static std::string summaryPath; /**< Replay summary written by the module thread. */
  static std::atomic<size_t> written; /**< Number of BallPercept records written. */
  static std::atomic<bool> writeFailed;
  std::chrono::steady_clock::time_point frameStarted;
  unsigned pendingModelTimestamp = 0;

public:
  /** Set the JSONL output file (empty disables writing). */
  static void setOutput(const std::string& path) {outputPath = path;}

  /**
   * File the module thread writes the replay summary to (frame count plus the
   * native camera data of the first frame).  The tool reads it after stopping
   * the thread, which is the only race-free hand-off in this framework.
   */
  static void setSummary(const std::string& path) {summaryPath = path;}

  /** Number of BallPercept records written so far (read from the main thread). */
  static size_t writtenPercepts() {return written.load();}
  static bool outputFailed() {return writeFailed.load();}
  static void markOutputFailed() {writeFailed = true;}

  bool beforeFrame() override;
  void beforeModules() override;
  bool afterFrame() override;
};

/** Finish model estimation before Color advances to the next replay frame. */
class MujocoReplayCognition : public BHExecutionUnit
{
  static std::string outputPath;
  static std::atomic<unsigned> completedTimestamp;
  unsigned lastTimestamp = 0;
  unsigned pendingTimestamp = 0;

public:
  static void setOutput(const std::string& path) {outputPath = path;}
  static unsigned lastCompletedTimestamp() {return completedTimestamp.load();}

  bool beforeFrame() override;
  void afterModules() override;
  bool afterFrame() override;
};
