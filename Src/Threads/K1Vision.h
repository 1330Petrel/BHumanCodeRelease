#pragma once

#include "Tools/Framework/BHExecutionUnit.h"
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>

class K1VisionColor : public BHExecutionUnit
{
public:
  static bool openOutputs(const std::filesystem::path& session);
  static bool closeOutputs();
  static std::size_t writtenFrames() {return written.load();}
  static bool failed() {return writeFailed.load();}
  static void fail() {writeFailed = true;}

  bool beforeFrame() override;
  void beforeModules() override;
  void afterModules() override;
  bool afterFrame() override;

private:
  static std::ofstream percepts;
  static std::ofstream detections;
  static std::atomic<std::size_t> written;
  static std::atomic<bool> writeFailed;
  std::uint64_t startNs = 0;
  unsigned pendingTimestamp = 0;
};

class K1VisionCognition : public BHExecutionUnit
{
public:
  static bool openOutput(const std::filesystem::path& session);
  static bool closeOutput();
  static unsigned lastCompletedTimestamp() {return completedTimestamp.load();}
  static std::size_t writtenFrames() {return written.load();}

  bool beforeFrame() override;
  void beforeModules() override;
  void afterModules() override;
  bool afterFrame() override;

private:
  static std::ofstream estimates;
  static std::atomic<unsigned> completedTimestamp;
  static std::atomic<std::size_t> written;
  std::uint64_t startNs = 0;
  unsigned lastTimestamp = 0;
  unsigned pendingTimestamp = 0;
};
