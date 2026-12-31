/**
 * A replay session is prepared before the module graph starts. Only the Color
 * thread reads the manifest after startup. The driver sees progress counters.
 */
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <fstream>
#include <optional>
#include <vector>

class ReplayManifest
{
public:
  using Path = std::filesystem::path;

  struct Frame
  {
    unsigned timestamp;
    int widthPairs, height;
    float fx, fy, cx, cy;
    std::array<float, 9> rotation;
    std::array<float, 3> translation; // Camera centre in robot coordinates (mm).
    float ballRadius;
    Path image;
    std::array<float, 3> odometry{}; // mm, mm, radians
    float bodyYawRate = 0.f;
  };

  ReplayManifest(const Path& manifest, const std::vector<Path>& outputs, bool live, bool modeling, bool simulated);

  const bool live, modeling, simulated;
  std::atomic<bool> failed{false}, stopping{false};
  std::atomic<size_t> loaded{0}, provided{0}, completed{0};

  void protect(const Path& input) const;
  void initializeOutputs() const;
  bool prepareFrame();
  bool hasFrame() const { return ready; }
  const Frame& current() const { return frames.front(); }
  unsigned char* pixels() { return buffer.data(); }
  bool finished() const { return sealed && completed == loaded && loaded > 0; }
  void advance();

private:
  Path path;
  std::vector<Path> outputs;
  std::ifstream stream;
  std::streamoff offset = 0;
  std::optional<std::uintmax_t> drainLimit;
  unsigned lastTimestamp = 0;
  int widthPairs = 0, height = 0;
  std::atomic<bool> sealed{false};
  std::deque<Frame> frames;
  std::vector<unsigned char> buffer;
  bool ready = false;
  void scan();
  void append(const std::string& row);
};
