/**
 * Optional pre-filter evidence shared by the two headless entry points.
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <span>

class PerceptorDiagnostics
{
  using Clock = std::chrono::steady_clock;
  inline static std::atomic_bool failure{false};
  std::ofstream out;
  Clock::time_point start;
  uint64_t inputHash = 0, outputHash = 0;

public:
  explicit PerceptorDiagnostics(const char* output) : out(output, std::ios::app)
  {}

  static bool failed() { return failure.load(); }

  static bool fail(const char* message)
  {
    if(!failure.exchange(true))
      std::fprintf(stderr, "RobotBallPerceptor: %s\n", message);
    return false;
  }

  static float replayRadiusFactor(float fallback)
  {
    if(const char* value = std::getenv("BHUMAN_REPLAY_BALL_RADIUS_FACTOR"))
    {
      char* end = nullptr;
      const float factor = std::strtof(value, &end);
      if(end != value && *end == '\0' && std::isfinite(factor) && factor >= 0.f)
        return factor;
    }
    return fallback;
  }

  void begin() { start = Clock::now(); }

  // The decoder transforms the raw output in place. Preserve both hashes first.
  void capture(std::span<const float> input, std::span<const float> output)
  {
    inputHash = hash(input);
    outputHash = hash(output);
  }

  template<typename Predictions> bool write(unsigned timestamp, const Predictions& predictions)
  {
    out << "{\"timestamp_ms\":" << timestamp
        << ",\"latency_ms\":" << std::chrono::duration<double, std::milli>(Clock::now() - start).count()
        << ",\"input_tensor_fnv1a64\":\"" << inputHash << "\""
        << ",\"raw_output_fnv1a64\":\"" << outputHash << "\""
        << ",\"candidates\":[";
    bool first = true;
    for(const auto& prediction : predictions)
    {
      if(!first)
        out << ',';
      first = false;
      out << "{\"class_id\":" << static_cast<int>(prediction.type)
          << ",\"confidence\":" << prediction.probability
          << ",\"bbox\":[" << prediction.topLeft.x() << ',' << prediction.topLeft.y()
          << ',' << prediction.bottomRight.x() << ',' << prediction.bottomRight.y() << "]}";
    }
    out << "]}\n" << std::flush;
    return out.good() || fail("cannot append replay candidates");
  }

private:
  static uint64_t hash(std::span<const float> values)
  {
    uint64_t result = 14695981039346656037ull;
    for(const auto byte : std::as_bytes(values))
      result = (result ^ static_cast<uint64_t>(byte)) * 1099511628211ull;
    return result;
  }
};
