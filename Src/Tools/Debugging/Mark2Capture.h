#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace Mark2Capture
{
  // The directory must be absolute and must not exist. Stop after all producers have stopped.
  void start(const char* directory);
  void stop();
  bool enabled();
  uint64_t monotonicNs();
  std::string number(double value);

  // fields contains JSON object members without enclosing braces or a leading comma.
  void event(const char* type, uint64_t frame, std::string_view fields = {}, uint64_t timeNs = 0);
  void image(uint64_t frame, std::string_view fields,
             const void* nv12, size_t nv12Size, const void* yuyv, size_t yuyvSize,
             uint64_t timeNs);
}
