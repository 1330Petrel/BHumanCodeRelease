#pragma once

#include "Protocol.h"
#include "RgbToYuyv.h"
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace MujocoK1
{
  // Use the host's monotonic clock for pipeline timing, never the simulated clock.
#ifdef MACOS
  constexpr clockid_t timingClock = CLOCK_UPTIME_RAW;
  constexpr const char* timingClockName = "CLOCK_UPTIME_RAW";
#else
  constexpr clockid_t timingClock = CLOCK_MONOTONIC;
  constexpr const char* timingClockName = "CLOCK_MONOTONIC";
#endif

  inline uint64_t timingNs()
  {
    timespec now{};
    return clock_gettime(timingClock, &now) == 0 ? uint64_t(now.tv_sec) * 1000000000 + uint64_t(now.tv_nsec) : 0;
  }

  inline Events negotiate(Vision vision, std::string_view mode, bool shared)
  {
    if(shared && (mode != "rgb" || vision != Vision::rgb))
      throw std::runtime_error("OBS_RGB SHM requires split RGB mode");
    if(mode.empty())
      return Events::none;
    if(vision == Vision::rgb && mode == "1")
      return Events::yuyv;
    if(vision == Vision::rgb && mode == "rgb")
      return shared ? Events::sharedRgb : Events::rgb;
    throw std::runtime_error("invalid K1 camera event mode");
  }

  class SharedRgbSlot
  {
    void* address = MAP_FAILED;

  public:
    explicit SharedRgbSlot(std::optional<int> fd)
    {
      if(!fd)
        return;
      struct stat info;
      if(*fd < 3 || fstat(*fd, &info) || !S_ISREG(info.st_mode) || info.st_size != static_cast<off_t>(rgbBytes))
        throw std::runtime_error("OBS_RGB SHM requires an inherited 544x448x3 file descriptor");
      address = mmap(nullptr, rgbBytes, PROT_READ, MAP_SHARED, *fd, 0);
      close(*fd);
      if(address == MAP_FAILED)
        throw std::runtime_error("could not map inherited OBS_RGB slot");
    }

    SharedRgbSlot(const SharedRgbSlot&) = delete;
    SharedRgbSlot& operator=(const SharedRgbSlot&) = delete;

    ~SharedRgbSlot()
    {
      if(address != MAP_FAILED)
        munmap(address, rgbBytes);
    }

    std::span<const unsigned char> pixels() const
    {
      if(address == MAP_FAILED)
        return {};
      return {static_cast<const unsigned char*>(address), rgbBytes};
    }
  };

  inline void tracePacked(const Sample& sample)
  {
    uint64_t hash = 14695981039346656037ull;
    for(const auto byte : sample.yuyv)
      hash = (hash ^ byte) * 1099511628211ull;
    std::fprintf(stderr, "MujocoK1 packed_frame {\"capture_ms\":%u,\"bytes\":%zu,\"fnv1a64\":\"%016" PRIx64 "\"}\n",
                 sample.captureMs, sample.yuyv.size(), hash);
  }

  class Transport
  {
    const SharedRgbSlot slot;
    std::vector<unsigned char> buffer;
    const bool tracePackedFrames = std::getenv("BH_K1_SHM_HASH") != nullptr;
    // Libraries also write to stdout. Keep the inherited pipe exclusively for receipts.
    std::unique_ptr<std::FILE, decltype(&std::fclose)> output{fdopen(dup(STDOUT_FILENO), "w"), &std::fclose};

    static void readExact(std::span<unsigned char> target)
    {
      if(std::fread(target.data(), 1, target.size(), stdin) != target.size())
        throw std::runtime_error("incomplete camera image");
    }

  public:
    explicit Transport(std::optional<int> fd) : slot(fd)
    {
      if(!output || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
        throw std::runtime_error("could not isolate the joint protocol output");
    }

    void send(const std::string& line) const
    {
      if(std::fputs(line.c_str(), output.get()) < 0 || std::fflush(output.get()))
        throw std::runtime_error("could not publish native K1 receipt");
    }

    void ready(Events events) const
    {
      switch(events)
      {
        case Events::none: send("READY\n"); break;
        case Events::yuyv: send("READY OBS\n"); break;
        case Events::rgb: send("READY OBS RGB\n"); break;
        case Events::sharedRgb: send("READY OBS RGB SHM\n"); break;
      }
    }

    uint64_t receiveImage(Sample& sample, bool traceTiming)
    {
      if(!sample.hasImage)
        return traceTiming && sample.cameraDue() ? timingNs() : 0;
      sample.yuyv.resize(yuyvBytes);
      if(sample.action != Action::observeRgb)
      {
        readExact(sample.yuyv);
        const auto received = traceTiming ? timingNs() : 0;
        if(tracePackedFrames && sample.observationOnly())
          tracePacked(sample);
        return received;
      }
      auto rgb = slot.pixels();
      if(rgb.empty())
      {
        buffer.resize(rgbBytes);
        readExact(buffer);
        rgb = buffer;
      }
      const auto received = traceTiming ? timingNs() : 0;
      // The sender may overwrite the mapping immediately after ACCEPTED.
      // Only the owned YUYV bytes travel with this sample to Color.
      if(sample.chroma420)
        packRgbYuyv<true>(rgb, sample.yuyv, width, height);
      else
        packRgbYuyv<false>(rgb, sample.yuyv, width, height);
      if(tracePackedFrames)
        tracePacked(sample);
      return received;
    }
  };
}
