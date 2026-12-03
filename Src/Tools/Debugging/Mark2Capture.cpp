#include "Mark2Capture.h"
#include <charconv>
#include <cmath>

#ifndef _WIN32
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <pthread.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
  constexpr size_t queueEvents = 2048;
  constexpr size_t queueImages = 8;
  constexpr size_t maxImageBytes = 544 * 448 * 7 / 2;
  constexpr size_t maxFields = 4096;
  constexpr uint64_t second = 1000000000;

  uint64_t readClock(clockid_t clock)
  {
    timespec time{};
    return clock_gettime(clock, &time) == 0 ? uint64_t(time.tv_sec) * second + time.tv_nsec : 0;
  }

  struct Anchor
  {
    uint64_t monotonic;
    uint64_t realtime;
    uint64_t bracket;

    Anchor()
    {
      const uint64_t before = readClock(CLOCK_MONOTONIC);
      realtime = readClock(CLOCK_REALTIME);
      const uint64_t after = readClock(CLOCK_MONOTONIC);
      bracket = after - before;
      monotonic = before + bracket / 2;
    }
  };

  struct Record
  {
    const char* type = nullptr;
    uint64_t frame = 0;
    uint64_t time = 0;
    std::string fields;
    std::vector<char> bytes;
    size_t nv12Size = 0;
  };

  // The robot's real-time producers share this short critical section with
  // the ordinary writer thread. Disk I/O and pixel copies stay outside it.
  struct QueueMutex
  {
    pthread_mutex_t native{};
    bool valid = false;

    QueueMutex()
    {
      pthread_mutexattr_t attributes;
      int result = pthread_mutexattr_init(&attributes);
      if(result != 0)
        return;
#ifdef __linux__
      result = pthread_mutexattr_setprotocol(&attributes, PTHREAD_PRIO_INHERIT);
#endif
      if(result == 0)
        valid = pthread_mutex_init(&native, &attributes) == 0;
      pthread_mutexattr_destroy(&attributes);
    }

    ~QueueMutex()
    {
      if(valid)
        pthread_mutex_destroy(&native);
    }

    void lock() {pthread_mutex_lock(&native);}
    void unlock() {pthread_mutex_unlock(&native);}
  };

  struct Writer
  {
    FILE* journal = nullptr;
    FILE* pixels = nullptr;
    std::string closedPath;
    std::atomic<bool> active{false};
    QueueMutex mutex;
    pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
    std::array<Record, queueEvents> queue;
    size_t read = 0;
    size_t size = 0;
    std::atomic<size_t> images{0}; // Includes copying, queueing and writing.
    std::atomic<uint64_t> droppedEvents{0};
    std::atomic<uint64_t> droppedImages{0};
    unsigned writeErrors = 0;
    uint64_t offset = 0;
    std::thread worker;

    void enqueue(Record record)
    {
      {
        std::lock_guard<QueueMutex> lock(mutex);
        if(size == queueEvents)
        {
          if(record.nv12Size)
          {
            ++droppedImages;
            --images;
          }
          else
            ++droppedEvents;
          return;
        }
        queue[(read + size) % queueEvents] = std::move(record);
        ++size;
      }
      pthread_cond_signal(&changed);
    }

    bool write(const Record& record)
    {
      if(record.nv12Size &&
         fwrite(record.bytes.data(), 1, record.bytes.size(), pixels) != record.bytes.size())
        return false;
      if(fprintf(journal, "{\"type\":\"%s\",\"frame\":%llu,\"time_ns\":%llu",
                 record.type, static_cast<unsigned long long>(record.frame),
                 static_cast<unsigned long long>(record.time)) < 0)
        return false;
      if(!record.fields.empty() && fprintf(journal, ",%s", record.fields.c_str()) < 0)
        return false;
      if(record.nv12Size)
      {
        const bool ok = fprintf(journal, ",\"nv12_offset\":%llu,\"nv12_size\":%zu,"
                                "\"yuyv_offset\":%llu,\"yuyv_size\":%zu",
                                static_cast<unsigned long long>(offset), record.nv12Size,
                                static_cast<unsigned long long>(offset + record.nv12Size),
                                record.bytes.size() - record.nv12Size) >= 0;
        offset += record.bytes.size();
        if(!ok)
          return false;
      }
      return fputs("}\n", journal) >= 0;
    }

    void sync(FILE* file)
    {
      if(fflush(file) != 0 || fsync(fileno(file)) != 0)
        ++writeErrors;
    }

    void run(Anchor anchor)
    {
      uint64_t nextAnchor = anchor.monotonic + second;
      if(fprintf(journal, "{\"type\":\"session\",\"schema\":1,\"clock\":\"CLOCK_MONOTONIC\","
                 "\"time_ns\":%llu,\"realtime_ns\":%llu,\"bracket_ns\":%llu,"
                 "\"queue_events\":%zu,\"queue_images\":%zu,\"pid\":%ld}\n",
                 static_cast<unsigned long long>(anchor.monotonic), static_cast<unsigned long long>(anchor.realtime),
                 static_cast<unsigned long long>(anchor.bracket), queueEvents, queueImages,
                 static_cast<long>(getpid())) < 0)
        ++writeErrors;
      while(true)
      {
        Record record;
        {
          std::lock_guard<QueueMutex> lock(mutex);
          while(!size && active.load(std::memory_order_relaxed))
            pthread_cond_wait(&changed, &mutex.native);
          if(!size)
            break;
          record = std::move(queue[read]);
          read = (read + 1) % queueEvents;
          --size;
        }
        if(!writeErrors && readClock(CLOCK_MONOTONIC) >= nextAnchor)
        {
          anchor = Anchor();
          nextAnchor = anchor.monotonic + second;
          if(fprintf(journal, "{\"type\":\"clock_anchor\",\"frame\":0,\"time_ns\":%llu,"
                     "\"realtime_ns\":%llu,\"bracket_ns\":%llu}\n",
                     static_cast<unsigned long long>(anchor.monotonic), static_cast<unsigned long long>(anchor.realtime),
                     static_cast<unsigned long long>(anchor.bracket)) < 0)
            ++writeErrors;
        }
        if(!writeErrors && !write(record))
          ++writeErrors;
        if(record.nv12Size)
          --images;
      }
      sync(pixels);
      sync(journal);
      if(fprintf(journal, "{\"type\":\"end\",\"time_ns\":%llu,\"dropped_events\":%llu,"
                 "\"dropped_images\":%llu,\"write_errors\":%u,\"image_bytes\":%llu}\n",
                 static_cast<unsigned long long>(Mark2Capture::monotonicNs()),
                 static_cast<unsigned long long>(droppedEvents.load()),
                 static_cast<unsigned long long>(droppedImages.load()), writeErrors,
                 static_cast<unsigned long long>(offset)) < 0)
        ++writeErrors;
      sync(journal);
      if(fclose(pixels) != 0)
        ++writeErrors;
      if(fclose(journal) != 0)
        ++writeErrors;
      if(!writeErrors)
      {
        const int marker = open(closedPath.c_str(), O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR);
        if(marker < 0)
          ++writeErrors;
        else if(close(marker) != 0)
        {
          unlink(closedPath.c_str());
          ++writeErrors;
        }
      }
      if(writeErrors)
        fprintf(stderr, "Mark2 capture: %u archive write errors\n", writeErrors);
    }
  };

  Writer writer;
}

void Mark2Capture::start(const char* directory)
{
  if(!directory || !*directory)
    return;
  if(!writer.mutex.valid)
  {
    fprintf(stderr, "Mark2 capture: cannot initialize queue mutex\n");
    return;
  }
  if(*directory != '/' || mkdir(directory, S_IRWXU) != 0)
  {
    fprintf(stderr, "Mark2 capture: use a new absolute session directory under an existing parent\n");
    return;
  }

  const std::string path(directory);
  writer.journal = fopen((path + "/events.jsonl").c_str(), "wx");
  writer.pixels = fopen((path + "/images.bin").c_str(), "wbx");
  writer.closedPath = path + "/closed";
  if(!writer.journal || !writer.pixels)
  {
    if(writer.journal)
      fclose(writer.journal);
    if(writer.pixels)
      fclose(writer.pixels);
    fprintf(stderr, "Mark2 capture: cannot create archive files\n");
    return;
  }

  const Anchor startAnchor;
  writer.active.store(true, std::memory_order_release);
  try
  {
    writer.worker = std::thread(&Writer::run, &writer, startAnchor);
  }
  catch(const std::system_error& error)
  {
    writer.active.store(false, std::memory_order_release);
    fclose(writer.journal);
    fclose(writer.pixels);
    fprintf(stderr, "Mark2 capture: cannot start writer (%s)\n", error.what());
  }
}

void Mark2Capture::stop()
{
  if(!writer.worker.joinable())
    return;
  {
    std::lock_guard<QueueMutex> lock(writer.mutex);
    writer.active.store(false, std::memory_order_release);
  }
  pthread_cond_signal(&writer.changed);
  writer.worker.join();
}

bool Mark2Capture::enabled()
{
  return writer.active.load(std::memory_order_acquire);
}

uint64_t Mark2Capture::monotonicNs()
{
  return readClock(CLOCK_MONOTONIC);
}

void Mark2Capture::event(const char* type, uint64_t frame, std::string_view fields, uint64_t timeNs)
{
  if(!enabled())
    return;
  if(fields.size() > maxFields)
  {
    ++writer.droppedEvents;
    return;
  }
  writer.enqueue({type, frame, timeNs ? timeNs : monotonicNs(), std::string(fields), {}, 0});
}

void Mark2Capture::image(uint64_t frame, std::string_view fields,
                         const void* nv12, size_t nv12Size, const void* yuyv, size_t yuyvSize,
                         uint64_t timeNs)
{
  if(!enabled())
    return;
  if(!nv12Size || !yuyvSize || nv12Size > maxImageBytes || yuyvSize > maxImageBytes - nv12Size ||
     fields.size() > maxFields)
  {
    ++writer.droppedImages;
    return;
  }
  if(writer.images.fetch_add(1) >= queueImages)
  {
    --writer.images;
    ++writer.droppedImages;
    return;
  }

  Record record{ "image", frame, timeNs, std::string(fields), std::vector<char>(nv12Size + yuyvSize), nv12Size };
  std::memcpy(record.bytes.data(), nv12, nv12Size);
  std::memcpy(record.bytes.data() + nv12Size, yuyv, yuyvSize);
  writer.enqueue(std::move(record));
}
#else
void Mark2Capture::start(const char*) {}
void Mark2Capture::stop() {}
bool Mark2Capture::enabled() {return false;}
uint64_t Mark2Capture::monotonicNs() {return 0;}
void Mark2Capture::event(const char*, uint64_t, std::string_view, uint64_t) {}
void Mark2Capture::image(uint64_t, std::string_view, const void*, size_t, const void*, size_t, uint64_t) {}
#endif

std::string Mark2Capture::number(double value)
{
  char buffer[32];
  if(!std::isfinite(value))
    return "null";
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  return result.ec == std::errc() ? std::string(buffer, result.ptr) : "null";
}
