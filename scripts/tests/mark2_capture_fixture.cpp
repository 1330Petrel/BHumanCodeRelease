#include "Tools/Debugging/Mark2Capture.h"
#include <cam_stream_receiver.hpp>

#include <arpa/inet.h>
#include <array>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
  template<typename Value, size_t size>
  void put(std::array<unsigned char, size>& bytes, size_t offset, Value value)
  {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  }

  template<size_t size>
  void sendAll(int client, const std::array<unsigned char, size>& bytes)
  {
    size_t offset = 0;
    while(offset < size)
    {
      const auto count = send(client, bytes.data() + offset, size - offset, 0);
      assert(count > 0);
      offset += static_cast<size_t>(count);
    }
  }

  void sendFixture(int listener)
  {
    const int client = accept(listener, nullptr, nullptr);
    assert(client >= 0);

    std::array<unsigned char, 866> calibration{};
    put(calibration, 0, uint32_t{0xCA11B42E});
    put(calibration, 4, uint32_t{858});
    put(calibration, 8, uint16_t{2});
    put(calibration, 10, uint16_t{2});
    put(calibration, 8 + 462, uint16_t{2});
    put(calibration, 8 + 464, uint16_t{4});
    put(calibration, 8 + 466, 1.);
    put(calibration, 8 + 474, 1.);
    put(calibration, 8 + 482, 1.);
    put(calibration, 8 + 490, 1.);
    sendAll(client, calibration);

    // One wire frame containing left/right Y planes followed by left/right UV.
    std::array<unsigned char, 37> frame{};
    put(frame, 0, uint32_t{0xC0FFEE42});
    put(frame, 5, uint32_t{321});
    put(frame, 9, uint64_t{1711020123456789000});
    put(frame, 17, uint16_t{2});
    put(frame, 19, uint16_t{4});
    put(frame, 21, uint32_t{12});
    const std::array<unsigned char, 12> payload{1, 2, 3, 4, 5, 6, 7, 8, 81, 161, 82, 162};
    std::memcpy(frame.data() + 25, payload.data(), payload.size());
    sendAll(client, frame);
    sendAll(client, std::array<unsigned char, 4>{});
    close(client);
  }

  void wireFixture()
  {
    const int listener = socket(AF_INET, SOCK_STREAM, 0);
    assert(listener >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    assert(listen(listener, 1) == 0);
    socklen_t length = sizeof(address);
    assert(getsockname(listener, reinterpret_cast<sockaddr*>(&address), &length) == 0);

    std::mutex mutex;
    std::condition_variable done;
    bool bad = false;
    bool calibration = false;
    uint64_t leftTime = 0;
    unsigned eyes = 0;
    cam_stream::CamStreamReceiver receiver("127.0.0.1", ntohs(address.sin_port));
    receiver.traceWire(Mark2Capture::monotonicNs, [&](const char* kind, uint64_t connection, const void* bytes, size_t size)
    {
      assert(connection >= 1);
      if(std::string_view(kind) == "calibration")
      {
        assert(connection == 1 && bytes && size == 858);
        calibration = true;
      }
      else if(std::string_view(kind) == "bad_magic")
      {
        Mark2Capture::event("bad_packet", 0, "\"connection\":1,\"reason\":\"bad_magic\"");
        {
          std::lock_guard<std::mutex> lock(mutex);
          bad = true;
        }
        done.notify_one();
      }
    });
    receiver.onFrame([&](const cam_stream::CamFrame& frame)
    {
      assert(calibration);
      assert(frame.width == 2 && frame.height == 2);
      assert(frame.frame_id == 321 && frame.timestamp_ns == 1711020123456789000);
      assert(frame.wire.channel == 0 && frame.wire.width == 2 && frame.wire.height == 4);
      assert(frame.wire.connection == 1);
      ++eyes;
      if(frame.channel == 0)
      {
        const std::vector<uint8_t> left{1, 2, 3, 4, 81, 161};
        const std::array<uint8_t, 8> yuyv{1, 81, 2, 161, 3, 81, 4, 161};
        assert(frame.nv12 == left);
        leftTime = frame.wire.received_ns;
        assert(leftTime > 0);
        Mark2Capture::event("receive", 1, "\"raw_id\":321,\"x5_ns\":1711020123456789000,\"channel\":0,"
                            "\"wire_channel\":0,\"wire_width\":2,\"wire_height\":4,\"connection\":1", leftTime);
        Mark2Capture::image(1, "\"bhuman_ms\":10,\"channel\":0,\"width\":2,\"height\":2,"
                            "\"intrinsics_source\":\"x5\",\"fx\":1,\"fy\":1,\"cx\":1,\"cy\":1,"
                            "\"exposure_us\":null,\"gain\":null",
                            frame.nv12.data(), frame.nv12.size(), yuyv.data(), yuyv.size(), Mark2Capture::monotonicNs());
      }
      else
      {
        const std::vector<uint8_t> right{5, 6, 7, 8, 82, 162};
        assert(frame.channel == 1 && frame.nv12 == right && frame.wire.received_ns == leftTime);
      }
    });

    std::thread server(sendFixture, listener);
    receiver.start();
    {
      std::unique_lock<std::mutex> lock(mutex);
      assert(done.wait_for(lock, std::chrono::seconds(5), [&] { return bad; }));
    }
    receiver.stop();
    server.join();
    close(listener);
    assert(eyes == 2);
    cam_stream::RectifiedIntrinsics intrinsics{};
    assert(receiver.getRectifiedIntrinsics(intrinsics) && intrinsics.fx == 1. && intrinsics.fy == 1.);
  }

  void floodWriter()
  {
    const std::vector<char> nv12(544 * 448 * 3 / 2);
    const std::vector<char> yuyv(544 * 448 * 2);
    constexpr std::string_view fields =
      "\"bhuman_ms\":10,\"channel\":0,\"width\":544,\"height\":448,\"intrinsics_source\":\"x5\","
      "\"fx\":1,\"fy\":1,\"cx\":1,\"cy\":1,\"exposure_us\":null,\"gain\":null";
    std::vector<std::thread> producers;
    for(uint64_t i = 0; i < 16; ++i)
      producers.emplace_back([&, i]
      {
        for(uint64_t j = 1; j <= 16; ++j)
        {
          const uint64_t key = 16 * i + j;
          Mark2Capture::event("receive", key, "\"raw_id\":321,\"x5_ns\":1711020123456789000,\"channel\":0,"
                              "\"wire_channel\":0,\"wire_width\":544,\"wire_height\":896,\"connection\":1");
          Mark2Capture::image(key, fields, nv12.data(), nv12.size(), yuyv.data(), yuyv.size(),
                              Mark2Capture::monotonicNs());
        }
      });
    for(std::thread& producer : producers)
      producer.join();
  }
}

int main(int argc, char* argv[])
{
  assert(argc == 3);
  assert(!Mark2Capture::enabled());
  Mark2Capture::start(argv[1]);
  assert(Mark2Capture::enabled());
  if(std::string_view(argv[2]) == "wire")
    wireFixture();
  else
    floodWriter();
  Mark2Capture::stop();
  assert(!Mark2Capture::enabled());
}
