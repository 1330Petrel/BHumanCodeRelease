#include "Framework/Communication.h"
#include <gtest/gtest.h>
#include <barrier>
#include <thread>

namespace
{
  struct SamplePacket
  {
    unsigned sequence = 0;
    unsigned check = ~0u;
    std::barrier<>* pause = nullptr;
  };

  Out& operator<<(Out& out, const SamplePacket& packet)
  {
    return out << packet.sequence << ~packet.sequence;
  }

  In& operator>>(In& in, SamplePacket& packet)
  {
    in >> packet.sequence;
    if(packet.pause)
    {
      packet.pause->arrive_and_wait();
      packet.pause->arrive_and_wait();
    }
    return in >> packet.check;
  }
}

GTEST_TEST(PacketHandoff, RetainsClaimedBytesWhileReplacingUnreadPackets)
{
  Receiver<SamplePacket> receiver(nullptr, "source");
  Sender<SamplePacket> sender(receiver, "sink");
  std::barrier<> pause(2);
  receiver.pause = &pause;
  sender.sequence = 1;
  sender.send();
  EXPECT_FALSE(sender.requestedNew());
  std::thread reader([&] { receiver.receivePacket(); });
  pause.arrive_and_wait();
  EXPECT_TRUE(sender.requestedNew());
  for(unsigned i = 2; i <= 10; ++i)
  {
    sender.sequence = i;
    sender.send();
  }
  pause.arrive_and_wait();
  reader.join();
  EXPECT_EQ(receiver.sequence, 1u);
  EXPECT_EQ(receiver.check, ~1u);
  receiver.pause = nullptr;
  receiver.receivePacket();
  EXPECT_EQ(receiver.sequence, 10u);
  EXPECT_EQ(receiver.check, ~10u);
  EXPECT_TRUE(sender.requestedNew());
}

GTEST_TEST(PacketHandoff, ConcurrentReaderGetsWholePacketsInOrder)
{
  Receiver<SamplePacket> receiver(nullptr, "source");
  Sender<SamplePacket> sender(receiver, "sink");
  std::atomic_bool done{false};
  constexpr unsigned last = 2000;
  std::thread writer([&]
  {
    for(unsigned i = 1; i <= last; ++i)
    {
      sender.sequence = i;
      sender.send();
    }
    done = true;
  });
  while(!done || receiver.hasPendingPacket())
  {
    const auto previous = receiver.sequence;
    receiver.receivePacket();
    EXPECT_GE(receiver.sequence, previous);
    EXPECT_EQ(receiver.check, ~receiver.sequence);
  }
  writer.join();
  EXPECT_EQ(receiver.sequence, last);
}
