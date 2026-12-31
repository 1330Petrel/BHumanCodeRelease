/**
 * @file Communication.cpp
 *
 * This file implements classes related to the communication between threads.
 *
 * @author Thomas Röfer
 * @author Jan Fiedler
 */

#include "Communication.h"
#include "Framework/ThreadFrame.h"

std::atomic_bool DebugSenderBase::terminating{false};

void ReceiverBase::setPacket(void* p)
{
  std::free(pending.exchange(p));
  if(thread)
    thread->trigger();
}
