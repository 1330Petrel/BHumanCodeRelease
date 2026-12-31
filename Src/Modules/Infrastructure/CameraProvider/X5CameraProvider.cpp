/**
 * @file X5CameraProvider.cpp
 *
 * This file implements a module that provides camera images on the K1 robot
 * using Rico Tilgner's \c cam_stream service.
 *
 * @author Thomas Röfer
 */

#include "X5CameraProvider.h"
#include "Platform/SystemCall.h"
#include "Platform/Time.h"
#ifdef TARGET_ROBOT
#include <cam_stream_receiver.cpp>
#include "Tools/Debugging/Mark2Capture.h"
#include "Tools/Debugging/Mark2CaptureGraph.h"
#include <cstring>

namespace
{
  std::atomic<uint64_t> nextCaptureFrame{1};

  void traceWireEvent(const char* name, uint64_t connection, const void* bytes, size_t size)
  {
    const uint64_t time = Mark2Capture::monotonicNs();
    std::string fields = "\"connection\":" + std::to_string(connection);
    if(bytes)
    {
      fields += ",\"size\":" + std::to_string(size) + ",\"payload_hex\":\"";
      constexpr char hex[] = "0123456789abcdef";
      const auto* data = static_cast<const uint8_t*>(bytes);
      for(size_t i = 0; i < size; ++i)
      {
        fields += hex[data[i] >> 4];
        fields += hex[data[i] & 15];
      }
      fields += '"';
      Mark2Capture::event("x5_calibration", 0, fields, time);
    }
    else if(std::strcmp(name, "connect") == 0 || std::strcmp(name, "disconnect") == 0)
    {
      fields += ",\"state\":\"" + std::string(name) + '"';
      Mark2Capture::event("x5_connection", 0, fields, time);
    }
    else
    {
      fields += ",\"reason\":\"" + std::string(name) + '"';
      Mark2Capture::event("bad_packet", 0, fields, time);
    }
  }
}
#endif

MAKE_MODULE(X5CameraProvider);

thread_local X5CameraProvider* X5CameraProvider::theInstance = nullptr;

X5CameraProvider::X5CameraProvider()
#ifdef TARGET_ROBOT
  : receiver(ip.c_str(), port)
#endif
{
  theInstance = this;

  VERIFY(readCameraIntrinsics());
  VERIFY(readCameraResolution());
  ASSERT(cameraResolutionRequest.resolution == CameraResolutionRequest::w544h448f60);
  cameraResolutionRequest.apply(cameraInfo);
  updateCameraInfo();

#ifdef TARGET_ROBOT
  if(Mark2Capture::enabled())
    receiver.traceWire(&Mark2Capture::monotonicNs, traceWireEvent);
  receiver.onFrame([this](const cam_stream::CamFrame& frame)
  {
    if(frame.channel == channel)
    {
      SYNC;
      if(frame.width != cameraInfo.width || frame.height != cameraInfo.height)
      {
        if(frame.wire.received_ns)
          Mark2Capture::event("bad_packet", 0, "\"reason\":\"unexpected_eye_dimensions\",\"connection\":" +
                              std::to_string(frame.wire.connection), frame.wire.received_ns);
        return;
      }
      X5CameraProvider::frame = frame;
      lastImageTimestamp = static_cast<unsigned>(frame.timestamp_ns / 1000000 - Time::getSystemTimeBase());
      imageSignal.post();
      if(frame.wire.received_ns)
      {
        const uint64_t previous = captureFrame;
        captureFrame = nextCaptureFrame.fetch_add(1, std::memory_order_relaxed);
        if(previous && !captureImageSelected)
          Mark2Capture::event("replaced", previous, "\"replacement\":" + std::to_string(captureFrame),
                              frame.wire.received_ns);
        captureImageSelected = false;
        Mark2Capture::event("receive", captureFrame,
                            "\"raw_id\":" + std::to_string(frame.frame_id) +
                            ",\"x5_ns\":" + std::to_string(frame.timestamp_ns) +
                            ",\"channel\":" + std::to_string(frame.channel) +
                            ",\"wire_channel\":" + std::to_string(frame.wire.channel) +
                            ",\"wire_width\":" + std::to_string(frame.wire.width) +
                            ",\"wire_height\":" + std::to_string(frame.wire.height) +
                            ",\"connection\":" + std::to_string(frame.wire.connection),
                            frame.wire.received_ns);
      }
    }
  });
  receiver.start();
#endif
}

X5CameraProvider::~X5CameraProvider()
{
#ifdef TARGET_ROBOT
  receiver.stop();
#endif
  theInstance = nullptr;
}

bool X5CameraProvider::readCameraIntrinsics()
{
  InMapFile stream("cameraIntrinsics.cfg");
  bool exist = stream.exists();
  if(exist)
    stream >> cameraIntrinsics;
  return exist;
}

bool X5CameraProvider::readCameraResolution()
{
  InMapFile stream("cameraResolution.cfg");
  bool exist = stream.exists();
  if(exist)
    stream >> cameraResolutionRequest;
  return exist;
}

void X5CameraProvider::updateCameraInfo()
{
  // set opening angle
  cameraInfo.openingAngleWidth = cameraIntrinsics.openingAngleWidth;
  cameraInfo.openingAngleHeight = cameraIntrinsics.openingAngleHeight;

  // set optical center
  cameraInfo.opticalCenter = {cameraIntrinsics.opticalCenter.x() * cameraInfo.width,
                              cameraIntrinsics.opticalCenter.y() * cameraInfo.height};

  // update focal length
  cameraInfo.updateFocalLength();
}

void X5CameraProvider::update(CameraImage& theCameraImage)
{
#ifdef TARGET_ROBOT
  SYNC;
  theCameraImage.setResolution(cameraInfo.width / 2, cameraInfo.height);

  // Already received an image?
  if(frame.nv12.empty())
  {
    Mark2CaptureGraph::setCurrentFrame(0);
    return;
  }

  if(!intrinsicsUpdated)
  {
    cam_stream::RectifiedIntrinsics rectifiedIntrinsics;
    if(receiver.getRectifiedIntrinsics(rectifiedIntrinsics) &&
       rectifiedIntrinsics.width == frame.width && rectifiedIntrinsics.height == frame.height)
    {
      cameraIntrinsics.openingAngleWidth = 2.f * std::atan(rectifiedIntrinsics.width / (static_cast<float>(rectifiedIntrinsics.fx) * 2.f));
      cameraIntrinsics.openingAngleHeight = 2.f * std::atan(rectifiedIntrinsics.height / (static_cast<float>(rectifiedIntrinsics.fy) * 2.f));
      cameraIntrinsics.opticalCenter = {static_cast<float>(rectifiedIntrinsics.cx / rectifiedIntrinsics.width),
        static_cast<float>(rectifiedIntrinsics.cy / rectifiedIntrinsics.height)};
      this->cameraInfo.width = rectifiedIntrinsics.width;
      this->cameraInfo.height = rectifiedIntrinsics.height;
      updateCameraInfo();
      intrinsicsUpdated = true;
    }
  }

  ASSERT(frame.width == cameraInfo.width && frame.height == cameraInfo.height);
  const int width = cameraInfo.width;
  const unsigned char* yBase = frame.nv12.data();
  const unsigned char* uvBase = yBase + theCameraImage.height * width;
  for(int y = 0; y < cameraInfo.height; ++y)
  {
    const unsigned char* yChannel = yBase + y * width;
    const unsigned char* uvChannel = uvBase + y / 2 * width;
    for(PixelTypes::YUYVPixel* p = theCameraImage[y], * pEnd = p + theCameraImage.width; p < pEnd; ++p)
    {
      p->y0 = *yChannel++;
      p->u = *uvChannel++;
      p->y1 = *yChannel++;
      p->v = *uvChannel++;
    }
  }

  theCameraImage.timestamp = lastImageTimestamp;
  theJPEGImageRequest.startCompression();

  if(captureFrame)
  {
    Mark2CaptureGraph::setCurrentFrame(captureFrame);
    if(!captureImageSelected)
    {
      const uint64_t time = Mark2Capture::monotonicNs();
      captureImageSelected = true;
      Mark2Capture::image(captureFrame,
                          "\"bhuman_ms\":" + std::to_string(theCameraImage.timestamp) +
                          ",\"channel\":" + std::to_string(frame.channel) +
                          ",\"width\":" + std::to_string(width) +
                          ",\"height\":" + std::to_string(theCameraImage.height) +
                          ",\"intrinsics_source\":\"" + (intrinsicsUpdated ? "x5" : "config") + '"' +
                          ",\"fx\":" + Mark2Capture::number(cameraInfo.focalLength) +
                          ",\"fy\":" + Mark2Capture::number(cameraInfo.focalLengthHeight) +
                          ",\"cx\":" + Mark2Capture::number(cameraInfo.opticalCenter.x()) +
                          ",\"cy\":" + Mark2Capture::number(cameraInfo.opticalCenter.y()) +
                          ",\"exposure_us\":null,\"gain\":null",
                          frame.nv12.data(), frame.nv12.size(), theCameraImage[0],
                          size_t(theCameraImage.width) * theCameraImage.height * sizeof(PixelTypes::YUYVPixel),
                          time);
    }
  }
#else
  theCameraImage.setResolution(cameraInfo.width / 2, cameraInfo.height);
  theCameraImage.timestamp = Time::getCurrentSystemTime();
#endif
}

bool X5CameraProvider::isFrameDataComplete()
{
#ifdef TARGET_ROBOT
  if(theInstance)
    return theInstance->theCameraImage.timestamp != theInstance->lastImageTimestamp;
  else
#endif
    return true;
}

void X5CameraProvider::waitForFrameData()
{
#ifdef TARGET_ROBOT
  if(theInstance)
  {
    const bool noImageYet = !theInstance->theCameraImage.timestamp;
    const bool success = theInstance->imageSignal.wait(noImageYet ? theInstance->maxWaitForImage : theInstance->minWaitForImage);
    if(success && noImageYet)
      SystemCall::say("Camera ready");
    while(success && theInstance->imageSignal.tryWait());
  }
#endif
}
