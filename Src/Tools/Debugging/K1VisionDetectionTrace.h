#pragma once

#include "Tools/Debugging/Mark2Capture.h"

#include <array>
#include <ostream>
#include <vector>

namespace K1VisionDetectionTrace
{
  struct Candidate
  {
    int classId;
    float confidence;
    std::array<float, 4> box;
  };

  struct Frame
  {
    unsigned timestamp = 0;
    uint64_t preprocessStart = 0;
    uint64_t inferenceStart = 0;
    uint64_t inferenceEnd = 0;
    uint64_t decodeNmsEnd = 0;
    uint64_t geometryPostprocessStart = 0;
    uint64_t geometryPostprocessEnd = 0;
    float confidenceThreshold = 0;
    float iouThreshold = 0;
    std::vector<Candidate> candidates;
  };

  // Set before the vision graph starts. The per-frame state is owned by Color.
  inline bool enabled = false;
  inline thread_local Frame frame;

  inline void writeJson(std::ostream& stream, unsigned timestamp)
  {
    const bool ran = frame.timestamp == timestamp && frame.geometryPostprocessEnd != 0;
    stream << "{\"timestamp_ms\":" << timestamp
           << ",\"backend\":\"onnxruntime_cpu\",\"detector_ran\":" << (ran ? "true" : "false");
    const auto time = [&](const char* name, uint64_t value)
    {
      stream << ",\"" << name << "\":";
      if(ran)
        stream << value;
      else
        stream << "null";
    };
    time("preprocess_start_ns", frame.preprocessStart);
    time("inference_start_ns", frame.inferenceStart);
    time("inference_end_ns", frame.inferenceEnd);
    time("decode_nms_end_ns", frame.decodeNmsEnd);
    time("geometry_postprocess_start_ns", frame.geometryPostprocessStart);
    time("geometry_postprocess_end_ns", frame.geometryPostprocessEnd);
    stream << ",\"confidence_threshold\":" << (ran ? Mark2Capture::number(frame.confidenceThreshold) : "null")
           << ",\"nms_iou_threshold\":" << (ran ? Mark2Capture::number(frame.iouThreshold) : "null")
           << ",\"candidates\":[";
    if(ran)
    {
      constexpr std::array labels{"\"ball\"", "\"robot\""};
      bool first = true;
      for(const Candidate& candidate : frame.candidates)
      {
        if(!first)
          stream << ',';
        first = false;
        const auto classId = static_cast<unsigned>(candidate.classId);
        stream << "{\"class_id\":" << candidate.classId
               << ",\"class\":" << (classId < labels.size() ? labels[classId] : "null")
               << ",\"confidence\":" << Mark2Capture::number(candidate.confidence)
               << ",\"bbox_xyxy_px\":[" << Mark2Capture::number(candidate.box[0])
               << ',' << Mark2Capture::number(candidate.box[1])
               << ',' << Mark2Capture::number(candidate.box[2])
               << ',' << Mark2Capture::number(candidate.box[3]) << "]}";
      }
    }
    stream << "]}";
  }
}
