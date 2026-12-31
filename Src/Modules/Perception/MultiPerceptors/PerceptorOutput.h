/** Decode the two-class YOLOX grid before camera or field geometry gates. */
#pragma once

#include "Math/Eigen.h"
#include "PerceptorInput.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

struct PerceptorOutput
{
  enum class ObjectType { ball, robot };

  struct Prediction
  {
    Vector2f center;
    float width, height;
    Vector2f topLeft, bottomRight;
    ObjectType type;
    float probability;

    float iou(const Prediction& other) const
    {
      const Vector2f intersection = bottomRight.cwiseMin(other.bottomRight) - topLeft.cwiseMax(other.topLeft);
      if(intersection.x() <= 0.f || intersection.y() <= 0.f)
        return 0.f;
      const float area = intersection.x() * intersection.y();
      const float united = width * height + other.width * other.height - area;
      return united > 0.f ? area / united : 0.f;
    }
  };

  static bool decode(const PerceptorInput& layout, std::span<const float> raw, float confidenceThreshold,
                     float iouThreshold, std::vector<Prediction>& kept)
  {
    kept.clear();
    if(!layout.supported() || raw.size() != layout.boxCount() * 7)
      return false;

    std::vector<Prediction> candidates;
    const float* row = raw.data();
    for(const int stride : {8, 16, 32})
      for(int y = 0; y < layout.width / stride; ++y)
        for(int x = 0; x < layout.width / stride; ++x, row += 7)
        {
          for(int i = 0; i < 4; ++i)
            if(!std::isfinite(row[i]))
              return false;
          for(int i = 4; i < 7; ++i)
            if(!(row[i] >= 0.f && row[i] <= 1.f))
              return false;

          const float ball = row[4] * row[5];
          const float robot = row[4] * row[6];
          const float probability = std::max(ball, robot);
          if(probability <= confidenceThreshold)
            continue;

          const Vector2f center((row[0] + x) * stride, (row[1] + y) * stride);
          const float width = std::exp(row[2]) * stride;
          const float height = std::exp(row[3]) * stride;
          const Vector2f half(width * .5f, height * .5f);
          const Vector2f topLeft = center - half;
          const Vector2f bottomRight = center + half;
          // Allow edge crossings, but bound coordinates before integer contour sampling.
          constexpr float limit = std::numeric_limits<std::int16_t>::max();
          if(!(topLeft.x() >= -limit && topLeft.y() >= -limit && bottomRight.x() <= limit && bottomRight.y() <= limit &&
               topLeft.x() < bottomRight.x() && topLeft.y() < bottomRight.y()))
            return false;
          candidates.push_back({center, width, height, topLeft, bottomRight,
                                ball >= robot ? ObjectType::ball : ObjectType::robot, probability});
        }

    // Equal scores retain the model's stride, row and column order.
    std::stable_sort(candidates.begin(), candidates.end(), [](const Prediction& a, const Prediction& b)
    {
      return a.probability > b.probability;
    });
    for(const Prediction& box : candidates)
      if(std::none_of(kept.begin(), kept.end(), [&](const Prediction& other)
        {
          return other.type == box.type && other.iou(box) > iouThreshold;
        }))
        kept.push_back(box);
    return true;
  }
};
