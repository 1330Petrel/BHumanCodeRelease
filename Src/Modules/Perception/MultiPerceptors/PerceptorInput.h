/**
 * The detector uses a square, planar BGR tensor. Each camera element holds two pixels.
 */
#pragma once

#include "ImageProcessing/ColorModelConversions.h"
#include <algorithm>
#include <cstdint>
#include <span>

struct PerceptorInput
{
  int width;
  int height;

  bool supported() const
  {
    return (width == 544 || width == 640) && height > 0 && height <= width;
  }

  bool matches(int cameraWidth, int cameraHeight, unsigned pairs, unsigned rows) const
  {
    return supported() && cameraWidth == width && cameraHeight == height &&
           pairs == static_cast<unsigned>(width / 2) && rows == static_cast<unsigned>(height);
  }

  unsigned boxCount() const
  {
    const unsigned grid = static_cast<unsigned>(width / 32);
    return grid * grid * (16 + 4 + 1); // strides 8, 16, 32
  }

  // CompiledNN skips the batch dimension in rank()/dims(), but not in size().
  template<typename Tensor> bool accepts(const Tensor& input, const Tensor& output) const
  {
    if(!supported())
      return false;
    const unsigned side = static_cast<unsigned>(width);
    const unsigned boxes = boxCount();
    return input.rank() == 3 && input.dims(0) == 3 && input.dims(1) == side && input.dims(2) == side &&
           input.size() == 3 * side * side && output.rank() == 2 && output.dims(0) == boxes &&
           output.dims(1) == 7 && output.size() == boxes * 7;
  }

  template<typename Image> bool pack(const Image& image, std::span<float> input) const
  {
    if(!matches(width, height, image.width, image.height))
      return false;
    const unsigned plane = static_cast<unsigned>(width * width);
    if(input.size() != 3 * plane)
      return false;

    float* blue = input.data();
    float* green = blue + plane;
    float* red = green + plane;
    for(unsigned y = 0; y < image.height; ++y)
    {
      const auto* row = image[y];
      for(unsigned x = 0; x < image.width; ++x)
      {
        const auto& pair = row[x];
        uint8_t r0, g0, b0, r1, g1, b1;
        ColorModelConversions::fromYUYVToRGB(pair.y0, pair.u, pair.y1, pair.v, r0, g0, b0, r1, g1, b1);
        *blue++ = b0;
        *blue++ = b1;
        *green++ = g0;
        *green++ = g1;
        *red++ = r0;
        *red++ = r1;
      }
    }
    // The camera occupies the top rows. Only the bottom padding needs filling.
    std::fill(blue, input.data() + plane, 114.f);
    std::fill(green, input.data() + 2 * plane, 114.f);
    std::fill(red, input.data() + 3 * plane, 114.f);
    return true;
  }
};
