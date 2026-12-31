#pragma once

#include <algorithm>
#include <span>
#include <stdexcept>

namespace MujocoK1
{
  struct YuvPixel
  {
    unsigned char y, u, v;
  };

  inline YuvPixel rgbToYuv(const unsigned char* rgb)
  {
    const int red = rgb[0], green = rgb[1], blue = rgb[2];
    const int y = (19595 * red + 38469 * green + 7471 * blue) >> 16;
    return {static_cast<unsigned char>(y),
            static_cast<unsigned char>(std::clamp(128 + (((blue - y) * 36962) >> 16), 0, 255)),
            static_cast<unsigned char>(std::clamp(128 + (((red - y) * 46727) >> 16), 0, 255))};
  }

  template<bool chroma420>
  inline void packRgbYuyv(std::span<const unsigned char> rgb, std::span<unsigned char> yuyv,
                          size_t width, size_t height)
  {
    constexpr unsigned rowsPerBlock = chroma420 ? 2 : 1;
    if(!width || !height || width % 2 || height % rowsPerBlock ||
       width > rgb.size() / 3 / height || width > yuyv.size() / 2 / height)
      throw std::invalid_argument("invalid RGB or YUYV buffer or chroma block dimensions");

    for(size_t row = 0; row < height; row += rowsPerBlock)
    {
      const unsigned char* upper = rgb.data() + 3 * width * row;
      unsigned char* output = yuyv.data() + 2 * width * row;
      for(size_t column = 0; column < width; column += 2)
      {
        const unsigned char* pair = upper + 3 * column;
        unsigned char* packed = output + 2 * column;
        const auto left = rgbToYuv(pair);
        const auto right = rgbToYuv(pair + 3);
        packed[0] = left.y;
        packed[2] = right.y;
        // Chroma is clipped per pixel before averaging, then repeated on both 4:2:0 rows.
        if constexpr(chroma420)
        {
          const auto bottomLeft = rgbToYuv(pair + 3 * width);
          const auto bottomRight = rgbToYuv(pair + 3 * width + 3);
          auto* lower = packed + 2 * width;
          lower[0] = bottomLeft.y;
          lower[2] = bottomRight.y;
          packed[1] = lower[1] = static_cast<unsigned char>((left.u + right.u + bottomLeft.u + bottomRight.u) >> 2);
          packed[3] = lower[3] = static_cast<unsigned char>((left.v + right.v + bottomLeft.v + bottomRight.v) >> 2);
        }
        else
        {
          packed[1] = static_cast<unsigned char>((left.u + right.u) >> 1);
          packed[3] = static_cast<unsigned char>((left.v + right.v) >> 1);
        }
      }
    }
  }
}
