#include "Modules/Perception/MultiPerceptors/PerceptorDiagnostics.h"
#include "Modules/Perception/MultiPerceptors/PerceptorInput.h"
#include <gtest/gtest.h>
#include <array>
#include <filesystem>
#include <vector>

namespace
{
  struct Tensor
  {
    std::vector<unsigned> shape;
    unsigned capacity;
    size_t rank() const { return shape.size(); }
    unsigned dims(size_t i) const { return shape.at(i); }
    unsigned size() const { return capacity; }
  };

  struct ImagePairs
  {
    struct Pair { uint8_t y0, u, y1, v; };
    unsigned width, height;
    std::vector<Pair> data;
    const Pair* operator[](unsigned row) const { return data.data() + row * width; }
  };

  struct Box
  {
    struct Point
    {
      int u, v;
      int x() const { return u; }
      int y() const { return v; }
    };
    int type;
    float probability;
    Point topLeft, bottomRight;
  };
}

GTEST_TEST(PerceptorInput, checkBothModelShapesIncludingBatchCapacity)
{
  for(const unsigned side : {544u, 640u})
  {
    const unsigned count = side == 544 ? 6069 : 8400;
    const PerceptorInput layout{static_cast<int>(side), 448};
    const Tensor input{{3, side, side}, 3 * side * side};
    const Tensor output{{count, 7}, count * 7};
    EXPECT_TRUE(layout.accepts(input, output));
    EXPECT_FALSE(layout.accepts(Tensor{{side, side, 3}, input.capacity}, output));
    EXPECT_FALSE(layout.accepts(Tensor{{3, side}, input.capacity}, output));
    EXPECT_FALSE(layout.accepts(Tensor{input.shape, 2 * input.capacity}, output));
    EXPECT_FALSE(layout.accepts(input, Tensor{{count + 1, 7}, output.capacity + 7}));
    EXPECT_FALSE(layout.accepts(input, Tensor{{count, 6}, count * 6}));
    EXPECT_FALSE(layout.accepts(input, Tensor{output.shape, output.capacity - 1}));
  }
}

GTEST_TEST(PerceptorInput, rejectChangedImageBeforeWriting)
{
  const PerceptorInput layout{544, 448};
  EXPECT_TRUE(layout.matches(544, 448, 272, 448));
  EXPECT_FALSE(layout.matches(640, 480, 320, 480));
  EXPECT_FALSE(layout.matches(544, 450, 272, 450));
  EXPECT_FALSE((PerceptorInput{544, 545}.supported()));
  EXPECT_FALSE((PerceptorInput{320, 240}.supported()));
  std::vector<float> buffer(3 * 544 * 544, -1.f);
  EXPECT_FALSE(layout.pack(ImagePairs{272, 545, {}}, buffer));
  EXPECT_FALSE(layout.pack(ImagePairs{273, 448, {}}, buffer));
  EXPECT_FALSE(layout.pack(ImagePairs{272, 448, {}}, std::span(buffer).first(buffer.size() - 1)));
  EXPECT_TRUE(std::all_of(buffer.begin(), buffer.end(), [](float value) { return value == -1.f; }));
}

GTEST_TEST(PerceptorInput, planarBgrAndPadding)
{
  for(const PerceptorInput layout : {PerceptorInput{544, 448}, {640, 480}, {544, 544}})
  {
    const unsigned side = static_cast<unsigned>(layout.width);
    const unsigned height = static_cast<unsigned>(layout.height);
    const unsigned plane = side * side;
    ImagePairs image{side / 2, height, {}};
    image.data.resize(image.width * height, {4, 128, 9, 128});
    image.data.back() = {18, 255, 80, 0};
    std::vector<float> buffer(3 * plane);
    ASSERT_TRUE(layout.pack(image, buffer));
    const unsigned last = height * side - 1;
    EXPECT_EQ(buffer[last], 255);
    EXPECT_EQ(buffer[2 * plane + last], 0);
    for(unsigned offset : {0u, plane, 2 * plane})
    {
      EXPECT_EQ(buffer[offset], 4);
      EXPECT_EQ(buffer[offset + 1], 9);
      EXPECT_TRUE(std::all_of(buffer.begin() + offset + last + 1, buffer.begin() + offset + plane,
                              [](float value) { return value == 114.f; }));
    }
  }
}

GTEST_TEST(PerceptorDiagnostics, rawHashesAndCandidateOrder)
{
  const auto file = std::filesystem::temp_directory_path() /
                    ("perceptor-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".jsonl");
  {
    PerceptorDiagnostics output(file.string().c_str());
    output.begin();
    const std::array input{1.f, 2.f, 3.f};
    std::array raw{-1.f, 3.5f};
    output.capture(input, raw);
    raw[0] = 99.f;
    const std::array boxes{Box{1, .75f, {2, 3}, {4, 5}}, Box{0, .5f, {6, 7}, {8, 9}}};
    ASSERT_TRUE(output.write(42, boxes));
    std::ifstream reader(file);
    std::string row;
    ASSERT_TRUE(static_cast<bool>(std::getline(reader, row)));
    EXPECT_TRUE(row.starts_with(R"({"timestamp_ms":42,"latency_ms":)"));
    EXPECT_TRUE(row.ends_with(R"(,"input_tensor_fnv1a64":"2153861406017970776","raw_output_fnv1a64":"6953345811467718200",)"
                              R"("candidates":[{"class_id":1,"confidence":0.75,"bbox":[2,3,4,5]},{"class_id":0,"confidence":0.5,"bbox":[6,7,8,9]}]})"));
  }
  std::filesystem::remove(file);
}

#if GTEST_HAS_DEATH_TEST
GTEST_TEST(PerceptorDiagnostics, candidateWriteFailureReachesCaller)
{
  EXPECT_EXIT({
    PerceptorDiagnostics output(".");
    output.begin();
    const bool written = output.write(42, std::vector<Box>{});
    std::_Exit(!written && PerceptorDiagnostics::failed() ? 0 : 1);
  }, ::testing::ExitedWithCode(0), "cannot append replay candidates");
}
#endif
