#include "Modules/Infrastructure/MujocoReplayProvider/ReplayManifest.h"
#include <chrono>
#include <gtest/gtest.h>

GTEST_TEST(ReplayManifest, rejectsAliasCreatedDuringStartupBeforeOpeningAnyOutput)
{
  namespace fs = std::filesystem;
  const auto folder = fs::temp_directory_path() /
                      ("replay-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(fs::create_directory(folder));
  struct Cleanup
  {
    fs::path path;
    ~Cleanup() { std::error_code error; fs::remove_all(path, error); }
  } cleanup{folder};

  const auto manifest = folder / "manifest.tsv";
  const auto output = folder / "percepts";
  const auto summary = folder / "summary";
  ReplayManifest input(manifest, {output, summary}, true, false, false);
  EXPECT_FALSE(input.prepareFrame());
  std::ofstream(folder / "gray", std::ios::binary).seekp(272 * 448 * 4 - 1).put('\0');
  std::ofstream(manifest) << "1200 272 448 300 300 272 224 1 0 0 0 1 0 0 0 1 80 0 550 100 gray\n";
  fs::create_hard_link(manifest, summary);
  ASSERT_TRUE(input.prepareFrame());
  EXPECT_THROW(input.initializeOutputs(), std::runtime_error);
  EXPECT_FALSE(fs::exists(output));
}
