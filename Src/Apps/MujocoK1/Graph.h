#pragma once

#include "Protocol.h"
#include <filesystem>
#include <memory>

namespace MujocoK1
{
  struct SettingsArgs
  {
    std::filesystem::path root;
    Vision vision = Vision::rgb;
    unsigned cameraHz = 30;
    bool touchlineBall = false;
    bool diagnostics = false;
    unsigned team = 31;
    unsigned opponent = 32;
    unsigned player = 1;
    unsigned players = 5;
    std::optional<unsigned> seed;
    std::string location = "LField";
    std::vector<unsigned> activePlayers;
    std::vector<unsigned> activeOpponents;
    bool red = false;
    bool traceTiming = false;
    std::optional<int> sharedRgbFd;
  };

  // One graph per process. Only the wire thread advances Motion and admits images.
  class Graph
  {
    struct Robot;
    std::unique_ptr<Robot> robot;

  public:
    explicit Graph(const SettingsArgs& settings);
    ~Graph();
    void motion(std::shared_ptr<const Sample> sample);
    void camera(std::shared_ptr<const Sample> sample, uint64_t received);
    void drain();
    Result snapshot();
  };
}
