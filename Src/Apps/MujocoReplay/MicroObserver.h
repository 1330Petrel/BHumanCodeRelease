/** Graph requirements of the optional native feature recorder and observer. */
#pragma once

#include "Framework/Configuration.h"
#include "Modules/Infrastructure/MujocoReplayProvider/ReplayManifest.h"
#include "Threads/MujocoReplay.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

void recordMicro(const Blackboard&, unsigned);
void reportMicro(std::ostream&, const Blackboard&);

namespace MicroObserver
{
  template<typename Require>
  void configure(const Configuration& config, const ReplayManifest& input, Require require)
  {
    if(input.modeling)
    {
      for(const char* name : {"SkillRequest", "ActivationGraph", "MotionRequest"})
        require(1, name);
      if(input.simulated && std::getenv("MICRO_ROBOTS"))
        for(const char* name : {"ObstacleModel", "GlobalOpponentsModel", "GlobalTeammatesModel"})
          require(1, name);
    }
    const auto& providers = config.threads[0].representationProviders;
    const bool captured = std::any_of(providers.begin(), providers.end(), [](const auto& entry)
    { return entry.provider == "CapturedMicro"; });
    if(captured || std::getenv("MICRO_RECORD"))
    {
      const char* cache = std::getenv("MICRO_CACHE");
      if(!cache || !std::filesystem::is_directory(cache))
        throw std::runtime_error("expected an observer cache directory in MICRO_CACHE");
      if(captured)
      {
        const char* observations = std::getenv("MICRO_OBSERVATIONS");
        if(!observations || !std::filesystem::is_regular_file(observations))
          throw std::runtime_error("missing MICRO_OBSERVATIONS");
        input.protect(observations);
      }
      if(std::getenv("MICRO_RECORD"))
      {
        if(captured)
          throw std::runtime_error("cannot record over a replayed observer cache");
        for(const char* name : {"FieldLines", "FieldLineIntersections", "CenterCircleWithLine", "CirclePercept",
                                "PenaltyMarkPercept", "FieldBoundary", "RobotPercept"})
          require(0, name);
      }
    }
    MujocoReplay::setObserver(recordMicro, reportMicro);
  }
}
