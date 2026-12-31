/** Drive the native K1 graph on the external simulator's 10 ms Motion clock. */

#include "Graph.h"
#include "Transport.h"
#include "Representations/Communication/GameControllerData.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>

using namespace MujocoK1;

namespace
{
  SettingsArgs parseArgs(int argc, char** argv)
  {
    SettingsArgs options;
    if(argc % 2 != 1)
      throw std::runtime_error("expected a value for each option");
    for(int index = 1; index < argc; index += 2)
    {
      const std::string option = argv[index];
      const std::string value = argv[index + 1];
      if(option == "--root")
        options.root = std::filesystem::absolute(value);
      else if(option == "--obs-rgb-fd")
        options.sharedRgbFd = static_cast<int>(parseUnsigned(value, std::numeric_limits<int>::max()));
      else if(option == "--vision" && value == "rgb")
        options.vision = Vision::rgb;
      else if(option == "--vision" && value == "geometry")
        options.vision = Vision::geometry;
      else if(option == "--vision" && value == "external")
        options.vision = Vision::external;
      else if(option == "--camera-hz")
      {
        options.cameraHz = parseUnsigned(value, 1000 / motionPeriodMs);
        if(!options.cameraHz)
          throw std::runtime_error("expected positive --camera-hz");
      }
      else if(option == "--ball-profile" && (value == "default" || value == "touchline"))
        options.touchlineBall = value == "touchline";
      else if(option == "--diagnostics" && (value == "on" || value == "off"))
        options.diagnostics = value == "on";
      else if(option == "--team")
        options.team = parseUnsigned(value, 255);
      else if(option == "--opponent-team")
        options.opponent = parseUnsigned(value, 255);
      else if(option == "--player")
        options.player = parseUnsigned(value, 255);
      else if(option == "--players")
        options.players = parseUnsigned(value, 255);
      else if(option == "--seed")
        options.seed = parseUnsigned(value);
      else if(option == "--location")
        options.location = value;
      else if(option == "--active-players" || option == "--opponent-active-players")
      {
        auto& players = option == "--active-players" ? options.activePlayers : options.activeOpponents;
        if(!players.empty())
          throw std::runtime_error("repeated roster option: " + option);
        if(value.empty() || value.back() == ',')
          throw std::runtime_error("empty K1 player number");
        std::istringstream roster(value);
        for(std::string number; std::getline(roster, number, ',');)
        {
          const auto player = parseUnsigned(number, 255);
          if(std::find(players.begin(), players.end(), player) != players.end())
            throw std::runtime_error("duplicate player in " + option);
          players.push_back(player);
        }
      }
      else if(option == "--side" && (value == "blue" || value == "red"))
        options.red = value == "red";
      else
        throw std::runtime_error("unknown option or value: " + option + ' ' + value);
    }
    if(options.root.empty() || !options.team || options.team > 255 || !options.opponent ||
       options.opponent > 255 || options.team == options.opponent ||
       !options.player || options.player > options.players || options.players > MAX_NUM_PLAYERS)
      throw std::runtime_error("expected --root, distinct team IDs and a player on the K1 roster");
    if(options.activePlayers.empty())
      options.activePlayers.push_back(options.player);
    const auto outsideRoster = [&](unsigned number) { return !number || number > options.players; };
    if(std::any_of(options.activePlayers.begin(), options.activePlayers.end(), outsideRoster) ||
       std::any_of(options.activeOpponents.begin(), options.activeOpponents.end(), outsideRoster) ||
       std::find(options.activePlayers.begin(), options.activePlayers.end(), options.player) == options.activePlayers.end())
      throw std::runtime_error("active players must belong to the K1 roster and contain --player");
    // Competition rules and the loaded directory must match even on case-insensitive volumes.
    const auto locations = std::filesystem::directory_iterator(options.root / "Config/Locations");
    if(std::none_of(begin(locations), end(locations), [&](const auto& entry)
       { return entry.path().filename() == options.location && entry.is_directory(); }))
      throw std::runtime_error("unknown B-Human location: " + options.location);
    if(const char* trace = std::getenv("BH_K1_TIMING"))
      options.traceTiming = std::string_view(trace) == "1";
    return options;
  }

  void run(const SettingsArgs& options)
  {
    const char* mode = std::getenv("BH_K1_CAMERA_EVENT_READY");
    const auto events = negotiate(options.vision, mode ? mode : "", options.sharedRgbFd.has_value());
    Transport wire(options.sharedRgbFd);
    if(options.traceTiming)
      std::fprintf(stderr, "MujocoK1 timing {\"stage\":\"header\",\"clock\":\"%s\"}\n", timingClockName);

    // Each simulated player owns its own ONNX pool.
    if(setenv("BH_ONNX_THREADS", "1", 0) != 0)
      throw std::runtime_error("cannot configure K1 inference threads");
    Graph graph(options);
    wire.ready(events);
    Admission admission;
    std::shared_ptr<const Sample> committed;
    const auto publish = [&]
    {
      const auto result = graph.snapshot();
      wire.send(reply(*committed, result));
      admission.acknowledge(result.observation.cognitionMs);
    };

    std::string line;
    while(std::getline(std::cin, line))
    {
      if(std::cin.eof())
        throw std::runtime_error("incomplete STEP header");
      if(line == "DRAIN")
      {
        if(!committed)
          throw std::runtime_error("expected DRAIN after a K1 Motion tick");
        graph.drain();
        publish();
        continue;
      }

      // Stage the complete request before changing either the clock or the graph.
      auto next = std::make_shared<Sample>(parseHeader(line, options.vision, events));
      auto proposed = admission;
      proposed.admit(*next);
      const uint64_t received = wire.receiveImage(*next, options.traceTiming);
      admission = proposed;
      if(next->observationOnly())
      {
        // Camera calibration follows exposure. Game state follows committed Motion.
        next->gameState = committed->gameState;
        next->kickingTeam = committed->kickingTeam;
        next->secondsRemaining = committed->secondsRemaining;
        next->penalty = committed->penalty;
        graph.camera(next, received);
        wire.send("ACCEPTED " + std::to_string(next->step) + ' ' + std::to_string(next->sourceMs) +
                  ' ' + std::to_string(next->captureMs) + '\n');
        continue;
      }

      graph.motion(next);
      committed = next;
      if(next->cameraDue())
      {
        graph.camera(next, received);
        if(next->action != Action::pipeline)
          graph.drain();
      }
      publish();
    }
    if(std::cin.bad())
      throw std::runtime_error("K1 input stream failed");
    graph.drain();
  }
}

int main(int argc, char** argv)
{
  try
  {
    run(parseArgs(argc, argv));
  }
  catch(const std::exception& error)
  {
    std::cerr << "MujocoK1: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
