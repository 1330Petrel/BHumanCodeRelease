set(MUJOCO_REPLAY_OBSERVER "" CACHE FILEPATH "Optional source defining recordMicro and reportMicro")
set(MUJOCO_CACHE_AUDIT "" CACHE FILEPATH "Optional perception cache reader with its own main")
set(MUJOCO_BALL_PHYSICS "" CACHE FILEPATH "Optional rolling-ball driver with its own main")

function(add_mujoco_tool target)
  add_executable(${target} EXCLUDE_FROM_ALL ${ARGN})
  set_target_properties(${target} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${OUTPUT_PREFIX}/Build/${PLATFORM}/${target}/$<CONFIG>"
      FOLDER Apps)
  target_link_libraries(${target} PRIVATE Flags::Default)
endfunction()

function(add_mujoco_app target app)
  set(root "${BHUMAN_PREFIX}/Src/Apps/${app}")
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${root}/*.cpp" "${root}/*.h")
  add_mujoco_tool(${target} ${sources} ${ARGN})
  target_include_directories(${target} PRIVATE "${root}")
  target_link_libraries(${target} PRIVATE B-Human Framework Streaming)
  source_group(TREE "${root}" FILES ${sources})
endfunction()

add_mujoco_app(MujocoReplay MujocoReplay)
if(UNIX)
  add_mujoco_app(MujocoK1 MujocoK1)
endif()

if(MUJOCO_REPLAY_OBSERVER)
  # Only the alternate entry point registers callbacks. Both use the same module objects.
  add_mujoco_app(MujocoReplayObserver MujocoReplay "${MUJOCO_REPLAY_OBSERVER}")
  target_compile_definitions(MujocoReplayObserver PRIVATE MUJOCO_REPLAY_OBSERVER)
endif()

if(MUJOCO_CACHE_AUDIT)
  add_mujoco_tool(cache_audit "${MUJOCO_CACHE_AUDIT}")
  target_link_libraries(cache_audit PRIVATE B-Human Framework Streaming)
endif()

if(MUJOCO_BALL_PHYSICS)
  add_mujoco_tool(ball_physics "${MUJOCO_BALL_PHYSICS}" "${BHUMAN_PREFIX}/Src/Tools/Modeling/BallPhysics.cpp")
  target_include_directories(ball_physics PRIVATE "${BHUMAN_PREFIX}/Src")
  target_include_directories(ball_physics SYSTEM PRIVATE "${BHUMAN_PREFIX}/Util/BoosterRoboticsSDK/include/booster/third_party")
  target_link_libraries(ball_physics PRIVATE Streaming Eigen::Eigen)
endif()
