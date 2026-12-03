if(UNIX)
  add_executable(MujocoK1 EXCLUDE_FROM_ALL
      "${BHUMAN_PREFIX}/Src/Apps/MujocoK1/Main.cpp"
      "${BHUMAN_PREFIX}/Src/Apps/MujocoK1/Protocol.h")
  set_property(TARGET MujocoK1 PROPERTY RUNTIME_OUTPUT_DIRECTORY
      "${OUTPUT_PREFIX}/Build/${PLATFORM}/MujocoK1/$<CONFIG>")
  set_property(TARGET MujocoK1 PROPERTY FOLDER Apps)
  target_link_libraries(MujocoK1 PRIVATE B-Human Framework Streaming Flags::Default)
endif()
