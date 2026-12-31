set(TESTS_ROOT_DIR "${BHUMAN_PREFIX}/Src/Apps/Tests")
set(TESTS_OUTPUT_DIR "${OUTPUT_PREFIX}/Build/${PLATFORM}/Tests/$<CONFIG>")

file(GLOB_RECURSE TESTS_SOURCES CONFIGURE_DEPENDS
    "${TESTS_ROOT_DIR}/*.cpp" "${TESTS_ROOT_DIR}/*.h")

if(MINIMAL_PROJECT)
  add_executable(Tests EXCLUDE_FROM_ALL ${TESTS_SOURCES})
else()
  add_executable(Tests MACOSX_BUNDLE ${TESTS_SOURCES})
  set_property(TARGET Tests PROPERTY MACOSX_BUNDLE_INFO_PLIST "${TESTS_ROOT_DIR}/Info.plist")
  set_property(TARGET Tests PROPERTY XCODE_GENERATE_SCHEME ON)
  set_property(TARGET Tests PROPERTY XCODE_ATTRIBUTE_LD_RUNPATH_SEARCH_PATHS "@loader_path/../../../../../../../Util/onnxruntime/lib/${PLATFORM}")
  if(MACOS AND NOT DEFINED ENV{NO_XCTEST})
    target_sources(Tests PRIVATE "${TESTS_ROOT_DIR}/Test.mm")
    set_property(TARGET Tests PROPERTY XCODE_PRODUCT_TYPE "com.apple.product-type.bundle.unit-test")
  endif()
endif()

set_property(TARGET Tests PROPERTY RUNTIME_OUTPUT_DIRECTORY "${TESTS_OUTPUT_DIR}")
set_property(TARGET Tests PROPERTY FOLDER Apps)

target_include_directories(Tests PRIVATE "${TESTS_ROOT_DIR}")

if(MACOS)
  target_link_libraries(Tests PRIVATE ${APP_KIT_FRAMEWORK})
endif()

target_link_libraries(Tests PRIVATE B-Human)
target_link_libraries(Tests PRIVATE Framework)
target_link_libraries(Tests PRIVATE Math)
target_link_libraries(Tests PRIVATE Platform)
target_link_libraries(Tests PRIVATE Streaming)
target_link_libraries(Tests PRIVATE GTest::GTest)

target_compile_definitions(Tests PRIVATE GTEST_DONT_DEFINE_FAIL GTEST_DONT_DEFINE_TEST GTEST_HAS_TR1_TUPLE=0)

target_link_libraries(Tests PRIVATE Flags::DebugInDevelop)

source_group(TREE "${TESTS_ROOT_DIR}" FILES ${TESTS_SOURCES})

if(WINDOWS)
  add_custom_command(TARGET Tests POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CONTROLLER_DYLIBS} "$<TARGET_FILE:FFTW::FFTW>" "$<TARGET_FILE:FFTW::FFTWF>" "$<TARGET_FILE_DIR:Tests>")
endif()
