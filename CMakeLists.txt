cmake_minimum_required(VERSION 3.22)
project(Flamboyant VERSION 0.1.0)
set(CMAKE_CXX_STANDARD 17)

include(FetchContent)
FetchContent_Declare(JUCE
  GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
  GIT_TAG 8.0.8
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(Flamboyant
  PRODUCT_NAME "Flamboyant"
  COMPANY_NAME "Homemade"
  PLUGIN_MANUFACTURER_CODE Home
  PLUGIN_CODE Flam
  FORMATS VST3 Standalone)

target_sources(Flamboyant PRIVATE Plugin.cpp)
target_compile_definitions(Flamboyant PUBLIC
  JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(Flamboyant
  PRIVATE juce::juce_audio_utils juce::juce_dsp
  PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
