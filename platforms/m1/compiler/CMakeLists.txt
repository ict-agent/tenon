add_library(TenonM1Passes STATIC
  lib/Passes/M1MatmulSchedulePass.cpp
  lib/Passes/M1ConvSchedulePass.cpp
  lib/Passes/M1AttnSchedulePass.cpp
)

target_include_directories(TenonM1Passes PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(TenonM1Passes PUBLIC
  TenonPasses
)

add_subdirectory(lib/Target/Metal)
