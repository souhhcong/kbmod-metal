cmake_minimum_required(VERSION 3.23)
if(${CMAKE_VERSION} VERSION_LESS 3.23)
    cmake_policy(VERSION ${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION})
endif()

project(search LANGUAGES CXX)

# Check if we can compile CUDA on this system.
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
  set(HAVE_CUDA 1)
  enable_language(CUDA)
  add_definitions(-DHAVE_CUDA=1 -DHAVE_GPU=1)

  # Set the CUDA compile options if we are using a recent CUDA compiler.
  if (NOT CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 11.0)
    set(CMAKE_CUDA17_STANDARD_COMPILE_OPTION "-std=c++17")
    set(CMAKE_CUDA17_EXTENSION_COMPILE_OPTION "-std=c++17")
  endif()
else()
  message(STATUS "Not building for CUDA.")
  message(STATUS "CMAKE_CUDA_COMPILER = ${CMAKE_CUDA_COMPILER}")
endif()

# Use the Metal backend on Macs. It only needs the Command Line Tools (not all of Xcode).
option(KBMOD_ENABLE_METAL "Build the Metal GPU backend (macOS only)" ON)
if(APPLE AND KBMOD_ENABLE_METAL AND NOT HAVE_CUDA)
  set(HAVE_METAL 1)
  enable_language(OBJCXX)
  add_definitions(-DHAVE_METAL=1 -DHAVE_GPU=1)
else()
  message(STATUS "Not building for Metal.")
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

add_subdirectory(lib/pybind11)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD 17)

include_directories(
    include/
    include/eigen
)


# Create the python module via pybind11.
pybind11_add_module(search MODULE
    src/kbmod/search/bindings.cpp
)

set_target_properties(search PROPERTIES
    CXX_VISIBILITY_PRESET "hidden"
    PREFIX "${PYTHON_MODULE_PREFIX}"
    SUFFIX "${PYTHON_MODULE_EXTENSION}"
)
if(ipo_supported)
    set_property(TARGET search PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# Use aggressive compilation (-O3) and hidden symbol visibility. Do not let the compiler fuse
# multiplies and adds, which by default happens on ARM but not on x86-64 and would make
# the results depend on the platform.
target_compile_options(search PRIVATE $<$<COMPILE_LANGUAGE:CXX>:
    -O3
    -fvisibility=hidden
    -ffp-contract=off
>)

# Link in the OpenMP libraries if they are found.  As of cmake 3.9, it handles setting
# the linking flags and as of cmake 3.12 it works on MacOS (if openmp is installed).
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(search PUBLIC OpenMP::OpenMP_CXX)
    add_definitions(-DHAVE_OPENMP=1)
endif()

# If we have CUDA, build the kernel libraries and link them in as well.
if(HAVE_CUDA)
  message(STATUS "Building CUDA Libraries")
  add_library(searchcu STATIC
      src/kbmod/search/kernels/image_kernels.cu
      src/kbmod/search/kernels/kernel_memory.cu
      src/kbmod/search/kernels/kernels.cu
  )

  set_target_properties(searchcu PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CUDA_VISIBILITY_PRESET "hidden"
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
      CUDA_ARCHITECTURES "all"
      PREFIX "${PYTHON_MODULE_PREFIX}"
      SUFFIX "${PYTHON_MODULE_EXTENSION}"
  )
  if(ipo_supported)
      set_property(TARGET searchcu PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
  endif()

  target_link_libraries(search PRIVATE searchcu)
else()
  message(STATUS "Skipping CUDA Libraries")
endif()

# If we have Metal, do the same for its library.
if(HAVE_METAL)
  message(STATUS "Building Metal Libraries")
  set(METAL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/kbmod/search/kernels/metal)

  # Embed the source of the kernels, which is compiled at run time.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      ${METAL_DIR}/metal_shared.h
      ${METAL_DIR}/search_kernels.metal
  )
  file(READ ${METAL_DIR}/metal_shared.h KBMOD_METAL_SHARED_TEXT)
  file(READ ${METAL_DIR}/search_kernels.metal KBMOD_METAL_KERNEL_TEXT)
  configure_file(${METAL_DIR}/metal_source.h.in ${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/metal/metal_source.h @ONLY)

  add_library(searchmetal STATIC
      ${METAL_DIR}/metal_memory.mm
      ${METAL_DIR}/metal_kernels.mm
  )
  set_target_properties(searchmetal PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      OBJCXX_VISIBILITY_PRESET "hidden"
  )
  target_include_directories(searchmetal PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/metal)
  target_compile_options(searchmetal PRIVATE -O3 -fobjc-arc -ffp-contract=off)
  target_link_libraries(searchmetal PUBLIC "-framework Metal" "-framework Foundation")

  target_link_libraries(search PRIVATE searchmetal)
else()
  message(STATUS "Skipping Metal Libraries")
endif()
