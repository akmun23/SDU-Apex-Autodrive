cmake_minimum_required(VERSION 3.18)
project(f1tenth_localization LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61 86 89)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sdu_apex_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

find_package(CUDAToolkit REQUIRED)

add_library(gpu_amcl_cuda STATIC
  gpu_amcl_cpp/src/cuda/motion_model_kernels.cu
  gpu_amcl_cpp/src/cuda/sensor_model_kernels.cu
  gpu_amcl_cpp/src/cuda/resampling_kernels.cu
  gpu_amcl_cpp/src/cuda/weight_kernels.cu
  gpu_amcl_cpp/src/cuda/estimate_kernels.cu
  gpu_amcl_cpp/src/cuda/cluster_kernels.cu
)
target_include_directories(gpu_amcl_cuda PUBLIC gpu_amcl_cpp/include)
target_link_libraries(gpu_amcl_cuda CUDA::cudart CUDA::curand)
set_target_properties(gpu_amcl_cuda PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
  CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_library(gpu_amcl_cpp_lib STATIC
  gpu_amcl_cpp/src/helpers/map_utils.cpp
  gpu_amcl_cpp/src/core/motion_model.cpp
  gpu_amcl_cpp/src/core/sensor_model.cpp
  gpu_amcl_cpp/src/core/resampling.cpp
  gpu_amcl_cpp/src/core/particle_filter.cpp
  gpu_amcl_cpp/src/core/amcl_node.cpp
)
target_include_directories(gpu_amcl_cpp_lib PUBLIC gpu_amcl_cpp/include)
target_link_libraries(gpu_amcl_cpp_lib gpu_amcl_cuda Eigen3::Eigen CUDA::cudart CUDA::curand)
ament_target_dependencies(gpu_amcl_cpp_lib
  rclcpp sensor_msgs nav_msgs geometry_msgs std_msgs)

add_executable(gpu_amcl_cpp_node gpu_amcl_cpp/src/main_amcl.cpp)
target_link_libraries(gpu_amcl_cpp_node gpu_amcl_cpp_lib)
ament_target_dependencies(gpu_amcl_cpp_node rclcpp)

add_executable(sensor_odometry_node
  src/sensor_odometry_node.cpp
  src/odometry_observer.cpp
  src/odometry_pipeline.cpp
  src/sensor_packet_assembler.cpp
  src/plant_odometry_runtime.cpp
  ../f1tenth_mpc/src/unity_source_plant.cpp
  ../f1tenth_mpc/src/unity_source_plant_c.cpp)
target_include_directories(sensor_odometry_node PRIVATE
  include
  ../f1tenth_mpc/include)
ament_target_dependencies(sensor_odometry_node
  rclcpp sensor_msgs nav_msgs geometry_msgs std_msgs
  sdu_apex_msgs)

install(TARGETS sensor_odometry_node gpu_amcl_cpp_node
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})


ament_package()
