cmake_minimum_required(VERSION 3.8)
project(yolo_gui)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(yolo_detector REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  yolo_gui/__init__.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME detection_gui_node
)

ament_package()