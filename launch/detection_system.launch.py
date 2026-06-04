import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='yolo_detector',
            executable='yolo_detector_node',
            name='yolo_detector_node',
            output='screen'
        ),
        Node(
            package='yolo_gui',
            executable='detection_gui_node',
            name='detection_gui_node',
            output='screen'
        )
    ])