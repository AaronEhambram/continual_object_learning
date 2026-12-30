"""Start the Xtion driver and the object discovery node."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    xtion_launch = Path(__file__).with_name('xtion.launch.py')
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(xtion_launch)),
        ),
        Node(
            package='continual_object_learning',
            executable='object_discovery_node',
            output='screen',
        ),
    ])
