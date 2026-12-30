"""Start the Xtion driver and the object discovery node."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    launch_dir = Path(__file__).resolve().parent
    xtion_launch = launch_dir / 'xtion.launch.py'
    if not xtion_launch.is_file():
        # In the source tree, the camera launch lives under sensor/launch.
        xtion_launch = launch_dir.parent / 'sensor' / 'launch' / 'xtion.launch.py'

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(xtion_launch)),
            launch_arguments={'depth_registration': 'true'}.items(),
        ),
        Node(
            package='continual_object_learning',
            executable='object_discovery_node',
            output='screen',
        ),
    ])
