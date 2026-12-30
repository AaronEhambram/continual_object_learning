"""Start RGB-D acquisition from a color-capable ASUS Xtion camera."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'device_id', default_value='#1', description='OpenNI2 device identifier.',
        ),
        DeclareLaunchArgument(
            'rgb_camera_info_url',
            default_value='package://continual_object_learning/config/xtion_rgb.yaml',
            description='RGB calibration URL.',
        ),
        DeclareLaunchArgument(
            'depth_camera_info_url',
            default_value='package://continual_object_learning/config/xtion_depth.yaml',
            description='Depth calibration URL.',
        ),
        DeclareLaunchArgument(
            'depth_registration', default_value='false',
            description='Align the depth image with the RGB optical frame.',
        ),
        Node(
            package='openni2_camera',
            executable='openni2_camera_driver',
            namespace='camera',
            name='driver',
            parameters=[{
                'device_id': ParameterValue(LaunchConfiguration('device_id'), value_type=str),
                'rgb_camera_info_url': ParameterValue(
                    LaunchConfiguration('rgb_camera_info_url'), value_type=str,
                ),
                'depth_camera_info_url': ParameterValue(
                    LaunchConfiguration('depth_camera_info_url'), value_type=str,
                ),
                'color_depth_synchronization': True,
                'use_device_time': True,
                'color_time_offset': 0.0,
                'depth_time_offset': 0.0,
                'depth_registration': ParameterValue(LaunchConfiguration('depth_registration'), value_type=bool),
                'rgb_frame_id': 'camera_rgb_optical_frame',
                'depth_frame_id': 'camera_depth_optical_frame',
            }],
            output='screen',
        ),
    ])
