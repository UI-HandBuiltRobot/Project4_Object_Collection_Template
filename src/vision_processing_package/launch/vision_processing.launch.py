from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from datetime import datetime

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def generate_launch_description():
    """Build launch graph for camera, vision inference, and bbox-to-xyz service nodes."""
    log_dir_arg = DeclareLaunchArgument(
        'log_dir',
        default_value='/tmp/node_logs/' + timestamp + '_vision_processing',
    )

    venv_arg = DeclareLaunchArgument(
        'venv',
        default_value='',
        description='Optional Python executable prefix for vision nodes',
    )

    launch_bbox_to_xyz_arg = DeclareLaunchArgument(
        'launch_bbox_to_xyz',
        default_value='true',
        description='Whether to launch the bbox_to_xyz service node',
    )

    launch_usb_cam_arg = DeclareLaunchArgument(
        'launch_usb_cam',
        default_value='true',
        description='Whether to launch usb_cam camera publisher node',
    )

    log_dir = LaunchConfiguration('log_dir')
    venv = LaunchConfiguration('venv')

    set_log_dir = SetEnvironmentVariable(
        name='ROS_LOG_DIR',
        value=log_dir
    )

    obj_det_node = Node(
        package='vision_processing_package',
        executable='process_object_vision.py',
        name='vision_inference_service_v2',
        prefix=[venv],
        output='both',
        arguments=['--ros-args', '--log-file-name', 'vision_inference_service_v2'],
    )

    bbox_to_xyz_node = Node(
        package='vision_processing_package',
        executable='bbox_to_xyz_service.py',
        name='bbox_to_xyz_node',
        output='both',
        condition=IfCondition(LaunchConfiguration('launch_bbox_to_xyz')),
    )

    usb_cam_node = Node(
        package='usb_cam',
        executable='usb_cam_node_exe',
        name='usb_cam_node',
        output='both',
        parameters=[{
            'video_device': '/dev/video3',
            'image_width': 1920,
            'image_height': 1080,
            'framerate': 10.0,
            'pixel_format': 'mjpeg2rgb',
        }],
        remappings=[('/image_raw', 'camera1/image_raw')],
        condition=IfCondition(LaunchConfiguration('launch_usb_cam')),
    )

    return LaunchDescription([
        venv_arg,
        log_dir_arg,
        launch_bbox_to_xyz_arg,
        launch_usb_cam_arg,
        set_log_dir,
        usb_cam_node,
        obj_det_node,
        bbox_to_xyz_node,
    ])

