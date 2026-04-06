
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, LogInfo, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from datetime import datetime

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

def generate_launch_description():
    """Compose launch actions for GA action server, wrist policy service, and GUI client."""

    log_dir_arg = DeclareLaunchArgument(
        'log_dir',
        default_value='/tmp/node_logs/'+timestamp+'_xarm_ga_test',
        description='Directory to store ROS logs'
    )

    log_dir = LaunchConfiguration('log_dir')

    set_log_dir = SetEnvironmentVariable(
        name='ROS_LOG_DIR',
        value=log_dir
    )

    xarm_action_commander = Node(
        package='xarm_object_collector_package',
        executable='Object_collector_action_server.py',
        name='grasping_commander_action_node',
        output='both',
        arguments=[
                '--ros-args',
                '--log-file-name', 'grasping_commander_action_node']
    )

    q_learning_node = Node(
        package='xarm_object_collector_package',
        executable='q_learning_hand.py',
        name='q_learning_service',
        output='both',
        arguments=[
                '--ros-args',
                '--log-file-name', 'q_learning_service']
    )

    external_dependency_notice = LogInfo(
        msg='Expecting external vision services: get_obj_properties_service'
    )

    grasp_gui_node = Node(
        package='xarm_object_collector_package',
        executable='grasp_action_client_gui.py',
        name='grasp_action_client_gui_node',
        output='both',
        arguments=[
                '--ros-args',
                '--log-file-name', 'grasp_action_client_gui_node']
    )

    return LaunchDescription([
        log_dir_arg,
        set_log_dir,
        external_dependency_notice,
        xarm_action_commander,
        q_learning_node,
        grasp_gui_node,
    ])


