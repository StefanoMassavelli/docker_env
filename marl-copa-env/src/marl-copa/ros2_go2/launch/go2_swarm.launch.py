"""Launch file to spawn multiple Unitree Go2 decentralized consensus nodes."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Return a LaunchDescription with three consensus nodes (robot ids go2_0 .. go2_2)."""
    ld = LaunchDescription()

    # Launch a swarm of 3 Go2 robots
    for i in range(3):
        node = Node(
            package='ros2_go2',
            executable='go2_consensus_node',
            name=f'go2_node_{i}',
            parameters=[{
                'robot_id': f'go2_{i}',
                'model_path': 'export/go2/policy_go2.onnx',
                'comm_range_meters': 15.0,
                # 0 = derive metres per MPE unit from comm_range_meters / training comm_range.
                'world_scale_m': 0.0,
                # Colour skills (3) and speed of this robot, in the training ranges.
                'attributes': [0.5, 0.5, 0.5, 0.5],
                'max_linear_vel': 0.8,
                'rate_hz': 10.0
            }],
            output='screen'
        )
        ld.add_action(node)

    return ld

