#!/usr/bin/env python3
"""ROS2 Node for Unitree Go2: Executes Decentralized Consensus MARL Policy."""
import json
import math
import time
from pathlib import Path

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
except ImportError:
    # Allow testing without ROS2 installed
    Node = object
    Odometry = String = None

try:
    from ros2_go2 import policy_io
except ImportError:  # running from a source checkout without the package installed
    import policy_io


class Go2ConsensusNode(Node):
    """ROS2 node running an exported policy on one Go2 together with its peers.

    Every robot broadcasts its raw state on ``/swarm/consensus``; each robot puts
    itself in agent slot 0 and in-range peers in the next slots, so the policy's
    consensus network runs over the same neighbourhood as in training.

    Topics:
        subscribes ``/<robot_id>/odom`` (Odometry) and ``/swarm/consensus`` (String, JSON);
        publishes ``/<robot_id>/cmd_vel`` (Twist) and ``/swarm/consensus``.
    Parameters: robot_id, model_path (.onnx or TorchScript .pt, with metadata.json
    next to it), comm_range_meters, world_scale_m (metres per MPE unit; 0 derives
    it as comm_range_meters / training comm_range), attributes (3 colour skills
    and a speed, as in training), max_linear_vel, rate_hz.
    Limitation: the robot has no perception of resources or the invader, so only
    the home base (odometry origin) is given to the policy as a landmark.
    """
    def __init__(self):
        """Read the parameters, load the model and set up topics and the control timer."""
        super().__init__('go2_consensus_node')

        # Declare parameters
        self.declare_parameter('robot_id', 'go2_0')
        self.declare_parameter('model_path', 'export/go2/policy_go2.onnx')
        self.declare_parameter('comm_range_meters', 15.0)
        self.declare_parameter('world_scale_m', 0.0)
        self.declare_parameter('attributes', [0.5, 0.5, 0.5, 0.5])
        self.declare_parameter('max_linear_vel', 0.8)
        self.declare_parameter('rate_hz', 10.0)

        self.robot_id = self.get_parameter('robot_id').value
        self.model_path = Path(self.get_parameter('model_path').value).resolve()
        self.comm_range = float(self.get_parameter('comm_range_meters').value)
        self.attributes = [float(v) for v in self.get_parameter('attributes').value]
        self.max_linear_vel = float(self.get_parameter('max_linear_vel').value)
        rate_hz = float(self.get_parameter('rate_hz').value)

        meta_path = self.model_path.parent / 'metadata.json'
        self.meta = dict(policy_io.default_meta())
        if meta_path.is_file():
            self.meta.update(json.loads(meta_path.read_text()))
        scale = float(self.get_parameter('world_scale_m').value)
        self.scale = scale if scale > 0 else self.comm_range / float(self.meta['comm_range'])
        if len(self.attributes) != self.meta['attribute_dim']:
            raise ValueError('attributes must have {} values'.format(self.meta['attribute_dim']))

        # Own state (odometry frame, metres) and the last action taken.
        self.state = dict(x=0.0, y=0.0, vx=0.0, vy=0.0, hold=0, at=-1, attributes=self.attributes)
        self.yaw = 0.0
        self.has_odom = False
        self.prev_action = 0
        self.rnn_hidden = None

        # Latest state message of every peer: robot_id -> dict (+ receive time).
        self.neighbor_states = {}

        self.engine_type, self.session = self.load_inference_engine(self.model_path)
        self.get_logger().info(f"Loaded policy model ({self.engine_type}) from: {self.model_path}")

        self.odom_sub = self.create_subscription(Odometry, f'/{self.robot_id}/odom', self.odom_callback, 10)
        self.consensus_sub = self.create_subscription(String, '/swarm/consensus', self.consensus_callback, 10)
        self.cmd_vel_pub = self.create_publisher(Twist, f'/{self.robot_id}/cmd_vel', 10)
        self.consensus_pub = self.create_publisher(String, '/swarm/consensus', 10)

        self.timer = self.create_timer(1.0 / rate_hz, self.control_loop)
        self.get_logger().info(f"Go2 Consensus Node started for [{self.robot_id}] at {rate_hz} Hz, "
                               f"{self.scale:.2f} m per MPE unit")

    def load_inference_engine(self, path):
        """Loads either ONNX runtime session or TorchScript model."""
        if str(path).endswith('.onnx'):
            try:
                import onnxruntime as ort
                session = ort.InferenceSession(str(path))
                return 'onnx', session
            except ImportError:
                self.get_logger().warn("onnxruntime not found, trying PyTorch...")
                path = Path(str(path)[:-len('.onnx')] + '.pt')
        import torch
        model = torch.jit.load(str(path), map_location='cpu')
        model.eval()
        return 'torchscript', model

    def odom_callback(self, msg):
        """Store position, velocity (rotated into the odometry frame) and yaw."""
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)
        # Odometry twist is in the body frame; the policy works in the world frame.
        bvx, bvy = msg.twist.twist.linear.x, msg.twist.twist.linear.y
        self.state.update(
            x=msg.pose.pose.position.x, y=msg.pose.pose.position.y,
            vx=math.cos(self.yaw) * bvx - math.sin(self.yaw) * bvy,
            vy=math.sin(self.yaw) * bvx + math.cos(self.yaw) * bvy)
        self.has_odom = True

    def consensus_callback(self, msg):
        """Remember the latest state of every other robot (malformed messages are ignored)."""
        try:
            data = json.loads(msg.data)
            sender_id = data.get('sender_id')
            if sender_id and sender_id != self.robot_id:
                state = {k: data[k] for k in ('x', 'y', 'vx', 'vy', 'hold', 'at', 'attributes', 'prev_action')}
                if len(state['attributes']) != self.meta['attribute_dim']:
                    return
                state['received'] = time.time()
                self.neighbor_states[sender_id] = state
        except Exception:
            pass

    def broadcast_state(self):
        """Broadcast own state so that peers can include this robot in their consensus."""
        msg = String()
        msg.data = json.dumps(dict(self.state, sender_id=self.robot_id,
                                   prev_action=self.prev_action, timestamp=time.time()))
        self.consensus_pub.publish(msg)

    def control_loop(self):
        """One control tick: pick in-range peers, run the policy, broadcast, publish cmd_vel."""
        if not self.has_odom:
            return
        now = time.time()
        fresh = [s for s in self.neighbor_states.values() if now - s['received'] <= 1.0]
        peers = policy_io.select_peers(self.state, fresh, self.comm_range, self.meta['n_agents'] - 1)
        inputs = policy_io.build_inputs(self.state, peers, [self.prev_action] + [p['prev_action'] for p in peers],
                                        self.scale, self.meta, rnn_hidden=self.rnn_hidden)
        action = self.step_policy(inputs)
        self.prev_action = action
        self.broadcast_state()

        vx, vy, wz = policy_io.action_to_cmd_vel(action, self.yaw, self.max_linear_vel)
        twist = Twist()
        twist.linear.x = float(vx)
        twist.linear.y = float(vy)
        twist.angular.z = float(wz)
        self.cmd_vel_pub.publish(twist)

    def step_policy(self, inputs):
        """Run the exported model on inputs from policy_io.build_inputs; return the action.

        Keeps slot 0's new GRU state for the next tick.
        """
        if self.engine_type == 'onnx':
            action, q_vals, next_hidden, z = self.session.run(None, inputs)
            self.rnn_hidden = next_hidden[0]
            return int(action)
        import torch
        with torch.no_grad():
            args = [torch.from_numpy(inputs[k]) for k in ('observation', 'entities', 'attributes',
                    'local_mask', 'full_mask', 'rnn_hidden', 'prev_action')]
            action, q_vals, next_hidden, z = self.session(*args)
        self.rnn_hidden = next_hidden[0].numpy()
        return int(action)


def main(args=None):
    """Entry point (``ros2 run ros2_go2 go2_consensus_node``); exits early without rclpy."""
    if Node is object:
        print("ROS2 (rclpy) is not installed in this environment. Run inside a ROS2 Humble/Foxy container.")
        return
    rclpy.init(args=args)
    node = Go2ConsensusNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
