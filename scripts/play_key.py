from legged_gym.envs import *
from legged_gym.utils import get_args, export_policy_as_jit, task_registry, Logger
import os
import torch
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

LEGGED_GYM_ROOT_DIR = os.path.abspath(".")

class TeleopSubscriber(Node):
    def __init__(self, env, policy):
        super().__init__('teleop_subscriber')
        self.subscription = self.create_subscription(
            Twist,
            '/cmd_vel',  # ROS2 topic for Twist messages
            self.listener_callback,
            10)
        self.subscription  # Prevent unused variable warning
        self.env = env
        self.policy = policy
        self.obs = env.get_observations()
        print("Teleop Node initialized! Use keyboard inputs to move the robot.")

    def listener_callback(self, msg):
        # Convert Twist linear.x and angular.z to Isaac Gym commands
        linear_x = msg.linear.x
        linear_y = msg.linear.y
        angular_z = msg.angular.z

        # Update commands in Isaac Gym environment
        command = [linear_x, linear_y, angular_z]  # Modify for your robot's command format
        command_tensor = torch.tensor(command, device=self.env.device)
        self.env.commands[:] = command_tensor.repeat(self.env.num_envs, 1)

        # Step through the Isaac Gym environment
        actions = self.policy(self.obs.detach())
        self.obs, _, _, _, _ = self.env.step(actions.detach())

        print(f"Received Twist: Linear_X={linear_x}, Linear_Y={linear_y}, Angular_Z={angular_z}")

def play_with_teleop(args):
    # Prepare environment
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 50)
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    train_cfg.runner.resume = True
    ppo_runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)

    # Initialize ROS2
    rclpy.init()
    teleop_node = TeleopSubscriber(env, policy)

    # Spin ROS2 Node to listen for Twist messages
    try:
        rclpy.spin(teleop_node)
    except KeyboardInterrupt:
        print("Shutting down teleop...")
    finally:
        teleop_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    args = get_args()
    play_with_teleop(args)
