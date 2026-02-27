"""
HumanoidStandup-v5 Training and Visualization Script

This script trains an RL agent on the HumanoidStandup-v5 environment
and provides visualization capabilities.

Requirements:
    pip install gymnasium[mujoco] stable-baselines3[extra]
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import os
import imageio


def make_env(env_id: str, rank: int = 0, seed: int = 0, render_mode: str = None):
    """
    Create and configure a Gymnasium environment.
    
    Args:
        env_id: Environment ID
        rank: Process rank for parallel environments
        seed: Random seed
        render_mode: Render mode (None, 'human', 'rgb_array')
    
    Returns:
        Configured environment
    """
    def _init():
        env = gym.make(env_id, render_mode=render_mode)
        # env = gym.wrappers.TransformReward(env, lambda r:r * 0.01)
        env = Monitor(env)  # Track statistics
        env.reset(seed=seed + rank)
        return env
    return _init


def train_agent(
    total_timesteps: int = 5_000_000,  # Increased default for better learning
    n_envs: int = 4,
    learning_rate: float = 3e-4,
    tensorboard_log: str = "./tensorboard_logs/",
    save_path: str = "./models/humanoid_standup_ppo"
):
    """
    Train a PPO agent on HumanoidStandup-v5.
    
    Args:
        total_timesteps: Total number of timesteps for training
        n_envs: Number of parallel environments
        learning_rate: Learning rate for PPO
        tensorboard_log: Directory for TensorBoard logs
        save_path: Path to save the trained model
    """
    print("Creating HumanoidStandup-v5 environment...")

    # Learning rate schedule (linear decay) to stabilize late training
    def linear_schedule(initial_value: float):
        """
        Linear learning rate schedule.
        progress_remaining goes from 1 (start) to 0 (end).
        """
        def func(progress_remaining: float) -> float:
            return progress_remaining * initial_value
        return func
    
    if n_envs > 1:
        env = SubprocVecEnv([make_env("HumanoidStandup-v5", i) for i in range(n_envs)])
    else:
        env = DummyVecEnv([make_env("HumanoidStandup-v5", 0)])

    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    eval_env = DummyVecEnv([make_env("HumanoidStandup-v5", 100)])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,   # 평가에서는 보상 원래 스케일
        clip_obs=10.0,
    )

    
    eval_env.training = False
    eval_env.norm_reward = False

    eval_env.obs_rms = env.obs_rms

    print("Environment created!")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Create PPO agent
    # Hyperparameters optimized for HumanoidStandup-v5:
    # - n_epochs=20: More optimization epochs per update improves sample efficiency
    # - batch_size=128: Larger batches provide more stable gradients
    # - ent_coef=0.01: Small entropy coefficient encourages exploration early in training
    # - total_timesteps: HumanoidStandup typically needs 5-10M timesteps to learn
    print("\nInitializing PPO agent...")
    model = PPO(
        "MlpPolicy",
        env,
        # Linear learning rate decay (helps prevent late-training instability / KL spikes)
        learning_rate=linear_schedule(learning_rate),
        n_steps=2048,  # Steps per update
        batch_size=512,  # Increased for better stability
        n_epochs=10,  # Increased for better sample efficiency
        gamma=0.99,  # Discount factor
        gae_lambda=0.95,
        clip_range=0.2,  # Smaller clip range to avoid large policy updates
        ent_coef=0.01,  # Higher entropy to encourage exploration longer
        vf_coef=0.5,  # Value function coefficient
        max_grad_norm=0.5,
        target_kl=None,  # Early stop updates if KL diverges too much
        tensorboard_log=tensorboard_log,
        verbose=1,
        device="cuda"
    )
    
    # Create directories
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    os.makedirs(tensorboard_log, exist_ok=True)
    os.makedirs("./checkpoints/", exist_ok=True)
    
    # Set up callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path="./checkpoints/",
        name_prefix="humanoid_standup",
        save_vecnormalize=True # vec normalize할때는 필요
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_model/",
        log_path="./logs/",
        eval_freq=10000,
        deterministic=True,
        render=False
    )
    
    # Train the agent
    print(f"\nStarting training for {total_timesteps} timesteps...")
    print("You can monitor training progress with: tensorboard --logdir=./tensorboard_logs/")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )
    
    # Save the final model
    print(f"\nSaving model to {save_path}...")
    model.save(save_path)

    # vecnormalize의 경우 env 저장해줘야함. 
    env.save(os.path.join(os.path.dirname(save_path), "vecnormalize.pkl"))    
    # Clean up
    env.close()
    eval_env.close()
    
    print("Training completed!")
    return model


def visualize_agent(model_path: str = "./best_model/best_model", num_episodes: int = 5,
                   render_mode: str = "human"):
    """
    Visualize a trained agent.
    
    Args:
        model_path: Path to the saved model
        num_episodes: Number of episodes to visualize
        render_mode: 'human' for live window, 'rgb_array' for offscreen, 'auto' to detect
    """
    print(f"\nLoading model from {model_path}...")
    
    
    
    # Auto-detect render mode if not specified
    if render_mode == "auto":
        # Check if DISPLAY is available
        if "DISPLAY" in os.environ:
            render_mode = "human"
        else:
            return
    
    env = DummyVecEnv([lambda: gym.make("HumanoidStandup-v5", render_mode=render_mode)])
    env = VecNormalize.load("./checkpoints/vecnormalize.pkl", env)
    env.training = False
    env.norm_reward = False
    
    # Load the trained model
    model = PPO.load(model_path, env=env)

    if render_mode == "human":
        print(f"\nVisualizing {num_episodes} episodes...")
        print("Close the render window to stop visualization.")
    else:
        print(f"\nRendering {num_episodes} episodes (offscreen mode)...")
    
    for episode in range(num_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0
        step_count = 0
        
        print(f"\n=== Episode {episode + 1} ===")
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += float(reward[0])
            step_count += 1
            
            # Print info periodically
            if step_count % 100 == 0:
                print(f"Step {step_count}, Reward: {episode_reward:.2f}")
        
        print(f"Episode {episode + 1} finished!")
        print(f"  Total steps: {step_count}")
        print(f"  Total reward: {episode_reward:.2f}")
        if 'z_distance_from_origin' in info:
            print(f"  Final Z-distance: {info['z_distance_from_origin']:.2f}")
    
    env.close()
    print("\nVisualization completed!")


def test_agent(model_path: str = "./models/humanoid_standup_ppo", num_episodes: int = 10):
    """
    Test a trained agent without visualization.
    
    Args:
        model_path: Path to the saved model
        num_episodes: Number of episodes to test
    """
    print(f"\nLoading model from {model_path}...")
    
    # Load the trained model
    model = PPO.load(model_path)
    
    # Create environment without rendering for faster testing
    env = gym.make("HumanoidStandup-v5")
    
    print(f"\nTesting agent for {num_episodes} episodes...")
    
    rewards = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        step_count = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            step_count += 1
        
        rewards.append(episode_reward)
        episode_lengths.append(step_count)
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step_count}")
    
    env.close()
    
    # Print statistics
    print(f"\n=== Test Results ===")
    print(f"Mean reward: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
    print(f"Mean episode length: {np.mean(episode_lengths):.2f} +/- {np.std(episode_lengths):.2f}")
    print(f"Best reward: {np.max(rewards):.2f}")
    print(f"Worst reward: {np.min(rewards):.2f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train or visualize HumanoidStandup-v5 agent")
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "visualize", "test", "record"],
        help="Mode: train, visualize, test, or record (record saves videos)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./checkpoints/humanoid_standup_29760000_steps.zip",
        help="Path to the model (for visualize/test modes)"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=3_000_000,
        help="Number of timesteps for training (recommended: 5M-10M for HumanoidStandup)"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes for visualization/testing"
    )
    parser.add_argument(
        "--n_envs",
        type=int,
        default=32,
        help="Number of parallel environments for training"
    )
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_agent(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            save_path=args.model_path
        )
    elif args.mode == "visualize":
        visualize_agent(model_path=args.model_path, num_episodes=args.episodes)
    elif args.mode == "test":
        test_agent(model_path=args.model_path, num_episodes=args.episodes)
    elif args.mode == "record":
        record_video(model_path=args.model_path, num_episodes=args.episodes)