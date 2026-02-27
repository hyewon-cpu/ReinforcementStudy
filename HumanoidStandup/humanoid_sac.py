from pathlib import Path
import gymnasium as gym
import stable_baselines3 
from stable_baselines3 import SAC 
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from stable_baselines3.common.evaluation import evaluate_policy
import wandb
from wandb.integration.sb3 import WandbCallback
import numpy as np 






base_dir = Path(__file__).resolve().parent
video_dir = base_dir/"humonoid_videos"
env = gym.make("HumanoidStandup-v5", render_mode = 'rgb_array')
env = RecordVideo(env, video_folder = str(video_dir), episode_trigger= lambda x: x % 10 ==0)
env = RecordEpisodeStatistics(env)

wandb.login()
number = input("run number:")
notes = input("notes")
run = wandb.init(
    project = "Humanoid_SAC_SB3",
    name = f"run {number}",
    notes = notes,
    sync_tensorboard = True
)





model = SAC("MlpPolicy", env, verbose=1, tensorboard_log = f"{base_dir}/Humanoid_SB3_SAC/{run.id}",  use_sde=True, learning_starts = 10000, gradient_steps = 2, ent_coef = 'auto', target_entropy = -25, sde_sample_freq=4)
model.learn(total_timesteps=500000, log_interval = 4,  callback = WandbCallback(), progress_bar = True)
model.save(f"{base_dir}/Humanoid_SB3_SAC/{run.id}")
mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10)
wandb.log(
    {"test/mean_reward ": mean_reward,
     "teat/std_reward" : std_reward}
)
wandb.finish()


del model
env = gym.make("HumanoidStandup-v5", render_mode = "human") #render_mode= human
model = SAC.load(f"{base_dir}/Humanoid_SB3_SAC/{run.id}", env=env)
obs, info = env.reset()
while True:
    action, _states = model.predict(obs)
    obs, rewards, terminated, truncated, info = env.step(action)
    env.render()    

