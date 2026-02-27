import gymnasium as gym
import stable_baselines3 
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, VecVideoRecorder
from pathlib import Path
import numpy as np


#set directories
base_path = Path(__file__).resolve().parent




#make test environment 
run_id = input("run_id:")
env = DummyVecEnv([ lambda: gym.make("HumanoidStandup-v5", render_mode="human")])
env = VecNormalize.load(f"{base_path}/Humanoid_SB3_PPO_env/{run_id}", env)
env.training = False
env.norm_reward = False

print("norm_obs:", env.norm_obs, "clip_obs:", env.clip_obs)
print("obs_rms mean[0]:", float(env.obs_rms.mean[0]))
print("obs_rms var[0]:", float(env.obs_rms.var[0]))

#load trained model 
model = PPO.load(f"{base_path}/Humanoid_SB3_PPO/{run_id}.zip", env=env)

#run an episode
obs = env.reset()
done= False
zs = []
while not done:
    zs.append(float(obs[0,0]))
    action, _infos = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    done = bool(done[0])
env.close()
print("min z:", np.min(zs), "max z:", np.max(zs), "final z:", zs[-1])

