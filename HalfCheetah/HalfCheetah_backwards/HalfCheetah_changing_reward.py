import gymnasium as gym 
from gymnasium import RewardWrapper
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import SAC
import numpy as np

class changereward(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

        
    def step(self, action, w=1, cw=0.1):
        self.w = w
        self.cw = cw
        x_before = float(self.unwrapped.data.qpos[0])
        obs, _, terminated, truncated, info = self.env.step(action)
        x_after = float(info['x_position'])
        dt = self.unwrapped.dt
        x_vel = (x_after - x_before)/dt
        backward_reward = -self.w * x_vel
        ctrl_cost = self.cw * float(np.sum(np.square(action)))
        reward = backward_reward - ctrl_cost

        return obs, reward, terminated, truncated, info 
    
    
env = gym.make("HalfCheetah-v5",  render_mode = 'rgb_array')
env = changereward(env)
env = RecordVideo(env, video_folder = "./videos_test", episode_trigger= lambda x: x % 10 ==0)


model = SAC("MlpPolicy", env, verbose=1)
model.learn(total_timesteps = 100000, log_interval=4, progress_bar=True)

model.save("sac_halfcheetah_backwardreward")

model = SAC.load("sac_halfcheetah_backwardreward",  env= env)
obs, info  = env.reset()
done = False
env.render()
while not done: 
  action, _states =  model.predict(obs)
  obs, reward, terminated, truncated, info = env.step(action)
  done  = terminated or truncated
env.close()
