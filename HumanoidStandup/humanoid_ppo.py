from pathlib import Path
import gymnasium as gym
from gymnasium.wrappers import TimeLimit
import stable_baselines3 
from stable_baselines3 import PPO 
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from stable_baselines3.common.evaluation import evaluate_policy
import wandb
from wandb.integration.sb3 import WandbCallback
import numpy as np 
import torch
from torch import nn
from torch.nn import ReLU
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, VecVideoRecorder
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
import os


import time
import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder, VecNormalize
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

class ZPenaltyVec(VecEnvWrapper): #Z-position penaly 로 Reward 수정 
    def __init__(self, venv, zw=0.1, z_target=1.3, use_dt=False):
        super().__init__(venv)
        self.zw = zw
        self.z_target = z_target
        self.use_dt = use_dt
    
    def reset(self):
        # SB3 VecEnv reset은 보통 obs만 반환
        return self.venv.reset()

    def step_wait(self):
        obs, reward, done, info = self.venv.step_wait()

        z = float(obs[:,0])  # humanoid base z

        if self.use_dt:
            dt = float(self.venv.get_attr("dt")[0])
            penalty = self.zw * (abs(z - self.z_target) / dt)
        else:
            penalty = self.zw * abs(z - self.z_target)

        reward_ = reward - penalty  # reward shape: (n_envs,)

        # 디버그용 기록
        info[0]["origianl_reward"] = reward
        info[0]["edited_reward"] = reward_


        return obs, reward_, done, info

class StandStreakVec(VecEnvWrapper): #1.2m 넘는 기간 길수록 reward 높아지는 걸로 수정
    def __init__(self, venv,
                 z_threshold=1.2,
                 streak_weight=0.01):
        super().__init__(venv)
        self.z_threshold = z_threshold
        self.streak_weight = streak_weight
        self.streak = np.zeros(self.num_envs)

    def reset(self):
        self.streak[:] = 0
        return self.venv.reset()

    def step_wait(self):
        obs, reward, done, info = self.venv.step_wait()

        # obs shape: (n_envs, obs_dim)
        z = obs[:, 0]

        # 서있는지 판단
        standing = z >= self.z_threshold

        # streak 업데이트
        self.streak = np.where(standing,
                               self.streak + 1,
                               0)

        # 보너스 계산 (선형 증가)
        bonus = self.streak_weight * self.streak

        reward = reward + bonus

        # episode 끝난 env streak 초기화
        for i, d in enumerate(done):
            if d:
                self.streak[i] = 0

        return obs, reward, done, info


class PeriodicVideoEvalCallback(BaseCallback): #video 저장하는 callback 
    def __init__(self, video_dir, number, every_timesteps=500000, video_length=1000, deterministic=True, verbose=1):
        super().__init__(verbose)
        self.video_dir = str(video_dir)
        self.every_timesteps = int(every_timesteps)
        self.video_length = int(video_length)
        self.deterministic = deterministic
        self._next = self.every_timesteps
        self.number = number

    def _make_eval_env(self):
        def make_env():
            env = gym.make("HumanoidStandup-v5", render_mode="rgb_array", max_episode_steps=self.video_length)
            return env
        venv = DummyVecEnv([make_env])

        # 학습이 VecNormalize면 통계 복사해서 동일 정규화 적용
        train_env = self.model.get_env()
        if isinstance(train_env, VecNormalize):
            venv = VecNormalize(venv, training=False, norm_obs=True, norm_reward=False, clip_obs=train_env.clip_obs)
            venv.obs_rms = train_env.obs_rms  # ✅ 핵심
            venv.training = False
            venv.norm_reward = False

        venv = VecVideoRecorder(
            venv,
            video_folder=self.video_dir,
            record_video_trigger=lambda step: step == 0,
            video_length=self.video_length,
            name_prefix=f"eval_{self.num_timesteps}_{int(time.time())}_{self.number}",
        )
        return venv

    def _run_once(self):
        eval_env = self._make_eval_env()
        obs = eval_env.reset()
        
        step_count = 0
        
        for _ in range(self.video_length):
            action, _ = self.model.predict(obs, deterministic=self.deterministic)
            obs, reward, dones, infos = eval_env.step(action)
            step_count += 1
    
            if dones.any():
                break
        eval_env.close()
        if self.verbose:
            print(f"[Video] saved at timesteps={self.num_timesteps}, steps : {step_count}")
            

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next: #self.num_steps 는 sb3 자체 변수 몇개의 transition 저장되었는지임. #self._next 는 미리 정해둔 실행 시점 
            self._run_once()
            self._next += self.every_timesteps
        return True

def new_train(param, reward_type="original"): #새로운 모델 학습시키기 
    print(f"new_train started with reward type {reward_type}")
    base_dir = Path(__file__).resolve().parent
    video_dir = base_dir/"humonoid_ppo_videos"
    log_dir = base_dir/"humanoid_ppo_logs"
    env_dir = f"{base_dir}/Humanoid_SB3_PPO_env"
    os.makedirs(env_dir, exist_ok=True)
    
    param = param
   
    wandb.login()
    number = input("run number:")
    notes = input("notes:")
    run = wandb.init(
        project = "Humanoid_PPO_SB3",
        name = f"run {number}",
        notes = notes,
        sync_tensorboard = True
    )
    
    #environment setup
    def my_wrapper(env):
        env = Monitor(env)
        return env

    if reward_type == "original": 
        env = VecNormalize(
        make_vec_env(
            "HumanoidStandup-v5",
            n_envs=param["n_envs"],
            vec_env_cls=SubprocVecEnv,
            env_kwargs={"max_episode_steps": param["max_episode_steps"]},
            wrapper_class = my_wrapper
        ),
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,)
    
    elif reward_type == "zposition":
        env = make_vec_env("HumanoidStandup-v5", n_envs=param["n_envs"], vec_env_cls=SubprocVecEnv, 
                           env_kwargs = {"max_episode_steps" : param["max_episode_steps"]}, wrapper_class=my_wrapper)
        env = ZPenaltyVec(env, zw=param["z_weight"], z_target=1.3, use_dt=True)

        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0
        )
    elif reward_type == "standstreak":
        env = make_vec_env("HumanoidStandup-v5", n_envs=param["n_envs"], vec_env_cls=SubprocVecEnv, 
                           env_kwargs = {"max_episode_steps" : param["max_episode_steps"]}, wrapper_class=my_wrapper)
        env = StandStreakVec(env, z_threshold=1.2, streak_weight=param["streak_weight"])

        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0
        )
                

    
    video_cb = PeriodicVideoEvalCallback(
    video_dir=video_dir,
    number= number,
    every_timesteps=param["every_timesteps"],
    video_length=param["max_episode_steps"],
    deterministic=True,
    verbose=1)
    

 
    

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log = f"{base_dir}/Humanoid_SB3_PPO/{run.id}", learning_rate =param["learning_rate"], n_steps = param["n_steps"], 
                n_epochs = param["n_epochs"], gamma=param["gamma"], gae_lambda = param["gae_lambda"], clip_range = param["clip_range"], ent_coef=param["ent_coef"], 
                batch_size = param["batch_size"],
                policy_kwargs = param["policy_kwargs"])
    model.learn(total_timesteps=param["total_timesteps"], log_interval = 4,  callback = [WandbCallback(), video_cb], progress_bar = True)
    model.save(f"{base_dir}/Humanoid_SB3_PPO/{run.id}")
    env.save(f"{env_dir}/{run.id}")
    mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10)
    wandb.log(
        {"test/mean_reward ": mean_reward,
        "test/std_reward" : std_reward}
    )
    wandb.finish()
    
def resume_train(param, model_id:str, reward_type="original"): #이전 모델 이어서 학습시키기
    print(f"resume {model_id} training with reward type {reward_type}")
    base_dir = Path(__file__).resolve().parent
    video_dir = base_dir/"humonoid_ppo_videos"
    log_dir = base_dir/"humanoid_ppo_logs"
    env_dir = f"{base_dir}/Humanoid_SB3_PPO_env"
    os.makedirs(env_dir, exist_ok=True)
    
    param = param
   
   
    wandb.login()
    number = input("run number:")
    notes = input("notes:")
    run = wandb.init(
        project = "Humanoid_PPO_SB3",
        name = f"run {number}",
        notes = notes,
        sync_tensorboard = True
    )

    #Make environment 
    def my_wrapper(env):
        env = Monitor(env)
        return env
    
    if reward_type == "original":
        env =make_vec_env(
            "HumanoidStandup-v5",
            n_envs=param["n_envs"],
            vec_env_cls=SubprocVecEnv,
            env_kwargs={"max_episode_steps": param["max_episode_steps"]},
            wrapper_class = my_wrapper
        )
    
        
        
    elif reward_type == "edited":
        env = make_vec_env("HumanoidStandup-v5", n_envs=param["n_envs"], vec_env_cls=SubprocVecEnv, 
                           env_kwargs = {"max_episode_steps" : param["max_episode_steps"]}, wrapper_class=my_wrapper)
        env = ZPenaltyVec(env, zw=param['z_weight'], z_target=1.3, use_dt=True)
        
    elif reward_type == "standstreak":
        env = make_vec_env("HumanoidStandup-v5", n_envs=param["n_envs"], vec_env_cls=SubprocVecEnv, 
                           env_kwargs = {"max_episode_steps" : param["max_episode_steps"]}, wrapper_class=my_wrapper)
        env = StandStreakVec(env, z_threshold=1.2, streak_weight=param["streak_weight"])

    vec_path = base_dir/f"Humanoid_SB3_PPO_env/{model_id}"
    env = VecNormalize.load(str(vec_path), env) 
        
    video_cb = PeriodicVideoEvalCallback(
    video_dir=video_dir,
    number= number,
    every_timesteps=param["every_timesteps"],
    video_length=param["max_episode_steps"],
    deterministic=True,
    verbose=1)
    

    model_path = base_dir/f"Humanoid_SB3_PPO/{model_id}.zip"
    model = PPO.load(str(model_path), env=env, verbose=1)
    model.learn(total_timesteps=param["total_timesteps"], log_interval = 4,  callback = [WandbCallback(), video_cb], progress_bar = True)
    model.save(f"{base_dir}/Humanoid_SB3_PPO/{run.id}")
    env.save(f"{env_dir}/{run.id}")
    mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10)
    wandb.log(
        {"test/mean_reward ": mean_reward,
        "test/std_reward" : std_reward}
    )
    wandb.finish()
    
def test(model_id:str):
    #set directories
    base_path = Path(__file__).resolve().parent

    #make test environment 
    env = DummyVecEnv([ lambda: gym.make("HumanoidStandup-v5", render_mode="human")])
    env = VecNormalize.load(f"{base_path}/Humanoid_SB3_PPO_env/{model_id}", env)
    env.training = False
    env.norm_reward = False

    print("norm_obs:", env.norm_obs, "clip_obs:", env.clip_obs)
    print("obs_rms mean[0]:", float(env.obs_rms.mean[0]))
    print("obs_rms var[0]:", float(env.obs_rms.var[0]))

    #load trained model 
    model = PPO.load(f"{base_path}/Humanoid_SB3_PPO/{model_id}.zip", env=env)

    #run an episode
    obs = env.reset()
    done= False
    zs = []
    while not done:
        #zs.append(float(env.venv.envs[0].unwrapped.data.qpos[2]))
        raw_obs = env.unnormalize_obs(obs)
        zs.append(float(raw_obs[0,0]))
        action, _infos = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        done = bool(done[0])
    env.close()
    print("min z:", np.min(zs), "max z:", np.max(zs), "final z:", zs[-1])



if __name__ == "__main__":
    param = {
        "n_envs" : 32, #병렬 환경 개수 
        "learning_rate" : 3e-4, #learning rate = 0.0003
        "n_steps" :  512, #number of steps to collect before learning = 2048
        "n_epochs": 10, #number of times to learn = 10
        "gamma" : 0.99, #discount factor = 0.99
        "gae_lambda" : 0.95, #factor for trade-off of bias and variance for Generalized Advantage Estimator = 0.95
        "clip_range" : 0.1, #clipping range = 0.2
        "ent_coef" : 0.00, #entropy coefficient = 0.0
        "batch_size" : 2048, #batch size = 64
        "max_episode_steps" : 1_000, #max number of steps in one episode = 1000
        "total_timesteps" :10_000_000, #default 없음 
        "every_timesteps" : 5_000_000, #영상 녹화 시점 
        "z_weight" : 0.5,
        "streak_weight" : 0.1,
        "policy_kwargs" : dict(
            net_arch = dict(
        pi = [256, 256], #default 64,64
        vf = [256, 256]), #defai;t 64,64
        activation_fn  = torch.nn.Tanh
        )
    }
    
    import multiprocessing as mp 
    mp.set_start_method("fork", force=True)
    
    mode  = input("mode (new/resume/test):").strip().lower()
    reward_type = input("reward_type (original/zposition/standstreak):").strip().lower()
    if reward_type not in ("original", "zposition", "standstreak") or mode not in ("new", "resume", "test"):
        raise ValueError("reward type or mode is wrong")
    elif mode == "new":
        new_train(param, reward_type=reward_type, )
        
    elif mode == "resume":
        model_id = input("model id for loading:")
        resume_train(param, model_id, reward_type = reward_type)
        
    elif mode =="test":
        model_id = input("model id for test:")
        test(model_id)
    
    

    





   