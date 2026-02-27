import gymnasium as gym 
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import wandb 
from wandb.integration.sb3 import WandbCallback
from stable_baselines3.common.evaluation import evaluate_policy
from torch import nn 

def set(env_name):
    config = {
        "normalize_advantage" : True, #
        "learning_rate" :  3e-5,  #
        "n_steps" : 512, #
        "batch_size" : 128, #
        "n_epochs" : 20,  #
        "clip_range" : 0.4, #
        "clip_range_vf" : None,
        "ent_coef" : 0.0, #
        "vf_coef" : 0.5,  #
        "stats_window_size" : 50,
        "total_timesteps" : 2e6, #
        "forward_reward_weight" : 1, 
        "gamma" : 0.99, #
        "gae_lambda" : 0.9, #
        "sde_sample_freq" : 4, #
        "ctrl_cost_weight" : 0.1,
        "max_grad_norm"  : 0.5, #
        "use_sde" : True, #
        "policy_kwargs" : dict(log_std_init=2, ortho_init=False, activation_fn=nn.ReLU, net_arch=dict(pi=[256,256], vf=[256,256])) #
    }
    vec_env = make_vec_env(env_name, n_envs = 16)
    return config, vec_env


        
def test(env):
    vec_env = env
    model = PPO.load("ppo_halfcheetah", env=vec_env)

    mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10) #모델 평가. 10개의 episode 를 해서 평균이랑 분산 정함 
    return mean_reward, std_reward

def see(): 
    vec_env = make_vec_env("HalfCheetah-v5", n_envs = 1)
    model = PPO.load("ppo_halfcheetah", env=vec_env) 
    obs =  vec_env.reset()
    while True:
        action, _states = model.predict(obs)
        obs, rewards, dones, info = vec_env.step(action)
        vec_env.render("human")

def main(env_name):
    wandb.login()
    config, vec_env = set(env_name)
    number = input("run number:")
    notes = input("notes")
    run = wandb.init(
        project  = "HalfCheeatah_stable-baseline3",
        name = f"myrun {number}",
        notes = notes,
        config = config,
        sync_tensorboard = True)
    model = PPO("MlpPolicy", vec_env, verbose=1, learning_rate = config["learning_rate"], n_steps=config["n_steps"], batch_size = config["batch_size"], n_epochs = config["n_epochs"], 
                clip_range= config["clip_range"], clip_range_vf=config["clip_range_vf"], ent_coef = config["ent_coef"], vf_coef= config["vf_coef"], stats_window_size= config["stats_window_size"],
                tensorboard_log =  "runs/{run.id}", sde_sample_freq=config["sde_sample_freq"], gamma=config["gamma"], gae_lambda = config["gae_lambda"], 
                max_grad_norm=config["max_grad_norm"], use_sde=config["use_sde"], policy_kwargs=config["policy_kwargs"], normalize_advantage = config["normalize_advantage"])
    model.learn(total_timesteps=config["total_timesteps"], progress_bar = True, callback = WandbCallback() )
    model.save("ppo_halfcheetah")
    mean_reward, std_reward =  test(vec_env)
    print(f"Mean reward : {mean_reward:.2f} , standard deviation: {std_reward:.2f}")
    wandb.log(
    {"test/mean reward" : mean_reward}
    )
    wandb.finish()
    see()

main("HalfCheetah-v5")





    
    

