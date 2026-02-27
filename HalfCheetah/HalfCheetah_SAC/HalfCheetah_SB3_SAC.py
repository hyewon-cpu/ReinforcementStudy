import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
from pathlib import Path


def train(base_path):
    base_path = Path(__file__).resolve().parent
    env = gym.make("HalfCheetah-v5") #render_mode= human
    model = SAC("MlpPolicy", env, verbose=1, tensorboard_log = f"{base_path}SB3_tensorboard/{run.id}", use_sde=True, learning_starts = 10000, gradient_steps = 2 )
    model.learn(total_timesteps=100000, log_interval = 4,  callback = WandbCallback(), progress_bar = True)
    model.save(f"{base_path}/SB3_models/{run.id}") 

    
def test():
    base_path = Path(__file__).resolve().parent
    model_id = input("model_id:")
    env = gym.make("HalfCheetah-v5", render_mode = "human") #render_mode= human
    model = SAC.load(f"{base_path}/SB3_models/{model_id}", env=env)
    obs, info = env.reset()
    while True:
        action, _states = model.predict(obs)
        obs, rewards, terminated, truncated, info = env.step(action)
        print()
        env.render()    
        


if __name__== "__main__":
    base_path = Path(__file__).resolve().parent
    type = input("train/test:")
    if type == "train":
        import wandb
        from wandb.integration.sb3 import WandbCallback
        wandb.login()
        config = {
        }
        number = input("run number:")
        notes  = input("notes:")
        run = wandb.init(
            project = "HalfCheetah_SAC_SB3",
            name = f"run {number}",
            notes = notes,
            config = config,
            sync_tensorboard = True
        )
        
        train()
        env = gym.make("HalfCheetah-v5") #render_mode= human
        model = SAC.load(f"{base_path}/SB3_models/{run.id}", env=env)
        mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10)
        wandb.log(
            {"test/mean_reward ": mean_reward,
            "test/std_reward" : std_reward}
        )

        wandb.finish()
    
    elif type == "test":
        test()




    