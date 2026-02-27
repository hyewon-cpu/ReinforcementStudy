import gymnasium as gym
import wandb

from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
from wandb.integration.sb3 import WandbCallback
from stable_baselines3.common.logger import configure


#connect to wandb
wandb.login()


# Create environment
env = gym.make("LunarLander-v3", render_mode="rgb_array")

#DQN parameters
config={
    "learning_rate" : 0.001,
    "buffer_size" : 200_000,
    "learning_starts" : 10000,
    "train_freq" : 4,
    "gradient_steps" : 1,
    "target_update_interval" :  1000,
    "batch_size": 64,
    "total_timesteps" : int(8e5),
    "exploration_fraction" : 0.25
}

#WanDB run 
run_count = 7
run = wandb.init(
    project="LunarLander Stable-Baseline3 DQN",
    name =f"MyRun{run_count}",
    config = config,
    sync_tensorboard = True  # auto-upload sb3's tensorboard metrics
)



# Instantiate the agent
#model = DQN("MlpPolicy", env, verbose=1, train_freq=40, batch_size=256, gradient_steps=10) #관측값을 입력으로 받는 MLP 신경망. 그외에 SB3 에는 CnnPolicy, MultiInputPolicy 가 있음 
model = DQN("MlpPolicy", env, learning_rate = config["learning_rate"] , buffer_size=config["buffer_size"],  learning_starts = config["learning_starts"], batch_size = config["batch_size"],  train_freq = config["train_freq"], 
            gradient_steps = config["gradient_steps"],  target_update_interval= config["target_update_interval"], tensorboard_log=f"runs/{run.id}", exploration_fraction = config["exploration_fraction"])
    


            
#verbose = 모델 학습되는 상태를 출력 
# Train the agent and display a progress bar
model.learn(total_timesteps=config["total_timesteps"], progress_bar=True,
            callback=WandbCallback(
                model_save_path=f"models/{run.id}",
                verbose=1
                )
            )
#200,000 environment step. SB3  DQN 클래스 함수. tqdm 기반 진행률 표시
#log_interval=4 default 값. 4개의 episode 마다 상태를 한번 출력 
# Save the agent
model.save("dqn_lunar") #학습된 모델 저장 
del model  # delete trained model to demonstrate loading. 이름 삭제 

# Load the trained agent
# NOTE: if you have loading issue, you can pass `print_system_info=True`
# to compare the system on which the model was trained vs the current one
# model = DQN.load("dqn_lunar", env=env, print_system_info=True)
model = DQN.load("dqn_lunar", env=env) #저장된 DQN 모델 복원하기 

# Evaluate the agent
# NOTE: If you use wrappers with your environment that modify rewards,
#       this will be reflected here. To evaluate with original rewards,
#       wrap environment in a "Monitor" wrapper before other wrappers.
mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10) #모델 평가. 10개의 episode 를 해서 평균이랑 분산 정함 
print(f"Mean reward : {mean_reward:.2f} , standard deviation: {std_reward:.2f}")
#.2f : 소숫점 아래 두자리까지 float 로 출력해라 라는 것. 







# Enjoy trained agent
vec_env = model.get_env() 
obs = vec_env.reset() #게임을 새로 시작 
for i in range(2000): #최대 1000 step 동안 플레이 
    action, _states = model.predict(obs, deterministic=True) #현재 상태를 시준으로 action을 고름 
    #_states : 순환신경망에서 사용하는 이전 step 의 기억 상태. DQN 에서는 사용하지 않아서 뺀거임. 
    #deterministic=True : 랜덤이 아니라 qvlaue 가장 좋은 행동으로 고름. epsilon=0
    obs, rewards, dones, info = vec_env.step(action) #고른 행동을 바탕으로 다음  state, reward, 게임이 끝났는지, 그리고 추가적인 정보
    vec_env.render("human") #화면 보여주기 

wandb.log(
    {"test/mean_reward" : mean_reward}
)
wandb.finish()