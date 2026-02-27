
import gymnasium as gym 
import copy 
import torch 
import random 

import numpy as np 
import torch.nn.functional as F 

import itertools

from collections import deque, namedtuple
from IPython.display import HTML
from base64 import b64encode

from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch.utils.data.dataset import IterableDataset
from torch.optim import AdamW

from pytorch_lightning import LightningModule, Trainer

from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint

from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics, TimeLimit
from pyvirtualdisplay import Display 

from IPython.display import HTML
from base64 import b64encode

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
num_gpus = torch.cuda.device_count() 

#######Lunar Lander Environment setup###############################
env = gym.make("LunarLander-v3")
#Display(visible=True, size=(1400,900)).start() #virtual display using pyvirtualdisplay package 

def display_video(episode=0):
    video_file = open(f'/content/videos/rl-video-episode-{episode}.mp4', "r+b").read()
    video_url = f"data:video/mp4;base64,{b64encode(video_file).decode()}" #encode the video file with base64
    return HTML(f"<video width=600 controls><source src='{video_url}'></video>") #embed it into an HTML5 video element for display in the notebook

def create_environment(name): #It sets up the environment, limits episode length, records videos of episodes (every 50 episodes), and tracks statistics.
    env = gym.make(name, render_mode = 'rgb_array')
    env = TimeLimit(env, max_episode_steps=400)
    env = RecordVideo(env, video_folder="./videos", episode_trigger= lambda x: x % 50 ==0)
    env = RecordEpisodeStatistics(env)
    return env

for episode in range(10): ##runs the environment for 10 episodes 
    done = False
    env.reset()
    while not done : 
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or info.get('TimeLimit.truncated', False)
        
#######Lunar lander policy trained through NN###########
class DQN(nn.Module):
    def __init__(self, hidden_size, obs_size, n_actions): 
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions)
        )
    def forward(self,x):
        return self.net(x.float())
    
####### Create Policy for Exploration ######
def epsilon_greedy(state, env, net, epsilon=0.0): #returns selected action
    try: 
        if np.random.random()<epsilon:
            action = env.action_space.sample()
            #exploration 
        else: #exploitation
            #state 를 tensor 로 바꿔서 net 에 넣는 과정 
            if isinstance(state, dict): #state type 가 dictionary 일떄 
                state_values = [torch.tensor(value, dtype=torch.float32) for value in state.values()]
                state_tensor = torch.cat(state_values).unsqueeze(0).to(device) #하나의 긴 vector 로 concat 
            elif isinstance(state, np.ndarray): #state 가 numpy array  일때 
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                #(8,) -> (1,8) : 1은 배치 사이즈
                #unsqueeze(0)  : 앞에 차원 하나 추가. unsqueeze(1) 이면 뒤에 차원 하나 추가 
            else: #그 외의 data types 
                state = list(itertools.chain.from_iterable(state)) # 중첩된 리스트를 flatten 
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                #tensor 로 변환 
                
            q_values = net(state_tensor)
            
            _, action = torch.max(q_values, dim=1) #가장 큰 Q값을 가지는 action 선택 
            #dim1에 해당하는 값들의 최대값을 취한다 
            #_ 는 실제값
            #action 는 indice 
            action = int(action.item()) # tensor 에서 python integer 로 변환
            #action 은 indice 임  
            
        return action
    except Exception as e:
        print(f"Error in epsilon_greedy: {e}. State type: {type(state)}. Shape: {np.shape(state)}")
        action = env.action_space.sample() #랜덤 행동 
        return action


############### Create Replay Buffer and Data Loader ###################
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
        #deque : maxlen 을 주면 자동으로 오래된 데이터를 삭제하는 버퍼 
        
    def __len__(self): #class 에서 len 을 실행시킬수 있게 해줌 
        return len(self.buffer) #버퍼의 크기 반환 
    
    def append(self, experience):
        self.buffer.append(experience) 
        
    def sample(self,  batch_size):
        return random.sample(self.buffer, batch_size) #버퍼에서 batch size  만큼 sample 해서 반환 
    
    
######## Reinforcement Learning Dataset ############################
class RLDataset(IterableDataset):
    def __init__(self, buffer, sample_size=400):
        self.buffer =buffer
        self.sample_size = sample_size #한번  iteration  돌때 버퍼에서 몇개를 뽑을지 
        
    def __iter__(self):
        for experience in self.buffer.sample(self.sample_size):
            state, action, reward, done, next_state = experience
            
            try:
                if isinstance(state, (tuple, list)): #state 가 tuple/list 이면 1차원으로 펴기 
                    import itertools
                    state = list(itertools.chain.from_iterable(state))
                state = np.array(state)
                state = state.flatten() #1차원으로 flatten
                
                state = torch.tensor(state, dtype=torch.float32)
                action = torch.tensor(action, dtype=torch.int64)
                reward = torch.tensor(reward, dtype=torch.float32)
                done = torch.tensor(done, dtype=torch.bool) #종료 여부 
                next_state = torch.tensor(next_state, dtype=torch.float32)
                
                yield state, action, reward, done, next_state  #dataloader 가 받는 한줄 데이터가 됨. 
                #Dataloader 는 이런 샘플들을 모아서 batch 로 만들어줌 
            except ValueError as e:
                print("Error encountered during preprocessing")
                print(e)
                print("State shape:", np.shape(state))
                print("State element shapes:", [np.shape(elem) for elem in state])
                raise        
            

##### Main CLass of DQN ##################
class DeepQLearning(LightningModule):

  # Initialize.
  def __init__(self, env_name, policy=epsilon_greedy, capacity=100_000,
               batch_size=256, lr=1e-3, hidden_size=128, gamma=0.99,
               loss_fn=F.smooth_l1_loss, optim=AdamW, eps_start=1.0, eps_end=0.15,
               eps_last_episode=100, samples_per_epoch=1_000, sync_rate=10):

    super().__init__()
    self.env = create_environment(env_name) #전에 정의해놨던 function 이다. gym.make한거를 반환. gym 환경 생성 
    obs_size = self.env.observation_space.shape[0] #state 개수 
    n_actions = self.env.action_space.n #action 개수 

    self.q_net = DQN(hidden_size, obs_size, n_actions) #DQN neural network 설정

    self.target_q_net = copy.deepcopy(self.q_net) #behavior network 복사해서  target network 만들기 
    #deepcopy : copy library 안에 들어있는 함수 

    self.policy = policy #어떤 정책 사용하는지 
    self.buffer = ReplayBuffer(capacity=capacity) #replay buffer 만들기 

    self.save_hyperparameters() #INIT 에 들어온 하이퍼파라미터를 자동으로 저장해두는 명령 

    while len(self.buffer) < self.hparams.samples_per_epoch: #epoch 별 샘플수 보다 buffer 안에 있는 샘플이 많을 때까지 
      print(f"{len(self.buffer)} samples in experience buffer. Filling...") #buffer 채워지는 중이라는 말을 print
      self.play_episode(epsilon=self.hparams.eps_start) #계속 transtition/sample 생성하기 

  @torch.no_grad() #네트워크를 forward 하되, gradient 저장하지 않게 해서 빠르게 실행 
  def play_episode(self, policy=None, epsilon=0.): #환경을 1 에피소드(episode)만큼 돌리면서 경험을 리플레이 버퍼에 쌓는 함수
      reset_out = self.env.reset() #gymnasium 에서 reset 값 뽑기. 아마 (obs, info) 인 튜플형태 
      state = reset_out[0] if isinstance(reset_out, tuple) else reset_out #튜플형태이면 첫번째 값인 관측값만 뽑아 오기 

      done = False #done 은 일단 false
      while not done: #done 이 true 가 될때까지 하기 
          if policy: #policy(epsilon-greedy) 가 존재하면. 일단 default 는 none 
              action = policy(state, self.env, self.q_net, epsilon=epsilon) #epsilon_greedy 함수 실행 
          else:
              action = self.env.action_space.sample() #그냥 랜덤으로  action 고르기

          step_out = self.env.step(action) # 정한 action 을 바탕으로 환경에서 한 step 진행  
          # Gymnasium: (obs, reward, terminated, truncated, info)
          if len(step_out) == 5:
              next_state, reward, terminated, truncated, info = step_out
              done = terminated or truncated #terminated 이거나 truncated 이면 done=True
          else:
              next_state, reward, done, info = step_out  # (구 gym 호환)

          exp = (state, action, reward, done, next_state) #하나의 transition
          self.buffer.append(exp) # replaybuffer 에 저장 
          state = next_state #다음 state 로 넘어감. episode 하나가 끝날때까지 반복(done=True 될때까지)

  # Forward.
  def forward(self, x):
    return self.q_net(x) #self(x) = q value 

  # Configure optimizers.
  def configure_optimizers(self): #
    q_net_optimizer = self.hparams.optim(self.q_net.parameters(), lr=self.hparams.lr)  
    #self.hparams.optim = AdamW(by default),  pytorch class임 
    #self.q_net.parameters = 업데이트할 파라미터 목록 
    #self.hparams.lr  = 1e-3(by default)
    
    
    return [q_net_optimizer] #optimizer 반환

  # Create dataloader.
  def train_dataloader(self):
    dataset = RLDataset(self.buffer, self.hparams.samples_per_epoch) #replay buffer 에서 샘플을 뽑아주는 dataset 만들기 
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=self.hparams.batch_size
    ) #그 dataset 중에서 batch_size 만큼 묶음으로 datalaoder 에 공급
    return dataloader #dataloader 를 반환 

  # Training step.
  def training_step(self, batch, batch_idx):
    states, actions, rewards, dones, next_states = batch
    actions = actions.unsqueeze(1)
    rewards = rewards.unsqueeze(1)
    dones = dones.unsqueeze(1)
    #차원을 [batch] → [batch, 1]로 맞춰서 gather/broadcast가 편해짐.
    
    state_action_values = self.q_net(states).gather(1, actions) #behavior q value 

    next_action_values, _ = self.target_q_net(next_states).max(dim=1, keepdim=True)
    next_action_values[dones] = 0.0

    expected_state_action_values = rewards + self.hparams.gamma * next_action_values # target q value 

    loss = self.hparams.loss_fn(state_action_values, expected_state_action_values)
    self.log('episode/Q-Error', loss)
    return loss


  def on_train_epoch_end(self): #Epoch 가 끝날때 
    epsilon = max( 
        self.hparams.eps_end,
        self.hparams.eps_start - self.current_epoch / self.hparams.eps_last_episode
    ) #epoch 가 증가할수록 epsilon 이 감소. eps_end 아래로는 내려가지 않게 max 씀 

    self.play_episode(policy=self.policy, epsilon=epsilon) #학습 epoch 한개 끝날때마다 새로운 episode 1개를 추가로 수집 

    # env가 RecordEpisodeStatistics로 감싼 gymnasium env라면 episode return  이 return_queue에 쌓임 
    if hasattr(self.env, "return_queue") and len(self.env.return_queue) > 0:
        self.log('episode/Return', self.env.return_queue[-1], prog_bar=True)
        
        
   
#sync_rate epoch마다 target network를 online network로 “딱” 맞춰줌 (hard update)
    if self.current_epoch % self.hparams.sync_rate == 0:
        self.target_q_net.load_state_dict(self.q_net.state_dict())


############모델 저장#################


############Training##########################
algo = DeepQLearning('LunarLander-v3') #__init__ 실행됨 

trainer = Trainer(
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    devices=num_gpus if torch.cuda.is_available() else 1,
    max_epochs=5000,
    callbacks=[EarlyStopping(monitor="episode/Return", mode="max", patience=1000)]
)

trainer.fit(algo)



###test#####

