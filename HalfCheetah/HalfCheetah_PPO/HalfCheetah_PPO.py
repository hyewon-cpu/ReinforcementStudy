import gymnasium as gym
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics, TimeLimit
import numpy as np
import os
import torch as T 
import torch.nn as nn
import torch.optim as optim 
from torch.distributions.categorical import Categorical
from torch.distributions import Normal
import wandb

class PPOMemory: #rollout 진행한거 저장 -> learn 하고  -> reset 
    def __init__(self, batch_size):
        
        self.states = [] 
        self.probs = []
        self.vals = []
        self.actions = []
        self.rewards = []
        self.dones = []
        
        self.batch_size = batch_size
    
    def generate_batches(self):
        n_states = len(self.states)
        batch_start = np.arange(0, n_states, self.batch_size) #nstates=6, batch = 3 -> np.arange(0,6,3) -> [0,3]
        indices  = np.arange(n_states, dtype = np.int64) #nstates=6 -> [0,1,2,3,4,5]
        np.random.shuffle(indices) #섞기
        batches = [indices[i:i+self.batch_size] for i in batch_start] #batch size=3 -> [0,1,2] , [3,4,5]
        
        return np.array(self.states), \
                np.array(self.actions), \
                np.array(self.probs),\
                np.array(self.vals),\
                np.array(self.rewards),\
                np.array(self.dones),\
                batches
    
    def store_memory(self, state, actions, probs, vals, reward, done):
        self.states.append(state)
        self.probs.append(probs)
        self.actions.append(actions)
        self.vals.append(vals)
        self.rewards.append(reward)
        self.dones.append(done)
        
    
    def clear_memory(self):
        self.states = []
        self.probs = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.vals= []
        
class ActorNetwork(nn.Module): #STATE 들어가면 평균 출력. 표준편차는 PARAMETER 
    def __init__(self, n_actions, input_dims, learning_rate, fc1_dims=256, fc2_dims=256, chkpt_dir = 'tmp/ppo'):
        super(ActorNetwork, self).__init__()
        os. makedirs(chkpt_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(chkpt_dir, 'actor_torch_ppo') #저장할 파일 경로 
        self.actor = nn.Sequential(
            nn.Linear(*input_dims, fc1_dims),
            nn.ReLU(),
            nn.Linear(fc1_dims, fc2_dims),
            nn.ReLU(),
        ) 
        self.mu = nn.Linear(fc2_dims, n_actions)
        self.log_std = nn.Parameter(T.zeros(n_actions)*-1.0)
    
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)
        
    def forward(self, state):
        x=self.actor(state)
        mu = self.mu(x)
        std=  T.exp(self.log_std).expand_as(mu)
        dist=Normal(mu, std)
        return dist
    
    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file) #state_dict() -> nn.Module 에서 정의됨 
        
    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file)) 
        

class CriticNetwork(nn.Module): #sTATE 넣으면 VALUE  값 하나 출력 
    def __init__(self, input_dims, learning_rate, fc1_dims=256, fc2_dims=256, chkpt_dir = 'tmp/ppo'):
        super(CriticNetwork, self).__init__() ##nn.Module.__init__(self) 한것과 같음
        os. makedirs(chkpt_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(chkpt_dir, 'critic_torch_ppo')
        self.critic = nn.Sequential(
            nn.Linear(*input_dims, fc1_dims),
            nn.ReLU(),
            nn.Linear(fc1_dims, fc2_dims),
            nn.ReLU(),
            nn.Linear(fc2_dims, 1)
            
        )
        
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)
        
    def forward(self, state):
        value = self.critic(state)
        return value 

    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)
        
    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file))
        
          
class Agent: 
    def __init__(self, n_actions, input_dims, gamma=0.99, learning_rate=0.0003, gae_lambda = 0.95,
                 policy_clip = 0.2, batch_size=64, n_steps=2048, n_epochs=10, vf_coef=0.5):
        self.gamma = gamma
        self.policy_clip =  policy_clip 
        self.n_epochs = n_epochs
        self.gae_lambda = gae_lambda
        self.vf_coef = vf_coef
        
        self.actor = ActorNetwork(n_actions, input_dims, learning_rate) #Actor Network 
        self.critic = CriticNetwork(input_dims, learning_rate) #Critic Network
        self.memory = PPOMemory(batch_size)  #Rollout Buffer 생성 
        
    def remember(self, state, action, probs, vals, reward, done):
        self.memory.store_memory(state, action, probs, vals, reward, done)
        
    def save_models(self):
        print('---saving models---')
        self.actor.save_checkpoint() 
        self.critic.save_checkpoint()
        
    def load_models(self):
        print('----loading models----')
        self.actor.load_checkpoint()
        self.critic.load_checkpoint()
    
    def choose_action(self, observation):
        state = T.from_numpy(observation).float().unsqueeze(0).to(self.actor.device) #batch  형태로 바꿈 
        dist = self.actor(state) #policy 확률분포
        value = self.critic(state)
        action_raw = dist.sample()
        action = T.tanh(action_raw)
        
        probs = dist.log_prob(action_raw).sum(dim=-1) #log prob
        probs -= T.sum(T.log(1-action.pow(2)+1e-6), dim=-1)
        probs = probs.item()
        action = action.squeeze(0).detach().cpu().numpy()
        value = T.squeeze(value).item()
        
        return action, probs, value 
    
    def learn(self):
        for _ in range(self.n_epochs):
            state_arr, action_arr, old_probs_arr, vals_arr, reward_arr, done_arr, batches = self.memory.generate_batches()
            
            values = vals_arr
            advantage = np.zeros(len(reward_arr), dtype=np.float32)
            for t in range(len(reward_arr)-1): #advantage 계산 
                discount =1
                a_t=0
                for k in range(t, len(reward_arr)-1):
                    a_t += discount*(reward_arr[k] + self.gamma*values[k+1]*\
                        (1-int(done_arr[k])) - values[k])
                    discount *= self.gamma  * self.gae_lambda
                advantage[t] = a_t
            advantage = T.tensor(advantage).to(self.actor.device)
            
            values = T.tensor(values).to(self.actor.device)
            for batch in batches: #batch 별로... 
                states = T.tensor(state_arr[batch], dtype=T.float32).to(self.actor.device) #[batch]는 번호값
                old_probs = T.tensor(old_probs_arr[batch], dtype = T.float32).to(self.actor.device)
                actions = T.tensor(action_arr[batch], dtype = T.float32).to(self.actor.device)        
                dist = self.actor(states) 
                adv = advantage[batch]
                adv = (adv - adv.mean())/(adv.std()+1e-8)
                
                critic_value = self.critic(states) 
                critic_value = T.squeeze(critic_value)
                
                eps = 1e-6
                actions_clipped = T.clamp(actions, -1+eps, 1-eps)
                action_raw = T.atanh(actions_clipped)
                new_probs = dist.log_prob(action_raw).sum(dim=-1)
                new_probs -= T.sum(T.log(1-actions_clipped.pow(2)+eps), dim=-1)
                
                prob_ratio = T.exp(new_probs - old_probs)
                weighted_probs = adv * prob_ratio
                weighted_clipped_probs = T.clamp(prob_ratio, 1-self.policy_clip, 1+self.policy_clip) * adv
                actor_loss = -T.min(weighted_probs, weighted_clipped_probs).mean()
                
                returns = advantage[batch] +values[batch]
                critic_loss = (returns - critic_value)**2
                critic_loss = critic_loss.mean()
                
                total_loss = actor_loss +(self.vf_coef*critic_loss)
                self.actor.optimizer.zero_grad()
                self.critic.optimizer.zero_grad()
                total_loss.backward()
                
                self.actor.optimizer.step() #back propagation 으로 weight update
                self.critic.optimizer.step()
                
        self.memory.clear_memory()  #Rollout Buffer 비우기                       

def evaluate_policy(model, env, n_eval_episodes=10):   
        test_n =0
        Return_h =[]
        while test_n< 10 :
            obs, info = env.reset()
            done = False
            Return = 0
            while not done: 
                action, prob, val = agent.choose_action(obs)
                obs_, reward, terminated, truncated, info = env.step(action)
                done=truncated or terminated
                Return += reward
                obs = obs_
            test_n +=1
            Return_h.append(Return)
            
        mean_return = np.mean(Return_h)
        std_return = np.std(Return_h)
        return mean_return, std_return 




if __name__ == '__main__':
    number = int(input("run number:"))
    notes = input("notes:")
    env = gym.make("HalfCheetah-v5")
    #env = TimeLimit(env, max_episode_steps = 1000)
    #env = RecordEpisodeStatistics(env)
    config  = {
        "n_steps" : 2048, #learning interval(step 기준)
        "batch_size" : 64,
        "n_epochs" : 5,
        "learning_rate" : 0.0001,
        "total_timesteps" : 500000,
        "policy_clip" : 0.2,
        "vf_coef" :0.5,
    }
    wandb.login()
    run = wandb.init(
        project = "HalfCheetah",
        name = f"myrun {number}",
        notes = notes,
        config = config)
    
    agent = Agent(n_actions = env.action_space.shape[0], batch_size = config['batch_size'], learning_rate=config['learning_rate'], n_epochs = config['n_epochs'],
                  input_dims = env.observation_space.shape, n_steps=config['n_steps'], policy_clip =  config['policy_clip'], vf_coef=config['vf_coef'])

    learn_iters = 0
    avg_score= 0 
    steps =0
    episode = 0
    
    Return_history =[]
    best_return = -np.inf
    reward_history = []
    
    while steps < config['total_timesteps']:
        observation, info = env.reset()
        done = False
        Return= 0
        while not done and steps < config['total_timesteps']: 
            action, prob, val  = agent.choose_action(observation) #prob -> log probabiilty 
            step_out = env.step(action)
            observation_, reward, terminated, truncated, info = step_out
            done = terminated or truncated
            steps += 1
            Return += reward
            reward_history.append(reward)
            agent.remember(observation, action, prob, val, reward, done) #이 정보를 Rollout Buffer 에 저장 
            if steps % config['n_steps'] ==0:#N번 마다 learn 
                agent.learn()
                learn_iters +=1
            observation = observation_ #다음 state 넘겨주기- > done 일때까지(episode 끝남)
        Return_history.append(Return) #episode 별로 total return 값 모으기 
        avg_return = np.mean(Return_history[-10:])  #최근 10개 episode average
        episode +=1  
        
        if avg_return> best_return:
            best_return = avg_return #제일 높은 return 값 갱신 
            agent.save_models()
        
        print('episode' ,episode , 'return %.1f'%Return, 'average return%.1f'%avg_return, 'best return%.1f'%best_return, 'time_steps', steps, 'learning_steps', learn_iters)
        wandb.log({
            "return by episode" : Return,
            "average return(10episodes)" : avg_return
        }, step = steps)
    

    #test
    env = gym.make("HalfCheetah-v5")
    model = agent.load_models()
    mean_return, std_return= evaluate_policy(model, env, n_eval_episodes=10) #모델 평가. 10개의 episode 를 해서 평균이랑 분산 정함 
    wandb.log({
        "mean_return" : mean_return,
        "std_return" : std_return
    })
    
    wandb.finish()
    
    #see 
    model = agent.load_models()
    env = gym.make("HalfCheetah-v5", render_mode="human")
    obs, info =  env.reset()
    done = False
    while not done:
        action, prob, val  = agent.choose_action(obs) 
        obs, rewards, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        env.render()

    

                
        
    
    

