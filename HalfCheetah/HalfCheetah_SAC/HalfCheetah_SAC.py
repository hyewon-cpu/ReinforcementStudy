import numpy as np 
import os
import torch as T 
import torch.nn.functional as F 
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal 
import gymnasium as gym
import wandb


class ReplayBuffer():
    def __init__(self, max_size, input_shape, n_actions):
        self.mem_size = max_size
        self.mem_cntr  = 0 #memory counter, keeps track of the position of the first available memory 
        self.state_memory = np.zeros((self.mem_size, *input_shape))
        self.new_state_memory = np.zeros((self.mem_size, *input_shape))
        self.action_memory = np.zeros((self.mem_size, n_actions))
        self.reward_memory = np.zeros(self.mem_size)
        self.terminal_memory = np.zeros(self.mem_size, dtype = bool) #value for the terminal state is 0. Store the done flags 
        
    def store_transition(self, state, action, reward, state_, done) :
        index = self.mem_cntr % self.mem_size #where the first available memory is 
        #% : 나머지 출력, "modulo"
        #최대 저장 개수 넘어가면 제일 오래된거 버림. 
        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.terminal_memory[index] = done
        
        self.mem_cntr +=1
        
    def sample_buffer(self, batch_size): #sampling from buffer 
        max_mem = min(self.mem_cntr, self.mem_size) #how many transitions are in the buffer
        
        batch = np.random.choice(max_mem, batch_size) #0 ~ max-mem-1 중 고르기 
        states = self.state_memory[batch]
        states_ = self.new_state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        dones = self.terminal_memory[batch]
        
        return states, actions, rewards, states_, dones
    
class CriticNetwork(nn.Module):
    def __init__(self, beta, input_dims, n_actions, fc1_dims=256, fc2_dims=256,
                 name='critic', chkpt_dir = 'tmp/sac'):   
        #beta : learning rate
        super(CriticNetwork, self).__init__() ##이거 이해 안감!
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        self.name = name
        self.checkpoint_dir = chkpt_dir
        os. makedirs(chkpt_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(self.checkpoint_dir, name+'_sac')
        
        self.fc1 = nn.Linear(self.input_dims[0] + n_actions, self.fc1_dims) ##왜 [0]으로 하지 
        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        self.q = nn.Linear(self.fc2_dims, 1)
        
        self.optimizer = optim.Adam(self.parameters(), lr=beta) #self.parameters comes from the nn.Module(base class)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu') ##cuda:0 가 뭐지 
        
        self.to(self.device) #이것도 정확히 뭔지 
    
    def forward(self, state, action):
        action_value = self.fc1(T.cat([state, action], dim=1))  #torch.cat : 텐서를 지정한 차운으로 이어붙이는 함수 
        action_value = F.relu(action_value)
        action_value = self.fc2(action_value)
        action_value = F.relu(action_value)
        
        q = self.q(action_value)
        
        return q
        
    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)
    
    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file))

class ValueNetwork(nn.Module):
    def __init__(self, beta, input_dims, n_actions, fc1_dims=256, fc2_dims=256,
                 name='value', chkpt_dir = 'tmp/sac'):
        super(ValueNetwork, self).__init__()
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        self.name = name
        self.checkpoint_dir = chkpt_dir
        os. makedirs(chkpt_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(self.checkpoint_dir, name+'_sac')
        
        self.fc1 = nn.Linear(*self.input_dims, self.fc1_dims) ##왜 *
        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        self.v = nn.Linear(self.fc2_dims, 1)
        
        self.optimizer = optim.Adam(self.parameters(), lr=beta)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        
        self.to(self.device)
        
    def forward(self, state):
        state_value = self.fc1(state)  
        state_value = F.relu(state_value)
        state_value = self.fc2(state_value)
        state_value = F.relu(state_value)
        
        v = self.v(state_value)
        
        return v
    
    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)
    
    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file))
        

class ActorNetwork(nn.Module): #policy update
    def __init__(self, alpha, input_dims, max_action, fc1_dims=256, fc2_dims=256, 
                 n_actions=2, name='actor',chkpt_dir='tmp/sac'): ##n_actions =2  일까 왜 -> dimesnion of actions 인듯? 
        super(ActorNetwork, self).__init__()
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        self.name = name
        self.checkpoint_dir = chkpt_dir
        os. makedirs(chkpt_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(self.checkpoint_dir, name+'_sac')
        self.max_action = max_action
        self.reparam_noise = 1e-6 #so that we don't take log0 which is undefined
        
        self.fc1 = nn.Linear(*self.input_dims, self.fc1_dims)
        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        self.mu = nn.Linear(self.fc2_dims, self.n_actions)
        self.sigma = nn.Linear(self.fc2_dims, self.n_actions)
        
        self.optimizer = optim.Adam(self.parameters(), lr=alpha)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        
        self.to(self.device)
        
    def forward(self, state):
        prob= self.fc1(state)
        prob = F.relu(prob)
        prob = self.fc2(prob)
        prob = F.relu(prob)
        
        mu=self.mu(prob)
        sigma = self.sigma(prob)
        
        sigma = T.clamp(sigma, min=self.reparam_noise, max=2)       #so that sigma is not so big 
        return mu, sigma
    
    def sample_normal(self, state, reparameterize=True): #reparameterize :  a trick that authors use 
        mu, sigma = self.forward(state)
        probabilities = Normal(mu, sigma)
        
        if reparameterize : 
            actions = probabilities.rsample() #sampling with noise
            
        else:
            actions = probabilities.sample()  #sampling without noise 
        
        action = T.tanh(actions) * T.tensor(self.max_action).to(self.device)#액션 범위 제한 ##tanh 뭐하는 거였더라 -> -1~1사이로 만듬. 미분 가능
        log_probs = probabilities.log_prob(actions) 
        log_probs = log_probs -  T.log(1-action.pow(2)+self.reparam_noise) #tanh 한거 보정 ##이건 더 알보기-> 논문에 나와있음 
        log_probs = log_probs.sum(1, keepdim=True) #각 action dimension 값들 합침 ##왜 합침? 
        
        return action, log_probs 
    
    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)
    
    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file))


        
        
    





class Agent():
    def __init__(self, alpha=0.0003, beta =0.0003, input_dims=[8], env=None, gamma=0.99, n_actions=2, max_size = 1000000, tau=0.005,
                 layer1_size = 256, layer2_size=256, batch_size=256, reward_scale=5): ##reward_scale ? ##tau? 
        
        self.gamma = gamma
        self.tau =  tau
        self.memory = ReplayBuffer(max_size, input_dims, n_actions)
        self.batch_size = batch_size
        self.n_actions = n_actions
    
        
        self.actor = ActorNetwork(alpha, input_dims, n_actions=n_actions, name='actor', max_action=env.action_space.high) ##action_space.high??
        
        self.critic_1 = CriticNetwork(beta, input_dims, n_actions=n_actions, name='critic_1')
        self.critic_2 = CriticNetwork(beta, input_dims, n_actions=n_actions, name='critic_2')
        
        self.value = ValueNetwork(beta, input_dims, name='value', n_actions = n_actions)
        self.target_value = ValueNetwork(beta, input_dims, name='target_value', n_actions = n_actions)
        
        self.scale = reward_scale
        self.update_network_parameters(tau=1) #set paramteres of target value network exactly equal to the values in the target value network to start. Every update slightly detune
        ##update_network_parameters 는 원래 있는 function? 
        
    def choose_action(self, observation):
        state = T.tensor(observation, dtype=T.float32, device = self.actor.device).unsqueeze(0) #change observation into tensor 
        actions,_ = self.actor.sample_normal(state, reparameterize=False) #sample wihtout noise
        
        return actions.cpu().detach().numpy()[0] ##이건 뭐하는 거임 
    
    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(state, action, reward, new_state, done)
    
    def update_network_parameters(self, tau=None):
        if tau is None:
            tau=self.tau  #target network parameters = value network parameters 
        target_value_params = self.target_value.named_parameters()
        value_params = self.value.named_parameters()
        
        target_value_state_dict = dict(target_value_params)
        value_state_dict = dict(value_params)
        
        for name in value_state_dict:
            value_state_dict[name] = tau*value_state_dict[name].clone() + \
                (1-tau)*target_value_state_dict[name].clone()
                
        self.target_value.load_state_dict(value_state_dict) ##이건 업데이트를 하는 건가? 
        
    def save_models(self):
        print('-----saving models------')
        self.actor.save_checkpoint()
        self.value.save_checkpoint()
        self.target_value.save_checkpoint()
        self.critic_1.save_checkpoint()
        self.critic_2.save_checkpoint()
        
    def load_models(self):
        print('------laoding models-----')
        self.actor.load_checkpoint()
        self.value.load_checkpoint()
        self.target_value.load_checkpoint()
        self.critic_1.load_checkpoint()
        self.critic_2.load_checkpoint()
    
    def learn(self):
        if self.memory.mem_cntr <self.batch_size:
            return
        
        state, action, reward, new_state, done= \
            self.memory.sample_buffer(self.batch_size)
            
            
        reward = T.tensor(reward, dtype=T.float).to(self.actor.device)
        done = T.tensor(done, dtype=T.bool).to(self.actor.device)
        state_ = T.tensor(new_state, dtype = T.float).to(self.actor.device)
        state = T.tensor(state, dtype=T.float).to(self.actor.device)
        action = T.tensor(action, dtype=T.float).to(self.actor.device)
        
        value = self.value(state).view(-1) ##view(-1): returns with one less dimension 
        value_ = self.target_value(state_).view(-1)
        value_ = value_.masked_fill(done, 0.0) #value at the terminal is 0
        
       
        actions, log_probs = self.actor.sample_normal(state, reparameterize = False) #get actions from the new policy 
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy)
        critic_value = critic_value.view(-1)
        
        #value network loss
        self.value.optimizer.zero_grad() ##zero_graD() 뭐인지 
        value_target = (critic_value - log_probs).detach()
        value_loss = 0.5 * F.mse_loss(value, value_target)
        value_loss.backward()
        self.value.optimizer.step()
        
        #actor network loss 
        actions, log_probs = self.actor.sample_normal(state, reparameterize=True) ## 왜 여기서는 reparameterize 하는지
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy)
        critic_value = critic_value.view(-1)
        
        actor_loss = log_probs - critic_value
        actor_loss = T.mean(actor_loss)
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()
        
        
        #critic network loss
        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()
        q_hat = self.scale *reward + self.gamma*value_.detach()
        q1_old_policy = self.critic_1.forward(state, action).view(-1)
        q2_old_policy = self.critic_2.forward(state, action).view(-1)
        critic_1_loss = 0.5 * F.mse_loss(q1_old_policy, q_hat)
        critic_2_loss = 0.5 *F.mse_loss(q2_old_policy, q_hat)
        
        critic_loss = critic_1_loss + critic_2_loss
        critic_loss.backward()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()
        
        self.update_network_parameters() #target_value 를 value 와 동일하게 초기화 
        

if __name__ == '__main__':
    wandb.login()
    env = gym.make('HalfCheetah-v5')
    config  = {
        "alpha": 0.0003, #action network learning rate
        "beta"  :0.0003,  #critic and value network learning rate
        "env": None,
        "gamma": 0.99, #discount factor
        "max_size" : 1000000,
        "tau": 0.005, #soft update coefficient
        "layer1_size" :  256, 
        "layer2_size": 256, 
        "batch_size" :256, 
        "reward_scale" :5, # 보상 크기 조절 
        "total_timesteps" : 100000
    } 
    number = input("run number:")
    notes = input("notes:")
    run = wandb.init(
        project = "HalfCheetah SAC",
        name = f"run{number}",
        notes = notes,
        config = config
    )
    agent = Agent(input_dims = env.observation_space.shape, env=env, n_actions = env.action_space.shape[0], alpha = config["alpha"], beta = config["beta"], gamma = config["gamma"], 
                  max_size = config["max_size"], tau = config["tau"], batch_size=config["batch_size"], reward_scale = config["reward_scale"])
    total_timesteps = config["total_timesteps"]
    best_score = -np.inf
    score_history = []
    load_checkpoint = False
    if load_checkpoint:
        agent.load_models()
        env.render(mode='human')
    steps= 0
    n_episode =0
    while steps < total_timesteps :
        observation, _info = env.reset()
        done=False
        score=0
        while not done:
            action = agent.choose_action(observation) #returns action
            observation_ , reward, terminated, truncated, info = env.step(action)
            done = truncated or terminated
            score += reward
            steps += 1
            agent.remember(observation, action, reward, observation_, done)
            if not load_checkpoint:
                agent.learn()
            observation = observation_
        n_episode +=1
        score_history.append(score)
        avg_score = np.mean(score_history[-5:])
        
        if avg_score > best_score : 
            best_score = avg_score
            if not load_checkpoint:
                agent.save_models()
                
        print('episode' , n_episode, 'score %.1f' %score, 'avg_score%.1f'% avg_score)
        wandb.log({
         "avg_score" : avg_score})
        
        #TEST 
    model = agent.load_models()
    num_episodes =10
    all_Returns = []
    for i in range(num_episodes):
        done =False
        Return = 0
        obs, _info = env.reset()
        while not done:
            action = agent.choose_action(obs)
            obs_, rewards, terminated, truncated, info = env.step(action)
            done = truncated or terminated
            obs = obs_
            Return += rewards
        all_Returns.append(Return)
        mean_returns = np.mean(all_Returns)

    print("mean_return %0.1f" %mean_returns)
        
    wandb.log({
         "/test/Mean return" : mean_returns
     }
     )
wandb.finish()
    

        
        
        
        
        
        
        
    
    
    
        
        
            
    
        
        
 
    

        
        
        
        
        