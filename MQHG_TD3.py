import pickle
import numpy as np
import torch
import torch.nn as nn

from TD3_Based_Agent.Priority_replay import Memory
from TD3_Based_Agent.Network_model import Actor,Critic
from TD3_Based_Agent.util import hard_update, soft_update

seed = 2
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

## Hyperparameters
MEMORY_CAPACITY = 50000
BATCH_SIZE = 128
GAMMA = 0.98
LR_C = 0.0003
LR_A = 0.0002
TAU = 0.005
POLICY_NOISE = 0.15
POLICY_FREQ = 1
NOISE_CLIP = 0.5

class DRL(object):
        
    def __init__(self, state_dim, action_dim, max_action, LR_C = LR_C, LR_A = LR_A):

        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        # Hyperparameters configuration
        self.state_dim = state_dim[0] * state_dim[1]
        self.state_dim_width = state_dim[0]
        self.state_dim_height = state_dim[1]
        self.action_dim = action_dim
        self.batch_size = BATCH_SIZE
        self.gamma = GAMMA
        self.tau = TAU
        self.policy_noise = POLICY_NOISE
        self.noise_clip = NOISE_CLIP
        self.policy_freq = POLICY_FREQ
        self.itera = 0

        # Priority Experience Replay Buffer
        self.pointer = 0
        self.memory = Memory(MEMORY_CAPACITY)
        
        self.actor = Actor(self.state_dim, self.action_dim, max_action).to(self.device)
        self.actor_target = Actor(self.state_dim, self.action_dim, max_action).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),LR_A)
        self.actor_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.actor_optimizer, 0.9996)
        self.previous_epoch = 0
        
        self.critic = Critic(self.state_dim, self.action_dim).to(self.device)
        self.critic_target = Critic(self.state_dim, self.action_dim).to(self.device)
        self.critic_optimizers = torch.optim.Adam(self.critic.parameters(),LR_C)
        
        hard_update(self.actor_target, self.actor)
        hard_update(self.critic_target, self.critic)
        
            
    def learn(self, batch_size = BATCH_SIZE, epoch=0):

        ## batched state, batched action, batched action from expert, batched intervention signal, batched reward, batched next state
        batch_state, batch_action, batch_human_action, batch_intervation, batch_reward, batch_next_state, batch_idx, ISWeights = self.retrive(batch_size)
        batch_state = torch.tensor(batch_state, dtype=torch.float).reshape(batch_size, self.state_dim_height, self.state_dim_width).to(self.device)
        batch_action = torch.tensor(batch_action, dtype=torch.float).to(self.device)
        batch_human_action = torch.tensor(batch_human_action, dtype=torch.float).to(self.device)
        batch_reward = torch.tensor(batch_reward, dtype=torch.float).to(self.device)
        batch_next_state = torch.tensor(batch_next_state, dtype=torch.float).reshape(batch_size, self.state_dim_height, self.state_dim_width).to(self.device)

        # initialize the loss variables
        loss_c, loss_a = 0, 0

        ## calculate the predicted values of the critic
        with torch.no_grad():
            # self.policy_noise = 0.2
            noise1 = (torch.randn_like(batch_action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip) #(-0.5,0.5)
            batch_next_action = (self.actor_target(batch_next_state).detach() + noise1).clamp(-0.5236,0.5236)
            target_q1, target_q2 = self.critic_target([batch_next_state, batch_next_action])
            target_q1 = target_q1.detach()
            target_q2 = target_q2.detach()
            target_q = torch.min(target_q1,target_q2)
            y_expected = batch_reward + self.gamma * target_q

        y_predicted1, y_predicted2 = self.critic.forward([batch_state, batch_action]) 
        td_errors = abs(y_expected - y_predicted1.detach())

        ## update the critic
        critic_loss = nn.MSELoss()
        loss_critic = critic_loss(y_predicted1,y_expected) + critic_loss(y_predicted2,y_expected)
        self.critic_optimizers.zero_grad()
        loss_critic.backward()
        self.critic_optimizers.step()
        
        ## update the actor
        if self.itera % self.policy_freq == 0:
            ## distinguish the intervention steps and non-intervention steps, and their corresponded variables
            index, _ = np.where(batch_intervation == 1)
            batch_state2, batch_action2 = batch_state[index], batch_action[index]
            pred_actions = self.actor.forward(batch_state)
            
            ## if there exists human intervention steps
            if batch_state2.size(0) != 0:

                ## calculate q-advantage metric
                with torch.no_grad():
                    
                    # q_adv = torch.exp(self.critic_target([batch_state, batch_action])[0] - self.critic_target([batch_state, pred_actions])[0])
                    q_adv1 = torch.exp(self.critic_target([batch_state, batch_action])[0] - self.critic_target([batch_state, pred_actions])[0])
                    q_adv2 = torch.exp(self.critic_target([batch_state, batch_action])[1] - self.critic_target([batch_state, pred_actions])[1])
                    q_adv = torch.min(q_adv1, q_adv2)
                    # q_adv = q_adv1
                    q_weight = torch.zeros_like(q_adv)
                    q_weight[index] = 1
                    qa_errors = q_adv * q_weight

                    q_adv[q_adv < 1] = 1
                    weights = q_adv - 1
                    weights = weights * q_weight
                    lam = 0.997 ** (epoch - 100) # episodic fading factor
            
                if epoch < 20:
                    imitation_loss = 3 * q_weight * ((pred_actions - batch_action)**2) 
                else:
                    imitation_loss = lam * weights * ((pred_actions - batch_action)**2)
                    imitation_loss = 0.0
            
            ## if there does not exist human intervention steps
            else:
                imitation_loss = 0.0
                qa_errors = 0.0

            # imitation_loss = 0.0
            qa_errors = 0.0

            # calculate the TD3 loss
            q1_value, q2_value = self.critic.forward([batch_state, pred_actions])
            # loss_actor = torch.mean(-q1_value+ imitation_loss)
            loss_actor = torch.mean(-torch.min(q1_value, q2_value) + imitation_loss)
            loss_actor = loss_actor.mean()
            self.actor_optimizer.zero_grad()
            loss_actor.backward()
            self.actor_optimizer.step()

            if epoch != self.previous_epoch:
                self.actor_scheduler.step() 
            self.previous_epoch = epoch

            #soft replacement for target networks
            soft_update(self.actor_target,self.actor,self.tau)
            soft_update(self.critic_target,self.critic,self.tau)

            loss_a = loss_actor.mean().item()

        loss_c = loss_critic.mean().item()
        
        self.itera += 1

        # TDQA priority calculation
        priorities = td_errors + qa_errors
        self.memory.batch_update(batch_idx, abs(priorities.detach().cpu().numpy()))
        
        return loss_c, loss_a


    def choose_action(self,state):
        state = torch.tensor(state, dtype=torch.float).reshape(self.state_dim_height, self.state_dim_width).to(self.device)
        state = state.unsqueeze(0)
        action = self.actor.forward(state).detach()
        action = action.squeeze(0).cpu().numpy()
        action = np.clip(action,-0.5236,0.5236)

        return action

    def Get_Qvalue(self, state, action):
        state = torch.tensor(state, dtype=torch.float).reshape(self.state_dim_height, self.state_dim_width).to(self.device)
        state = state.unsqueeze(0)
        # print(state.shape)

        action = torch.tensor(action, dtype=torch.float).to(self.device)
        action = action.unsqueeze(0)
        # print(action.shape)

        Qvalue_min = torch.min(self.critic.forward([state, action])[0], self.critic.forward([state, action])[1]).detach()
        Qvalue_1 = self.critic.forward([state, action])[0].detach()
        Qvalue_2 = self.critic.forward([state, action])[1].detach()
        Qvalue_min = Qvalue_min.squeeze(0).cpu().numpy()
        Qvalue_1 = Qvalue_1.squeeze(0).cpu().numpy()
        Qvalue_2 = Qvalue_2.squeeze(0).cpu().numpy()

        return Qvalue_min, Qvalue_1, Qvalue_2
    

    def store_transition(self, State, action, human_action, intervention, reward, next_State):
        ## state(3600,1), action(1,), action from expert(1,), intervention signal(1,), reward(1,), next state(3600,1)
        transition = np.hstack((State, action, human_action, intervention, reward, next_State)) 
        self.memory.store(transition)
        self.pointer += 1
    

    def retrive(self, batch_size):

        batch_idx, batch_memory, ISWeights = self.memory.sample(batch_size)
        batch_state = batch_memory[:, :self.state_dim]
        batch_action = batch_memory[:, self.state_dim: self.state_dim + self.action_dim]
        batch_human_action = batch_memory[:, self.state_dim + self.action_dim: self.state_dim + self.action_dim + self.action_dim]
        batch_intervation = batch_memory[:, -self.state_dim - 2: -self.state_dim - 1]
        batch_reward = batch_memory[:, -self.state_dim - 1: -self.state_dim]
        batch_next_state = batch_memory[:, -self.state_dim:]
        ## batched state, batched action, batched action from expert, batched intervention signal, batched reward, batched next state
        return batch_state, batch_action, batch_human_action, batch_intervation, batch_reward, batch_next_state, batch_idx, ISWeights
    

    def memory_save(self, output):
        
        per = open("{}/memory.pkl".format(output), 'wb')
        str = pickle.dumps(self.memory)
        per.write(str)
        per.close()
    

    def memory_load(self, output):
        
        with open("{}/memory.pkl".format(output),'rb') as file:
            self.memory  = pickle.loads(file.read())
    

    def load_model(self, output):
        if output is None: return
        self.actor.load_state_dict(torch.load('{}/actor.pkl'.format(output)))
        self.critic.load_state_dict(torch.load('{}/critic.pkl'.format(output)))

    def load_BC_model(self, path):
        self.actor.load_state_dict(torch.load(path))
        self.actor_target.load_state_dict(torch.load(path))
        print("====================================")
        print("BC_Model has been loaded!!!")
        print("====================================")


    def save_model(self, output):
        torch.save(self.actor.state_dict(), '{}/actor.pkl'.format(output))
        torch.save(self.critic.state_dict(), '{}/critic.pkl'.format(output))
        

    def save(self, log_dir, epoch):
        checkpoint = {'actor':self.actor.state_dict(), 
                      'actor_target':self.actor_target.state_dict(),
                      'actor_optimizer':self.actor_optimizer.state_dict(), 
                      'critic':self.critic.state_dict(),
                      'critic_target':self.critic_target.state_dict(),
                      'critic_optimizers':self.critic_optimizers.state_dict(),
                      'epoch':epoch}
        torch.save(checkpoint, log_dir)
    

    def load(self, log_dir):
        checkpoint = torch.load(log_dir)
        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.critic_optimizers.load_state_dict(checkpoint['critic_optimizers'])
        print("====================================")
        print("DRL_Model has been loaded!!!")
        print("====================================")
    
