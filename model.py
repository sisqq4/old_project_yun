import copy,os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import math as m
from options import *
import torch.nn.functional as F

class DQNModel:
    learnable=True#可学习性为True，是神经网络
    def __init__(self, state_size, action_size, gamma, lr, e_greed=0.1, e_greed_decrement=0,device=Opt.device):
        self.device=device
        self.learnable=True
        self.action_size = action_size
        self.global_step = 0
        self.update_target_steps = 100  # 每20个时间步更新一次目标网络的参数
        self.e_greed = e_greed  # ϵ-greedy中的ϵ
        self.e_greed_decrement = e_greed_decrement  # ϵ的动态更新因子
        self.model = Double_DQN(state_size,action_size).to(self.device)
        self.target_model = copy.deepcopy(self.model).to(self.device)
        self.gamma = gamma  # 回报折扣因子
        self.lr = lr
        self.mse_loss = nn.MSELoss(reduction='mean')
        self.optimizer = optim.Adam(lr=lr, params=self.model.parameters())

    def sample(self, state)->int:# 使用行为策略生成动作
        temp = np.random.random()  # 随机取值[0.0, 1.0)
        if temp < self.e_greed:# 探索
            act = np.random.randint(self.action_size)  
        else:#使用策略，但仍有1%的可能探索
            if np.random.random() < 0.01:
                act = np.random.randint(self.action_size)
            else:
                act = self.predict(state) 
        self.e_greed = max(0.1, self.e_greed - self.e_greed_decrement) # 动态更改e_greed,但不小于0.1
        return act

    # 使用习得策略预测
    def predict(self, state):
        state = torch.tensor(state, dtype=torch.float32).to(self.device)
        pred_q = self.model(state).to(self.device)
        act = int(pred_q.argmax())# 选取概率值最大的动作
        return act

    
    def learn(self, state, action, reward, next_state, terminal):
        """更新DQN网络
        Args:
            state(np.float32): shape of (batch_size, state_size)
            act(np.int32): shape of (batch_size)
            reward(np.float32): shape of (batch_size)
            next_state(np.float32): shape of (batch_size, state_size)
            terminal(np.float32): shape of (batch_size)
        Returns:
            loss(float)
        """
        if self.global_step % self.update_target_steps == 0:
            self.target_model.load_state_dict(self.model.state_dict())# 更新目标网络
        self.global_step += 1

        action = np.expand_dims(action, axis=-1)
        reward = np.expand_dims(reward, axis=-1)
        terminal = np.expand_dims(terminal, axis=-1)

        state = np.array(state)
        next_state = np.array(next_state)
        state = torch.tensor(state, dtype=torch.float32).to(self.device)
        action = torch.tensor(action, dtype=torch.int32).to(self.device)
        reward = torch.tensor(reward, dtype=torch.float32).to(self.device)
        next_state = torch.tensor(next_state, dtype=torch.float32).to(self.device)
        terminal = torch.tensor(terminal, dtype=torch.float32).to(self.device)
        
        pred_values = self.model(state)# DQN网络做正向传播

        
        action_dim = pred_values.shape[-1]# action的维度
        

        # 删除输入action的Shape中尺寸为1的维度
        action = torch.squeeze(action, dim=-1)

        # action进行onehot编码
        action_onehot = nn.functional.one_hot(action.to(torch.int64), num_classes=action_dim)
        
        pred_value = torch.multiply(pred_values, action_onehot)
        pred_value = torch.sum(pred_value, dim=1, keepdim=True)

        '''for i in range(len(terminal)):
            if terminal[i] != -1:
                terminal[i] = True
            else:
                terminal[i] = False'''

        # target Q
        with torch.no_grad():
            # 2. 目标网络做正向传播
            max_v = self.target_model(next_state).max(1, keepdim=True)
            # 3. TD 目标
            target = reward + (1 - terminal) * self.gamma * max_v.values

        # 4. TD 误差
        loss = self.mse_loss(pred_value, target)

        # 更新DQN的参数
        self.optimizer.zero_grad()# 梯度清零
        loss.backward()# 反向计算梯度
        self.optimizer.step()# 梯度更新
        return loss.detach().cpu()
    def save(self,fname,episode):
        self.model.save(fname,episode)
    def load(self, fname):
        self.model.load(fname)
class Double_DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(Double_DQN, self).__init__()
        # 12_5 - 12_13都是128

        self.fc1 = nn.Linear(state_size, 512)
        self.fc2 = nn.Linear(512, 1024)
        self.fc3 = nn.Linear(1024, action_size)

        self.relu = nn.ReLU()

    def forward(self, state):
        out = self.relu(self.fc1(state))
        out = self.relu(self.fc2(out))
        q = self.fc3(out)
        return q
    
    def save(self,fname,episode):
        folder_path='data/model/'+str(episode)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        filepath=folder_path+'/'+fname+'.pth'
        torch.save(self.state_dict(), filepath)

    def load(self, filename):
        self.load_state_dict(torch.load('data/model/'+filename))

    
from collections import deque
from options import *

class RPM(object):

    def __init__(self, memory_size=Opt.memory_size):
        self.memory_size = memory_size
        self.buffer = deque(maxlen=self.memory_size)

    # 增加经验，因为经验数组是存放在deque中的，deque是双端队列，
    # 我们的deque指定了大小，当deque满了之后再add元素，则会自动把队首的元素出队
    def add(self, experience):
        self.buffer.append(copy.deepcopy(experience))

    def size(self):
        return len(self.buffer)

    # continuous=True则表示连续取batch_size个经验
    def sample(self, batch_size, continuous=False):

        # 选取的经验数目是否超过缓冲区内经验的数目
        if batch_size > len(self.buffer):
            batch_size = len(self.buffer)

        # 是否连续取经验
        if continuous:
            # random.randint(a，b) 返回[a，b]之间的任意整数
            rand = np.random.randint(0, len(self.buffer) - batch_size)
            return [self.buffer[i] for i in range(rand, rand + batch_size)]
        else:
            # numpy.random.choice(a, size=None, replace=True, p=None)
            # a 如果是数组则在数组中采样；a如果是整数，则从[0,a-1]这个序列中随机采样
            # size 如果是整数则表示采样的数量
            # replace为True可以重复采样；为false不会重复
            # p 是一个数组，表示a中每个元素采样的概率；为None则表示等概率采样
            indexes = np.random.choice(np.arange(len(self.buffer)), size=batch_size, replace=False)
            return [self.buffer[i] for i in indexes]

    def clear(self):
        self.buffer.clear()
class Guidance:#比例导引
    learnable=False
    k1=Opt.k1
    k2=Opt.k2
    def __init__(self,g) -> None:
        self.missile=None#所属的导弹
        self.g=g
    def sample(self,state):
        missile=self.missile;plane=self.missile.target
        dpitch=m.atan((plane.z-missile.z)/((plane.x-missile.x)**2+(plane.y-missile.y)**2)**0.5)
        nz=self.k1*((dpitch-missile.pitch)/m.pi/2)*missile.speed/self.g+m.cos(missile.pitch)
        dy=(plane.y-missile.y);dx=plane.x-missile.x
        dyaw=m.atan(abs(dy)/(abs(dx)+1e-8))
        if dx<0 and dy<0:
            dyaw+=-m.pi
        elif dx<0 and dy>0:
            dyaw=m.pi-dyaw
        elif dx>0 and dy<0:
            dyaw=-dyaw
        dyaw=-dyaw
        ddyaw=missile.yaw-dyaw
        if ddyaw > m.pi:
            ddyaw = ddyaw-2 * m.pi
        elif ddyaw < -m.pi:
            ddyaw = 2 * m.pi + ddyaw
        ny=self.k2*((ddyaw)/m.pi/2)*missile.speed/self.g
        #ny=dyaw
        return ny,nz,0,0
    def sample_old(self,state):#正常比例导引，但是不准可能存在错误，暂时弃用
        missile=self.missile;target=self.missile.target
        dx = missile.speed * m.cos(missile.pitch) * m.cos(missile.yaw)
        dy = - missile.speed * m.cos(missile.pitch) * m.sin(missile.yaw)
        dz = missile.speed * m.sin(missile.pitch)
        dx_t = target.speed * m.cos(target.pitch) * m.cos(target.yaw)
        dy_t = - target.speed * m.cos(target.pitch) * m.sin(target.yaw)
        dz_t = target.speed * m.sin(target.pitch)
        dist = missile.distence(target)
        dR = ((missile.z - target.z) * (dz - dz_t) + (missile.y - target.y) * (dy - dy_t) + 
              (missile.x - target.x) * (dx - dx_t)) / dist
        dtheta_L = ((dz_t - dz) * m.sqrt((target.x - missile.x) ** 2 + (target.y - missile.y) ** 2) - 
            (target.z - missile.z) * ((target.x - missile.x) * (dx_t - dx) + (target.y - missile.y) * (dy_t - dy)) / 
            m.sqrt((target.x - missile.x) ** 2 + (target.y - missile.y) ** 2)) / (dist**2)
        nz = self.k1 * abs(dR) * dtheta_L / self.g+np.cos(missile.pitch)
        dfea_L = ((dy_t - dy) * (target.x - missile.x) - (target.y - missile.y) * (dx_t - dx)) / (
                (target.x - missile.x) ** 2 + (target.y - missile.y) ** 2)
        ny = self.k2 * abs(dR) * dfea_L / self.g

        return ny,nz,0,0