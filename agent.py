from options import *
import numpy as np
import math as m
import tool,action_space
from typing import List
from model import *

class Agent:
    def __init__(self,no,position,angle,speed,belong,net) -> None:
        self.no=no
        self.position=copy.deepcopy(position)#x,y,z
        self.angle=copy.deepcopy(angle)      #roll,pitch,yaw
        self.speed=speed
        self.belong=belong
        self.net=net
        self.rpm=RPM()
        self.state=None
        self.next_state=None
        self.act_index=None
        self.act=None
        self.reward=0
    @property
    def x(self):
        return self.position[0]
    @property
    def y(self):
        return self.position[1]
    @property
    def z(self):
        return self.position[2]
    @x.setter
    def x(self,value):
        self.position[0]=value
    @y.setter
    def y(self,value):
        self.position[1]=value
    @z.setter
    def z(self,value):
        self.position[2]=value
    @property
    def roll(self):#存储角度，输出弧度
        return tool.torad(self.angle[0])    
    @property
    def pitch(self):
        return tool.torad(self.angle[1])
    @property
    def yaw(self):
        return tool.torad(self.angle[2])
    @roll.setter
    def roll(self,value):#输入弧度，存储角度
        self.angle[0]=tool.todeg(value)
    @pitch.setter
    def pitch(self,value):
        self.angle[1]=tool.todeg(value)
    @yaw.setter
    def yaw(self,value):
        self.angle[2]=tool.todeg(value)
    
    def sample(self):
        self.act_index=self.net.sample(self.state)
        act=self.action_space()[self.act_index].tolist()
        return act
    def predict(self):
        self.act_index=self.net.predict(self.state)
        act=self.action_space()[self.act_index].tolist()
        return act
    def __repr__(self) -> str:
        return str(self.__dict__)
    
    def pnorm(self,opt=Opt()):
        res=[]
        for i in range(3):
            res.append(tool.norm(self.position[i],opt.boundary[i][0],opt.boundary[i][1]))
        return np.array(res)
    def anorm(self):
        res=[]
        for i in range(3):
            res.append(tool.norm(self.angle[i],-180,180))
        return np.array(res)
    def apnorm(self):
        return np.append(self.pnorm(),self.anorm())
    def vapnorm(self):
        return np.append(self.apnorm(),np.array([tool.norm(self.speed,0,2000)]))
    def action_space(self)->np.ndarray:
        raise ValueError("err->virtual fun!")
    def step(self):
        raise ValueError("err->virtual fun!")
    def distence(self,agent):
        return tool.distence(self.position,agent.position)
    def hit_boundary(self,boundary):
        for i in range(3):
            if self.position[i]<=boundary[i][0] or self.position[i]>=boundary[i][1]:
                return True
        return False
    def get_reward(self,boundary):
        reward=0
        
        r=boundary[0][1]-boundary[0][0]
        for i in range(3):
            min_gap=999999999
            for boun in boundary[i]:
                gap=abs(self.position[i]-boun)
                if gap<=min_gap:
                    min_gap=gap
            reward=(min_gap-r/2)/(r/2)
        return reward
    '''
    <eposide/>
    plane:plane_belong_no
    missile:missile_belong_no#先假设每架飞机只有一枚导弹
    '''
    def save(self,episode):
        fname='plane' if isinstance(self,Plane) else 'missile'
        fname+=str(self.belong)+str(self.no)
        self.net.save(fname,episode)
    def load(self,fname):
        self.net.load(fname)

class Plane(Agent):
    def __init__(self,no,position,angle,speed,belong,missile_list,net) -> None:
        super(Plane, self).__init__(no,position,angle,speed,belong,net)
        self.missile_list:List[Missile]=missile_list
        self.action_step_count=19
    def step(self,nx,nz,roll,g,dt):
        self.roll=roll
        dv = g * (nx - m.sin(self.pitch))  # 速度标量加速度
        dpitch = (g / self.speed) * (nz * m.cos(self.roll) - m.cos(self.pitch))  # 俯仰角速度
        dyaw = g * nz * m.sin(self.roll) / (self.speed * m.cos(self.pitch))  # 偏航角速度
        self.speed += dv * dt
        if -m.pi*4/9<=self.pitch<=m.pi*4/9:#加入俯仰角限制
            self.pitch += dpitch * dt
        self.yaw += dyaw * dt
        
        self.x += self.speed * m.cos(self.pitch) * m.cos(self.yaw) * dt
        self.y -= self.speed * m.cos(self.pitch) * m.sin(self.yaw) * dt
        self.z += self.speed * m.sin(self.pitch) * dt#高度轴

        for missile in self.missile_list:
            if not missile.launched:
                missile.position=copy.deepcopy(self.position)
                missile.angle=copy.deepcopy(self.angle)
    def launch_missile(self,missile,target):
            if missile.launched==False:
                missile.target=target
                missile.launched=True
        
    def action_space(self):
        return action_space.get()
    def get_reward(self,boundary,plane_list,missile_list):
        reward=super().get_reward(boundary)
        for enemy_plane in plane_list[1-self.belong]:
            distence=self.distence(enemy_plane)
            if distence<200000:
                reward+=((200000-distence)/2000000)**0.5
        for enemy_missile in missile_list:
            if not enemy_missile.belong == self.belong:
                distence=self.distence(enemy_missile)
                if distence<200000:
                    reward+=(distence/800000)**2
                    if distence<=Opt.explode_range+50:
                        reward=-1
        return reward
    
    

class Missile(Agent):
    def __init__(self,no,position,angle,speed,belong,net) -> None:
        super(Missile, self).__init__(no,position,angle,speed,belong,net)
        self.target:Plane=None
        self.launched=False

    def aplnorm(self):
        lanch_norm=np.array([1.0]) if self.launched else np.array([0.0])
        return np.append(lanch_norm,self.apnorm())
    def action_space(self):
        return action_space.missile_get(Opt.missile_train_mod)
    def sample(self):
        if self.net.learnable:#是神经网络，返回的是下标
            self.act_index=self.net.sample(self.state)
            act=self.action_space()[self.act_index]
            return act
        else:#是比例导引等数学方法，返回的是ny,nz...
            return self.net.sample(self.state)
    def predict(self):
        self.act_index=self.net.predict(self.state)
        act=self.action_space()[self.act_index]
        return act

    def step(self,ny,nz,roll,g,dt):
        if Opt.missile_train_mod==1:#输入普通制导的参数
            ny,nz,_,_=tool.common_guidance(self,self.target,ny,nz,g)
        self.pitch += g / self.speed * (nz - m.cos(self.pitch)) * dt
        self.yaw -= g / (self.speed * m.cos(self.pitch)) * ny * dt
        dx = self.speed * m.cos(self.pitch) * m.cos(self.yaw)
        dy = - self.speed * m.cos(self.pitch) * m.sin(self.yaw)
        dz = self.speed * m.sin(self.pitch) 
        self.x += dx*dt
        self.y += dy*dt
        self.z += dz*dt
    def step2(self,ny,nz,mlist:list,g,dt,drag_coefficient=0.001):
        mx1 = self.x
        my1 = self.y
        mz1 = self.z
        vm = self.speed

        mx0, my0, mz0 = mlist

        speed_yaw0 = m.atan2(my1 - my0, mx1 - mx0)
        speed_pitch0 = m.atan2(m.sqrt((mx1 - mx0) * (mx1 - mx0) + (my1 - my0) * (my1 - my0)), mz1 - mz0)
        speed_yaw1 = ny * g * dt / vm + speed_yaw0
        speed_pitch1 = nz * g * dt / vm + speed_pitch0
        self.yaw = -speed_yaw1
        self.pitch = (m.pi / 2 - speed_pitch1)
        # 更新导弹速度
        vx = vm * m.cos(self.pitch) * m.cos(self.yaw)
        vy = vm * m.cos(self.pitch) * m.sin(-self.yaw)
        vz = vm * m.sin(self.pitch)
        vz -= g * dt

        self.speed = m.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
        self.speed -= drag_coefficient * self.speed * dt

        mx2 = mx1 + dt * vm * m.sin(speed_pitch1) * m.cos(speed_yaw1)
        my2 = my1 + dt * vm * m.sin(speed_pitch1) * m.sin(speed_yaw1)
        mz2 = mz1 + dt * vm * m.cos(speed_pitch1)

        self.x = mx2
        self.y = my2
        self.z = mz2

        return [mx1, my1, mz1]
    def is_hit(self,range):
        return self.distence(self.target)<=range
    def cal_state(self):
        state=self.aplnorm()
        state=np.append(state,self.target.apnorm())
        self.state=state
    def get_reward(self,boundary):
        reward=super().get_reward(boundary)*0.5
        r=boundary[0][1]-boundary[0][0]
        distence=self.distence(self.target)
        reward+=(r/2-distence)/(r/2)*0.5
        '''if distence<5000:
            reward+=((5000-distence)/50000)
        if distence>5000:
            reward-=((distence-5000)/30000)
        if distence<1000:
            reward+=(1000-distence)/3000
        if distence<=Opt.explode_range:
            reward=3'''
        return reward
    def explode(self):#临时：触碰边界时变成未发射状态
        self.launched=False
    
if __name__=="__main__":
    p=Plane([1,2,3],[30,2,3],100,0,[],None)

    print(m.sin(p.pitch))
    p.pitch+=m.pi/6*5
    print(p.angle[0])
