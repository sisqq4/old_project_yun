from agent import*
import numpy as np
import matplotlib.pyplot as plt
import random as rd
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
class Option:
    state_size=14
    action_size=25
    boundary=[[-5000,5000],[-5000,5000],[0,10000]]
    explode_range=100#爆炸范围 m

    start_position=[[-500,0,5000],[500,0,5000]]#两个阵营的起始位置
    position_range=[150,150,150]#起始位置随机范围
    start_angle=[[0,0,180],[0,0,0]]
    angle_range=[0,0,0]
    plane_speed=10
    missile_speed=1000

    g=9.8
    time_unit=0.1
    max_step=1000
    batch_size=2048
    warm_up=2000
    random_position=True
    test_freq=500
    test_count=100
    save_dir='data/runs/'+datetime.now().strftime("%Y-%m-%d %H-%M-%S")
class Env:
    def __init__(self,opt:Option) -> None:
        self.g=opt.g
        self.time_unit=opt.time_unit
        self.boundary=opt.boundary
        self.explode_range=opt.explode_range

        self.plane=Plane(0,opt.start_position[0],opt.start_angle[0],opt.plane_speed,0,[],None)
        self.missile=Missile(0,opt.start_position[1],opt.start_angle[1],opt.missile_speed,1,None)
        self.missile.net=DQNModel(state_size=opt.state_size,action_size=opt.action_size,gamma=0.95,lr=0.001)
        self.missile.rpm=RPM(100000)
        self.missile.target=self.plane
        self.done=False
        self.data=[]
    def reset(self,opt:Option):
        if opt.random_position:
            self.plane.position=self.get_random_position(opt,plane=True)
            self.missile.position=self.get_random_position(opt,plane=False)
        else:
            self.plane.position=copy.deepcopy(opt.start_position[0])
            self.missile.position=copy.deepcopy(opt.start_position[1])
        self.mlist=copy.deepcopy(self.missile.position)
        self.tlist=copy.deepcopy(self.plane.position)
        self.plane.angle=copy.deepcopy(opt.start_angle[0])
        self.missile.angle=copy.deepcopy(opt.start_angle[1])
        self.done=False
        self.data=[[],[]]
        #print(self.plane.speed,self.plane.angle[1])
        return self.get_state()
    def get_state(self):
        state=self.missile.vapnorm()
        state=np.append(state,self.missile.target.vapnorm())
        return state
    def get_random_position(self,opt:Opt,plane=True):
        res=[]
        belong=0 if plane else 1
        for i in range(3):
            res.append(opt.start_position[belong][i]+rd.uniform(-opt.position_range[i],opt.position_range[i]))
        return res


        
    def step(self):
        self.plane.action_step_count+=1
        if self.plane.action_step_count==20:
            self.plane.act=self.random_act()
            self.plane.action_step_count=0
        n1,n2,roll,_=self.plane.act
        self.tlist=copy.deepcopy(self.plane.position)
        self.plane.step(n1,n2,roll,self.g,self.time_unit)
        
        
        n1,n2,_,_=self.missile.act
        self.mlist=self.missile.step2(n1,n2,self.mlist,self.g,self.time_unit)
        
        if self.missile.is_hit(self.explode_range):
            self.done=True
        for obj in [self.missile]:
            if obj.hit_boundary(self.boundary):
                self.done=True
        self.data[0].append(copy.deepcopy(self.plane.position))
        self.data[1].append(copy.deepcopy(self.missile.position))
    def random_act(self):
        temp=rd.randint(0,4)
        if temp==0:
            return [0, 2, m.acos(1 / 2),0]
        elif temp==1:
            return [0, 2, -m.acos(1 / 2),0]
        elif temp==2:
            return [0, 2, 0, 0]
        elif temp==3:
            return [0, 1, 0, 0]
        else:
            return [0, 0, 0, 0]
    def write_csv(self):
        pass
    def save_fig(self,opt:Option,name=''):
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        for i in range(2):
            points=np.array(self.data[i])
            x = points[:, 0]
            y = points[:, 1]
            z = points[:, 2]
            ax.scatter(x, y, z)
        ax.set_xlim(opt.boundary[0][0], opt.boundary[0][1])
        ax.set_ylim(opt.boundary[1][0], opt.boundary[1][1])
        ax.set_zlim(opt.boundary[2][0], opt.boundary[2][1])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        plt.savefig(opt.save_dir+'/trace.jpg')


def test_model(opt:Option,env:Env):
    step=0
    state=env.reset(opt)
    while(not env.done and step<opt.max_step):
        step+=1
        env.missile.state=state
        env.missile.act = env.missile.predict()
        env.step()
        state=env.get_state()
    return step,env.missile.is_hit(env.explode_range)
if __name__=='__main__':
    opt=Option()
    writer = SummaryWriter(log_dir=opt.save_dir)
    
    env=Env(opt)
    pre_state=env.reset(opt)
    total_reward_list=[]
    loss_list=[]
    counter=1
    for episode in range(200000):
        step=0
        reward_list=[]
        loss_list=[]
        while(not env.done and step<opt.max_step):
            step+=1
            env.missile.state=pre_state
            env.missile.act = env.missile.sample()#tool.guidance(env.missile,env.plane,env.mlist,env.tlist,4,4,env.g,env.time_unit)#env.missile.sample()
            env.step()
            reward=env.missile.get_reward(env.boundary)
            if env.done:
                if env.missile.hit_boundary(env.boundary):
                    reward-=10
                elif env.missile.is_hit(opt.explode_range):
                    reward+=10
            reward_list.append(reward)
            state=env.get_state()
            env.missile.rpm.add((pre_state,env.missile.act_index,reward,state,env.done))
            pre_state=state
            rpm=env.missile.rpm
            counter+=1
            if rpm.size()>opt.warm_up and counter%20==0:
                loss = env.missile.net.learn(*(zip(*rpm.sample(batch_size=opt.batch_size))))
                loss_list.append(loss)
        print('episode:'+str(episode)+'|step:'+str(step)+'|reward:'+str(format(np.mean(reward_list), '.4f')+'|loss:'+str(format(np.mean(loss_list), '.4f'))),end='\r',flush=True)
        #total_reward_list.append(np.mean(reward_list))
        writer.add_scalar('reward', np.mean(reward_list), episode)
        writer.add_scalar('step', step, episode)
        if episode%opt.test_freq==0:
            step_cnt=0;hit_cnt=0
            #print('                ',end='\r')
            for i in range(opt.test_count):
                s,h=test_model(opt,env)
                step_cnt+=s
                if h:
                    hit_cnt+=1
                print('test>>step:'+str(s),end='           \r')
                env.save_fig(opt)
            print('                ',end='\r')
            print('step_cnt:',step_cnt/opt.test_count,'hit_cnt:',hit_cnt,'             ')
            writer.add_scalar('hit', hit_cnt, episode/opt.test_freq)
        pre_state = env.reset(opt)    
    writer.close()


