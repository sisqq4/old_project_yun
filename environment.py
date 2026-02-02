from options import *
from agent import *
from typing import List
import random
import numpy as np
class Env:
    def __init__(self,opt:Opt,net_list,rpm_list) -> None:
        self.plane_agent=opt.plane_agent
        self.missile_agent=opt.missile_agent
        self.time_unit=1/opt.frame
        self.g=opt.g
        self.explode_range=opt.explode_range
        self.boundary=opt.boundary
        self.ini(opt,net_list,rpm_list)

    def ini(self,opt:Opt,net_list:List[List[List]],rpm_list):#net_list[0-plane,1-missile][敌我阵营][index]
        self.plane_list: List[List[Plane]] =[[],[]]
        #先默认一架飞机
        for i in range(2):#敌我阵营
            position=[]
            angle=[]
            for p in range(3):
                position.append(random.uniform(opt.start_position[i][p]-opt.position_range[p],opt.start_position[i][p]+opt.position_range[p]))
                angle.append(random.uniform(opt.start_angle[i][p]-opt.angle_range[p],opt.start_angle[i][p]+opt.angle_range[p]))
            missile_list=[]
            for m_i in range(opt.missile_count):
                net=net_list[1][i][m_i]
                missile=Missile(m_i,position,angle,opt.missile_speed,i,net)
                if rpm_list:missile.rpm=rpm_list[1][i][m_i]
                if(not self.missile_agent):#创建比例导引对象时导弹对象未创建，只能创建后赋值missile属性
                    net.missile=missile
                missile_list.append(missile)
            speed=opt.plane_speed
            self.plane_list[i].append(Plane(0,position,angle,speed,i,missile_list,net_list[0][i][0]))

        self.missile_list:List[Missile]=[]#已发射的导弹列表
        self.done=False
        self.data=[{},{}]
        '''
        data:
            [plane_dict,missile_dict]
            plane_dict: plane->[belong,start_time,[[x,y,z,r1,r2,r3]...]]
            missile_dict: missile->[belong,start_time,[[x,y,z,r1,r2,r3]...]]
        '''
    def get_all_agent_list(self)->List[Agent]:#获取所有智能体列表，包括不在运动的
        agent_list=[]
        if self.plane_agent:
            agent_list=agent_list+self.plane_list[0]+self.plane_list[1]
        if self.missile_agent:
            for i in range(2):
                for plane in self.plane_list[i]:
                    for missile in plane.missile_list:
                        agent_list.append(missile)
        return agent_list
    def get_agent_list(self)->List[Agent]:#获取需要学习的智能体列表(正在运动的才需要学习)
        agent_list=self.get_all_agent_list()
        obj_list=self.get_obj_list()
        res=[]
        for agent in agent_list:
            if agent in obj_list:
                res.append(agent)
        return res
    def get_obj_list(self)->List[Agent]:#获取战场上运动的飞机导弹列表
        return self.plane_list[0]+self.plane_list[1]+self.missile_list
    def get_net_list(self):
        res=[[[],[]],[[],[]]]
        for i in range(2):
            for plane in self.plane_list[i]:
                res[0][i].append(plane.net)
                for missile in plane.missile_list:
                    res[1][i].append(missile.net)
        return res
    def get_rpm_list(self):
        res=[[[],[]],[[],[]]]
        for i in range(2):
            for plane in self.plane_list[i]:
                res[0][i].append(plane.rpm)
                for missile in plane.missile_list:
                    res[1][i].append(missile.rpm)
        return res    
    def step(self,step):#计算agent.reward, env.done
        obj_list=self.get_obj_list()
        for obj in obj_list:
            n1,n2,roll,_=obj.act
            obj.step(n1,n2,roll,self.g,self.time_unit)
        
        
        if self.plane_agent:#若飞机是需要学习，计算奖励
            for i in range(2):
                for plane in self.plane_list[i]:
                    plane.reward=plane.get_reward(self.boundary,self.plane_list,self.missile_list)
        if self.missile_agent:#若导弹是需要学习，计算奖励
            for missile in self.missile_list:
                missile.reward=missile.get_reward(self.boundary)

        for i in range(2):#发射导弹
            for plane in self.plane_list[i]:
                for missile in plane.missile_list:
                    if missile.launched==False:
                        plane.launch_missile(missile,self.plane_list[1-i][0])
                        self.missile_list.append(missile)
                        missile.cal_state()

        time=step*self.time_unit#存储数据
        for i in range(2):
            for plane in self.plane_list[i]:
                if(plane not in self.data[0]):
                    self.data[0][plane]=[plane.belong,time,[plane.position+plane.angle]]
                else:
                    self.data[0][plane][2].append(plane.position+plane.angle)
                for missile in plane.missile_list:
                    if(missile not in self.data[1]):
                        self.data[1][missile]=[missile.belong,time,[missile.position+missile.angle]]
                    else:
                        self.data[1][missile][2].append(missile.position+missile.angle)

        for missile in self.missile_list:
            if missile.is_hit(self.explode_range):
                self.done=True
        for obj in obj_list:
            if obj.hit_boundary(self.boundary):
                self.done=True
                return
                


        


    '''
    飞机：自己的数据->自己导弹->队友的数据->队友导弹->敌方飞机数据->敌方导弹
    导弹：自己的数据->目标数据->队友飞机数据->队友导弹->其他敌方飞机数据->敌方导弹
    <simple版>
    飞机：自己的数据[6]->自己导弹[7*1]->队友的数据[0]->队友导弹[0]->敌方飞机数据[6]->敌方导弹[7*1] total:26
    导弹：自己的数据[7]->目标数据[6] total:13
    '''
    def cal_state(self,next=True):#next=True时将计算的state存入智能体的next_state中，否则存入state
        for i in range(2):
            for plane in self.plane_list[i]:
                state=plane.apnorm()
                for missile in plane.missile_list:
                    state=np.append(state,missile.aplnorm())
                for friend_plane in self.plane_list[i]:#队友飞机
                    if not plane is friend_plane:
                        state=np.append(state,friend_plane.apnorm())
                        for friend_missile in friend_plane.missile_list:#队友导弹
                            state=np.append(state,friend_missile.aplnorm())
                for enemy_plane in self.plane_list[1-i]:#敌方飞机
                    state=np.append(state,enemy_plane.apnorm())
                    for enemy_missile in enemy_plane.missile_list:#敌方导弹
                        state=np.append(state,enemy_missile.aplnorm())
                if(next):
                    plane.next_state=state
                else:
                    plane.state=state
        for missile in self.missile_list:
            state=missile.aplnorm()
            state=np.append(state,missile.target.apnorm())
            if(next):
                missile.next_state=state
            else:
                missile.state=state

    def write_csv(self):
        for i in range(2):
            type='plane' if i==0 else 'missile'
            for agent,info in self.data[i].items():
                fname=type+'_'+str(info[0])+'_'+str(info[1])
                data=info[2]
                tool.write_csv(fname,data)
    def save(self,episode):
        all_agent_list=self.get_all_agent_list()
        for agent in all_agent_list:
            agent.save(episode)



if __name__=="__main__":
    opt=Opt()
    env=Env(opt)
    print(env.__dict__)