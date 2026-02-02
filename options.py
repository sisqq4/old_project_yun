import torch   

class Opt:
    frame=5
    g=9.8

    plane_agent=True#为True时，飞机需要学习
    missile_agent=False#为True时，导弹需要学习

    missile_train_mod=0# 0:自动制导 1:一般制导 2:比例导引

    memory_size=400000#40000
    memory_warmup_size=2000#2000
    learn_freq=5#50
    batch_size=64#512
    learning_rate=0.001
    gamma=0.99
    max_episode=40000
    save_freq=1000
    max_step=300

    plane_state_size=26
    plane_action_size=11
    missile_state_size=13
    missile_action_size=25 if missile_train_mod==0 else 16


    boundary=[[-100000,100000],[-100000,100000],[0,40000]]
    explode_range=190#爆炸范围 m

    start_position=[[-5000,0,10000],[5000,0,10000]]#两个阵营的起始位置
    position_range=[0,0,0]#起始位置随机范围
    start_angle=[[0,0,0],[0,0,180]]
    angle_range=[0,0,0]

    plane_speed=0.150#m/s
    missile_speed=2000#m/s
    plane_speed_range=[50,400]#m/s

    k1=1
    k2=1

    plane_count=1
    missile_count=1#每架飞机的导弹数

    device_index=str(0)
    device = torch.device("cuda:"+device_index if torch.cuda.is_available() else "cpu")
    save_dir="data/"+device_index
