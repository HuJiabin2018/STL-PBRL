import metaworld
import numpy as np
import time

# 创建一个benchmark实例，比如MT10 for multi-task learning
mt1 = metaworld.MT1('window-open-v2')  # 你可以更换为其他任务
env = mt1.train_classes['window-open-v2']()  # 实例化环境
task = mt1.train_tasks[np.random.randint(len(mt1.train_tasks))]
env.set_task(task)  # 设置任务


obs = env.reset()  # 重置环境，获取初始观察
done = False

while not done:
    action = env.action_space.sample()  # 随机选择一个动作
    obs, reward, done, info = env.step(action)  # 执行动作
    time.sleep(0.2)
    env.render()  # 可视化当前状态
    if done:
    	obs = env.reset()  # 重置环境，获取初始观察

