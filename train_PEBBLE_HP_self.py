#!/usr/bin/env python3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math
import os
import sys
import time
import pickle as pkl
import tqdm

import matplotlib.pyplot as plt

from logger import Logger
from replay_buffer import ReplayBuffer
from reward_model_HP_self import RewardModel, gen_net
from collections import deque
from queue import Empty

import utils
import hydra

from mujoco_py import GlfwContext

# HumanPreferences
import multiprocessing as mp
from pref_interface import PrefInterface
import logging

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# 运行偏好交互，很简单的一个本文件的调用函数
def _run_pref_interface(pref_interface: PrefInterface,
                        seg_pipe: mp.Queue,
                        pref_pipe: mp.Queue,
                        kill_processes: mp.Value,
                        log_level: int = logging.INFO):
    """
    Basically a large lambda function for calling pref_interface.run(); meant to be used as the target of a
    multiprocessing Process.

    :param pref_interface: The PrefInterface object you want to run
    :param seg_pipe: A multiprocessing Queue in which the env will add new segments for the PrefInterface to pair and
                     request preferences for
    :param pref_pipe: A multiprocessing Queue for the PrefInterface to add preferences once collected, which will make
                      them accessible to the PrefDB in which they are stored and used for reward predictor training
    :param remaining_pairs: A multiprocessing Value that the PrefInterface can use to keep track of the remaining pairs
                            of segments it has to get preferences for, so that information is accessible externally
    :param kill_processes: A multiprocessing Value that will be set to 1 if we want to terminate running processes
                           (specifically, it will trigger pref_interface.run() to return so we can easily join
                           the process)

    基本上是一个大型lambda函数，用于调用pref_interface.run();用作多进程的目标。
    :param pref_interface:要运行的PrefInterface对象
    :param seg_pipe:一个多处理队列，env将在其中为PrefInterface添加新的段以配对和请求偏好
    :param pref_pipe:一个多处理队列，供PrefInterface在收集后添加偏好，这将使它们能够被PrefDB访问，其中存储它们并用于奖励预测器训练
    :param remaining_pairs:一个多处理值，PrefInterface可以使用它来跟踪它必须获得偏好的剩余段对，以便信息可以从外部访问  这个没懂
    :param kill_processes:一个multiprocessing值，如果我们想要终止正在运行的进程，它将被设置为1(具体来说，它将触发pref_interface.run() return，以便我们可以轻松地加入进程)
    """

    pref_interface.run_WithoutSelect(seg_pipe=seg_pipe,
                                    pref_pipe=pref_pipe,
                                    kill_processes=kill_processes,
                                    log_level=log_level)

# 训练奖励预测器
def _train_reward_model(obs_shape,
                        act_shape,
                        cfg,
                        step_mp,
                        Reward_Predict,
                        traj,
                        isStartTrain,
                        total_feedback,
                        seg_pipe,
                        pref_pipe,
                        selfLearningSteps,
                        isSelfLearning
                        ):

    # instantiating the reward model
    reward_model = RewardModel(
        obs_shape,
        act_shape,
        ensemble_size=cfg.ensemble_size, # reward model ensemble for determine the sample queries
        size_segment=cfg.segment,
        activation=cfg.activation,
        lr=cfg.reward_lr,
        mb_size=cfg.reward_batch,
        large_batch=cfg.large_batch,
        label_margin=cfg.label_margin,
        # B-Pref
        teacher_beta=cfg.teacher_beta, # when beta->inf teacher is rational; beta = 0 random choice
        teacher_gamma=cfg.teacher_gamma, # modal myopic behavior
        teacher_eps_mistake=cfg.teacher_eps_mistake,
        teacher_eps_skip=cfg.teacher_eps_skip,
        teacher_eps_equal=cfg.teacher_eps_equal,
        # HumanPerferences
        isSynthetic=cfg.synthetic_prefs
    )

    isFirst = True
    labeled_feedback = 0
    total_acc = 0
    last_step = 0
    reward_update = 0

    total_feedback_self = 0
    labeled_feedback_self = 0
    
    if cfg.synthetic_prefs:
        while True:
            while not traj.empty():
                temp_traj = traj.get()
                reward_model.add_traj(temp_traj)
            
            if isStartTrain.value and total_feedback.value < cfg.max_feedback and step_mp.value % 5000 == 0:
                # get feedbacks
                labeled_queries, noisy_queries = 0, 0
                if isFirst:
                    labeled_queries = reward_model.uniform_sampling()
                else:
                    if cfg.feed_type == 0:
                        labeled_queries = reward_model.uniform_sampling()
                    elif cfg.feed_type == 1:
                        labeled_queries = reward_model.disagreement_sampling()
                    elif cfg.feed_type == 2:
                        labeled_queries = reward_model.entropy_sampling()
                    elif cfg.feed_type == 3:
                        labeled_queries = reward_model.kcenter_sampling()
                    elif cfg.feed_type == 4:
                        labeled_queries = reward_model.kcenter_disagree_sampling()
                    elif cfg.feed_type == 5:
                        labeled_queries = reward_model.kcenter_entropy_sampling()
                    else:
                        raise NotImplementedError
                
                total_feedback.value += reward_model.mb_size
                labeled_feedback += labeled_queries

                if labeled_feedback > 0 and step_mp.value % 5000 == 0:
                    # update reward
                    for epoch in range(cfg.reward_update):
                        if cfg.label_margin > 0 or cfg.teacher_eps_equal > 0:
                            train_acc = reward_model.train_soft_reward()
                        else:
                            train_acc = reward_model.train_reward()
                        total_acc = np.mean(train_acc)

                        if total_acc > 0.97:
                            break

                    print("Reward function is updated!! ACC: " + str(total_acc))
                    Reward_Predict.put(reward_model.get_RM())

            time.sleep(0.2)
    else:
        while True:
            while traj.qsize() >= 1:
                temp_traj = traj.get()
                reward_model.add_traj(temp_traj)
            time.sleep(0.2)
            if step_mp.value % selfLearningSteps == 0 and isSelfLearning and reward_model.isStartSelfLearning:
                time.sleep(0.5)
                print("Self-learning")
                if isFirst:
                    # if it is first time to get feedback, need to use random sampling
                    labeled_queries = reward_model.uniform_sampling(isSelf=isSelfLearning)
                else:
                    if cfg.feed_type == 0:
                        labeled_queries = reward_model.uniform_sampling(isSelf=isSelfLearning)
                    elif cfg.feed_type == 1:
                        labeled_queries = reward_model.disagreement_sampling(isSelf=isSelfLearning)
                    elif cfg.feed_type == 2:
                        labeled_queries = reward_model.entropy_sampling(isSelf=isSelfLearning)
                    elif cfg.feed_type == 3:
                        labeled_queries = reward_model.kcenter_sampling(isSelf=isSelfLearning)
                    elif cfg.feed_type == 4:
                        labeled_queries = reward_model.kcenter_disagree_sampling(isSelf=isSelfLearning)
                    elif cfg.feed_type == 5:
                        labeled_queries = reward_model.kcenter_entropy_sampling(isSelf=isSelfLearning)
                    else:
                        raise NotImplementedError
                total_feedback_self += reward_model.mb_size
                labeled_feedback_self += labeled_queries
                if labeled_feedback_self > 0:
                    # update reward
                    for epoch in range(cfg.reward_update):
                        if cfg.label_margin > 0 or cfg.teacher_eps_equal > 0:
                            train_acc = reward_model.train_soft_reward_self()
                        else:
                            train_acc = reward_model.train_reward_self()
                        total_acc = np.mean(train_acc)

                        if total_acc > 0.97:
                            break

                print("Reward function is updated through self learning!! ACC: " + str(total_acc))

            if isStartTrain.value and labeled_feedback < cfg.max_feedback - reward_model.mb_size and seg_pipe.qsize() < 20:
                # get segments pair from reward model
                labeled_queries, noisy_queries = 0, 0
                if isFirst:
                    sa_t_1, sa_t_2, video_1, video_2, r_t_1, r_t_2 = reward_model.uniform_sampling_getseg()
                else:
                    if cfg.feed_type == 0:
                        sa_t_1, sa_t_2, video_1, video_2, r_t_1, r_t_2 = reward_model.uniform_sampling_getseg()
                    elif cfg.feed_type == 1:
                        sa_t_1, sa_t_2, video_1, video_2, r_t_1, r_t_2 = reward_model.disagreement_sampling_getseg()
                    elif cfg.feed_type == 2:
                        sa_t_1, sa_t_2, video_1, video_2 = reward_model.entropy_sampling_getseg()
                    elif cfg.feed_type == 3:
                        sa_t_1, sa_t_2, video_1, video_2 = reward_model.kcenter_sampling_getseg()
                    elif cfg.feed_type == 4:
                        sa_t_1, sa_t_2, video_1, video_2 = reward_model.kcenter_disagree_sampling_getseg()
                    elif cfg.feed_type == 5:
                        sa_t_1, sa_t_2, video_1, video_2 = reward_model.kcenter_entropy_sampling_getseg()
                    else:
                        raise NotImplementedError
                    
                for i in range(reward_model.mb_size):
                    segment = {
                        'sa_t_1': sa_t_1[i],
                        'video_1': video_1[i],
                        'r_t_1': r_t_1[i],
                        'sa_t_2': sa_t_2[i],
                        'video_2': video_2[i],
                        'r_t_2': r_t_2[i]
                    }
                    seg_pipe.put(segment)
            
            while pref_pipe.qsize() >= 1:
                pref_pipe_temp = pref_pipe.get()
                reward_model.put_queries_HP(pref_pipe_temp)
                labeled_feedback += 1
                total_feedback.value += 1
            

            if labeled_feedback > 10 and step_mp.value % cfg.num_interact == 0 and last_step != step_mp.value:
                print("Teacher-learning")
                last_step = step_mp.value
                time.sleep(0.5)
                # update reward
                reward_update += 1
                for epoch in range(cfg.reward_update):
                    if cfg.label_margin > 0 or cfg.teacher_eps_equal > 0:
                        train_acc = reward_model.train_soft_reward()
                    else:
                        train_acc = reward_model.train_reward()
                    
                    total_acc = np.mean(train_acc)

                    if total_acc > 0.97:
                        break

                print("Reward function is updated!! ACC: " + str(total_acc))
                if Reward_Predict.qsize() == 2:
                    Reward_Predict.get()
                Reward_Predict.put(reward_model.get_RM())

class Workspace(object):
    def __init__(self, cfg):
        self.work_dir = os.getcwd()
        print(f'workspace: {self.work_dir}')

        self.cfg = cfg
        self.logger = Logger(
            self.work_dir,
            save_tb=cfg.log_save_tb,
            log_frequency=cfg.log_frequency,
            agent=cfg.agent.name
        )

        utils.set_seed_everywhere(cfg.seed)
        cfg.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(cfg.device)
        self.log_success = False
        self.self_learning = True # Whether choose self_learning or not

        # make env
        if 'metaworld' in cfg.env:
            self.env = utils.make_metaworld_env(cfg)
            self.log_success = True
            self.isMeta = True
            GlfwContext(offscreen=True)  # 无头渲染，不需要显示窗口
        else:
            self.env = utils.make_env(cfg)
            self.isMeta = False

        cfg.agent.params.obs_dim = self.env.observation_space.shape[0]
        cfg.agent.params.action_dim = self.env.action_space.shape[0]
        cfg.agent.params.action_range = [
            float(self.env.action_space.low.min()),
            float(self.env.action_space.high.max())
        ]
        
        # Save a bunch of init parameters as wrapper properties 保存一些初始化参数作为包装器属性
        self.synthetic_prefs = cfg.synthetic_prefs  # 是否采用合成偏好，否则采用人类偏好GUI
        self.mp_context = cfg.mp_context  # 进程的上下文，应该影响不大
        self.train_reward = cfg.train_reward  # 是否训练奖励预测器
        self.log_dir = self.work_dir  # 日志地址
        self.max_steps_episode = cfg.num_train_steps
        self.current_episode_steps = 0

        # Setting counter and status variables to initial values 将计数器和状态变量设置为初始值
        self.collecting_segments = True  # 收集段使能？
        
        # for saving trajectories
        self.input_traj = []
        self.input_traj_rew = []
        self.input_frames = []
        self.ds = self.env.observation_space.shape[0]
        self.da = self.env.action_space.shape[0]
        self.de = cfg.ensemble_size

        # Create Queues and Values to handle multiprocessing communication
        # 创建Queues和Values来处理多进程通信
        # TODO figure out how to make the mechanics of this work with larger Queues, so we don't drop segments on the
        # TODO ground due to timing issues
        # Create placeholder parameters for things that we'll initialize later
        self.reward_training_proc = None  # 这应该是个进程占位符
        self.input_traj_mp = mp.get_context(self.mp_context).Queue()  # From main process to reward model total trajectory
        self.reward_predictor_trans = mp.get_context(self.mp_context).Queue(maxsize=2) # From reward model to main process
        self.isStartTrain = mp.get_context(self.mp_context).Value('i', 0)

        self.agent = hydra.utils.instantiate(cfg.agent)
        
        self.replay_buffer = ReplayBuffer(
            self.env.observation_space.shape,
            self.env.action_space.shape,
            int(cfg.replay_buffer_capacity),
            self.device
        )
        meta_file = os.path.join(self.work_dir, 'metadata.pkl')
        pkl.dump({'cfg': self.cfg}, open(meta_file, "wb"))

        self.ensemble = []
        self.construct_ensemble()

        # for logging
        self.total_feedback_mp = mp.get_context(self.mp_context).Value('i', 0)
        self.labeled_feedback_mp = mp.get_context(self.mp_context).Value('i', 0)
        self.step_mp = mp.get_context(self.mp_context).Value('i', 0)
        self.step = 0
        self.total_feedback = 0
        self.labeled_feedback = 0

        # for self learning label
        self.self_learning_steps = 1000

        # HumanPerferences
        self.seg_pipe = mp.get_context(self.mp_context).Queue(maxsize=30)
        self.pref_pipe = mp.get_context(self.mp_context).Queue()
        self.kill_pref_interface_flag = mp.get_context(self.mp_context).Value('i', 0)

        # If we want to save preferences and/or train a reward model, we need to start a reward predictor training
        # process (which also handles creating a PrefDB in which preferences are stored/saved)
        # 如果我们想保存偏好和 / 或训练奖励模型，我们需要启动奖励预测器训练过程(该过程还处理创建存储 / 保存偏好的PrefDB)。
        if self.train_reward or self.collect_prefs:
            self._start_reward_predictor_training()
        
        # 这里初始化交互环境接口
        self.preference_interface = PrefInterface(synthetic_prefs=self.cfg.synthetic_prefs,
                                                  max_segs=self.cfg.max_pref_interface_segs,
                                                  log_dir=self.work_dir,
                                                  playback_speed=self.cfg.playback_speed,
                                                  channels=self.cfg.channels,
                                                  zoom=self.cfg.zoom_ratio)
        
        self.collect_prefs = cfg.collect_prefs  # 是否采集偏好

        self.pref_interface_proc = None  # 这应该是个进程占位符

        # If we want to collect preferences, we need to start a PrefInterface-running process
        # 如果我们想要收集偏好，我们需要启动一个运行PrefInterface-running的进程
        if self.collect_prefs:
            self._start_pref_interface()
    
    def construct_ensemble(self):
        for i in range(self.de):
            model = nn.Sequential(*gen_net(in_size=self.ds + self.da, out_size=1, H=256, n_layers=3,
                                           activation=self.cfg.activation)).float().to(device)
            self.ensemble.append(model)
    def _start_pref_interface(self):
        # 所以mp_context应该是要放在一个进程池里？我不太懂进程调度，这是个交互的进程
        self.pref_interface_proc = mp.get_context(self.mp_context).Process(target=_run_pref_interface, daemon=True,
                                                                           args=(self.preference_interface,
                                                                                 self.seg_pipe,
                                                                                 self.pref_pipe,
                                                                                 self.kill_pref_interface_flag,
                                                                                 logging.DEBUG))
        self.pref_interface_proc.start()

    def _start_reward_predictor_training(self):
        # 奖励训练进程
        self.reward_training_proc = mp.get_context('spawn').Process(target=_train_reward_model, daemon=True,
                                                                    args=(self.env.observation_space.shape[0],
                                                                            self.env.action_space.shape[0],
                                                                            self.cfg,
                                                                            self.step_mp,
                                                                            self.reward_predictor_trans,
                                                                            self.input_traj_mp,
                                                                            self.isStartTrain,
                                                                            self.total_feedback_mp,
                                                                            self.seg_pipe,
                                                                            self.pref_pipe,
                                                                            self.self_learning_steps,
                                                                            self.self_learning))
        self.reward_training_proc.start()
    def evaluate(self):
        average_episode_reward = 0
        average_true_episode_reward = 0
        if self.log_success:
            success_rate = 0

        for episode in range(self.cfg.num_eval_episodes):
            obs = self.env.reset()
            self.agent.reset()
            done = False
            episode_reward = 0
            true_episode_reward = 0
            if self.log_success:
                episode_success = 0

            while not done:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                obs, reward, done, extra = self.env.step(action)
                if self.isMeta:
                    reward = reward
                else:
                    reward = reward[0]

                episode_reward += reward
                true_episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra['success'])

            average_episode_reward += episode_reward
            average_true_episode_reward += true_episode_reward
            if self.log_success:
                success_rate += episode_success

        average_episode_reward /= self.cfg.num_eval_episodes
        average_true_episode_reward /= self.cfg.num_eval_episodes
        if self.log_success:
            success_rate /= self.cfg.num_eval_episodes
            success_rate *= 100.0

        self.logger.log('eval/episode_reward', average_episode_reward, self.step)
        self.logger.log('eval/true_episode_reward', average_true_episode_reward, self.step)

        if self.log_success:
            self.logger.log('eval/success_rate', success_rate, self.step)
            self.logger.log('eval/true_episode_success', success_rate, self.step)
        self.logger.dump(self.step)

    def _get_RM_ensemble(self):
        if not self.reward_predictor_trans.empty():
            temp = self.reward_predictor_trans.get()
            for member in range(self.de):
                self.ensemble[member].load_state_dict({k: v.to("cuda") for k, v in temp[member].items()})

    def r_hat_member(self, x, member=-1):
        # the network parameterizes r hat in eqn 1 from the paper
        return self.ensemble[member](torch.from_numpy(x).float().to(device))

    def r_hat(self, x):
        # they say they average the rewards from each member of the ensemble,
        # but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        # I also don't understand it :(
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)

        return np.mean(r_hats)
    
    def r_hat_batch(self, x):
        # they say they average the rewards from each member of the ensemble,
        # but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)

        return np.mean(r_hats, axis=0)
    def run(self):
        episode, episode_reward, done = 0, 0, True
        if self.log_success:
            episode_success = 0
        true_episode_reward = 0

        # store train returns of recent 10 episodes
        avg_train_true_return = deque([], maxlen=10)
        start_time = time.time()
        fixed_start_time = time.time()

        interact_count = 0
        self.step = self.step_mp.value
        while self.step < self.cfg.num_train_steps:
            self.step = self.step_mp.value
            if done:
                if self.step > 0:
                    current_time = time.time()
                    self.logger.log('train/duration', current_time - start_time, self.step)
                    self.logger.log('train/total_duration', current_time - fixed_start_time, self.step)
                    start_time = time.time()
                    self.logger.dump(self.step, save=(self.step > self.cfg.num_seed_steps))
                    if self.log_success:
                        traj_temp = [self.input_traj[-1], self.input_traj_rew[-1], self.input_frames, episode_success]
                    else:
                        traj_temp = [self.input_traj[-1], self.input_traj_rew[-1], self.input_frames]
                    self.input_traj_mp.put(traj_temp)
                    if self.step % 10000 == 0:
                        self._get_RM_ensemble()
                    
                # evaluate agent periodically
                if self.step > 0 and self.step % self.cfg.eval_frequency == 0:
                    self.logger.log('eval/episode', episode, self.step)
                    self.evaluate()

                self.logger.log('train/episode_reward', episode_reward, self.step)
                self.logger.log('train/true_episode_reward', true_episode_reward, self.step)
                self.logger.log('train/total_feedback', self.total_feedback_mp.value, self.step)
                self.logger.log('train/labeled_feedback', self.total_feedback_mp.value, self.step)

                if self.log_success:
                    self.logger.log('train/episode_success', episode_success, self.step)
                    self.logger.log('train/true_episode_success', episode_success, self.step)

                obs = self.env.reset()
                self.agent.reset()
                done = False
                episode_reward = 0
                avg_train_true_return.append(true_episode_reward)
                true_episode_reward = 0
                if self.log_success:
                    episode_success = 0
                episode_step = 0
                episode += 1
                self.input_traj = []
                self.input_traj_rew = []
                self.input_frames = []

                self.logger.log('train/episode', episode, self.step)

            # sample action for data collection
            if self.step < self.cfg.num_seed_steps:
                action = self.env.action_space.sample()
            else:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=True)

            # run training update
            if self.step == (self.cfg.num_seed_steps + self.cfg.num_unsup_steps):
                # first learn reward
                self.isStartTrain.value = 1

                # relabel buffer
                self.replay_buffer.relabel_with_predictor(self.r_hat_batch)

                # reset Q due to unsupervised exploration
                self.agent.reset_critic()

                # update agent
                self.agent.update_after_reset(
                    self.replay_buffer, self.logger, self.step,
                    gradient_update=self.cfg.reset_update,
                    policy_update=True
                )

                # reset interact_count
                interact_count = 0

            elif self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps:
                # update reward function
                if self.total_feedback < self.cfg.max_feedback:
                    if interact_count == self.cfg.num_interact:
                        print('relabel buffer')
                        self.replay_buffer.relabel_with_predictor(self.r_hat_batch)
                        interact_count = 0

                self.agent.update(self.replay_buffer, self.logger, self.step, gradient_update=1)

            # unsupervised exploration
            elif self.step > self.cfg.num_seed_steps:
                self.agent.update_state_ent(self.replay_buffer, self.logger, self.step, gradient_update=1,
                                            K=self.cfg.topK)

            next_obs, reward, done, extra = self.env.step(action)
            sa_t = np.concatenate([obs, action], axis=-1)
            flat_input = sa_t.reshape(1, self.da + self.ds)
            if self.isMeta:
                r_t = reward
                frame = self.env.sim.render(320, 240, camera_name='corner2', depth=False)
            else:
                r_t = reward[0]
                frame = self.env.physics.render(480, 480, camera_id=0)

            r_t = np.array(r_t)
            flat_target = r_t.reshape(1, 1)
            init_data = len(self.input_traj) == 0
            if init_data:
                self.input_traj.append(flat_input)
                self.input_traj_rew.append(flat_target)
                self.input_frames.append(frame)
            else:
                self.input_traj[-1] = np.concatenate([self.input_traj[-1], flat_input])
                self.input_traj_rew[-1] = np.concatenate([self.input_traj_rew[-1], flat_target])
                self.input_frames.append(frame)
            
            reward_hat = self.r_hat(np.concatenate([obs, action], axis=-1))

            # allow infinite bootstrap
            done = float(done)
            done_no_max = 0 if episode_step + 1 == self.env._max_episode_steps else done
            episode_reward += reward_hat
            if self.isMeta:
                true_episode_reward += reward
            else:
                true_episode_reward += reward[0]

            if self.log_success:
                episode_success = max(episode_success, extra['success'])

            self.replay_buffer.add(obs, action, reward_hat, next_obs, done, done_no_max)

            obs = next_obs
            episode_step += 1
            self.step_mp.value += 1
            interact_count += 1

        self.agent.save(self.work_dir, self.step)
        # self.reward_model.save(self.work_dir, self.step)


@hydra.main(config_path='config/train_PEBBLE_HP_self.yaml', strict=True)
def main(cfg):
    workspace = Workspace(cfg)
    workspace.run()


if __name__ == '__main__':
    main()
