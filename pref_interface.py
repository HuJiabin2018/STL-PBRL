#!/usr/bin/env python

"""
A simple CLI-based interface for querying the user about segment preferences.
"""

import queue
import time
import multiprocessing as mp
from random import shuffle
import sys
from select import select
import numpy as np
import math
from utils import VideoRenderer
import logging
from functools import partial
import csv

def handler(signum, frame):
    print("Got no response, replaying segment video")
    # 没有回应，正在重播片段视频
    raise IOError("No response!")

def fake_log(message, message_level, log_level, log_name):
    if message_level >= log_level:
        level_name = logging.getLevelName(log_level)
        print(f"{level_name} - {log_name} - {message}")

class PrefInterface:

    def __init__(self, synthetic_prefs, max_segs, log_dir, zoom=4, channels=3,
                 min_segments_to_test=10, n_pause_frames=4, playback_speed=1,
                 user_response_timeout=3):
        if not synthetic_prefs:  # 是否合成偏好，如果合成偏好，生成观察窗口
            self.vid_q = mp.get_context('spawn').Queue()
            self.renderer = VideoRenderer(vid_queue=self.vid_q,
                                          mode=VideoRenderer.play_through_mode,
                                          zoom=zoom,
                                          playback_speed=playback_speed,
                                          channels=channels)
        else:
            self.renderer = None
        self.min_segments_to_test = min_segments_to_test  # 最少多少个段才开始询问偏好
        self.synthetic_prefs = synthetic_prefs  # 是否合成偏好
        self.zoom = zoom   # 窗口放大倍数
        self.seg_idx = 0  # 段的索引
        self.segments = []  # 这里存放管道获得的所有的段
        self.channels = channels  # 通道数，这里是指RGB三通道
        self.max_segs = max_segs  # 最大存多少个段
        self.tested_pairs = set()  # 测试对
        self.num_segs = 0
        self.len_segs = 0
        self.zp_buffer_index=0
        self.n_pause_frames = n_pause_frames  # 暂停帧？
        self.user_response_timeout = user_response_timeout  # 用户反馈时间么？
        self.num_select_segs = int(math.factorial(max_segs) / (math.factorial(2) * math.factorial(max_segs - 2)))
        self.zp_shuffle_buffer = -1*np.ones((self.num_select_segs,2), dtype=np.int)
        self.zp_constant_buffer = -1*np.ones((self.num_select_segs,2), dtype=np.int)

        # easy_tf_log.set_dir(log_dir)
    def stop_renderer(self):  # 停止可视化窗口
        if self.renderer:
            self.renderer.stop()

    def run(self, seg_pipe, pref_pipe, kill_processes, log_level):
        log_name = 'pref_interface.run'
        pref_interface_fake_log = partial(fake_log, log_name=log_name, log_level=log_level)
        self.recv_segments(seg_pipe)
        while len(self.segments) < self.min_segments_to_test:  # 如果段的数量不足，就先不开始
            if kill_processes.value == 1:  # 是否终止进程
                pref_interface_fake_log(
                    "Pref interface got kill signal before collecting enough segments, exiting",
                    logging.INFO)
                return
            pref_interface_fake_log(f"Pref interface only has {len(self.segments)} segments, waiting for {self.min_segments_to_test}, sleeping", logging.DEBUG)
            # This sleep time is load bearing, because if you sleep for too long you'll drop more segments on the ground due to
            # not re-querying the segment pipe
            time.sleep(0.05)  # 等待，这个延迟倒是无所谓
            self.recv_segments(seg_pipe)

        # segments_index = list(range(self.len_segs))
        # num_select_segs = int(math.factorial(self.len_segs) / (math.factorial(2) * math.factorial(self.len_segs - 2)))
        # select_dual = []
        # for i in range(self.len_segs):
        #     for j in range(i + 1, self.len_segs):
        #         select_dual.append([segments_index[i], segments_index[j]])
        # self.zp_shuffle_buffer=np.array(select_dual)

        pref_interface_fake_log(f"Preference interface has at least {self.min_segments_to_test} segments, starting to test", logging.INFO)
        pref = None
        last_s1 = None
        last_s2 = None
        last_pref = None
        put_num = 0

        while True and kill_processes.value == 0:
            if kill_processes.value == 1:   # 是否终止进程
                pref_interface_fake_log("Pref interface got kill signal, exiting", logging.INFO)
                return

            # seg_pair = self.sample_seg_pair()  # 这里还是要好好思考一下如何抽样，旧段会被新的替代掉
            seg_pair = self.zp_sample_seg_pair()  # zp改进抽样，抽过的不会被反复再抽
            s1, s2 = seg_pair  # 返回随机选择的段，可能是已经比较过的了

            if pref=='R':
                s1 = last_s1
                s2 = last_s2
            # 所以这里我觉得就不应该这种选择方式其实，容易犯错的，人可能会犯错，至少你是Cnn的这种取样方式，就是组合数抽样，把所有都比较一遍
            # hash这个也是id，但是长度很长，不是索引ID
            pref_interface_fake_log(f"Querying preference for segments {s1.hash} and {s2.hash}", logging.DEBUG)

            if not self.synthetic_prefs:
                pref = self.ask_user(s1, s2, log_func=pref_interface_fake_log)  # 询问偏好
            else:
                # No need we use B-pref to estimate synthetic preferences
                if sum(s1.rewards) > sum(s2.rewards):  # 这里是合成奖励，就是底层奖励的和来对比
                    pref = (1.0, 0.0)
                elif sum(s1.rewards) < sum(s2.rewards):
                    pref = (0.0, 1.0)
                else:
                    pref = (0.5, 0.5)

                time.sleep(0.25)   # 这里的时间挺久的

            if pref=='R':
                last_pref = None
                continue

            if last_pref is not None:
                pref_pipe.put((last_s1.obs, last_s2.obs, last_pref))  # 如果得到偏好了，就把这个段发送出去(并没有在比较的这个段集合里删除)
                put_num += 1
                print("Put preference num: ", put_num)
            last_s1 = s1
            last_s2 = s2
            last_pref = pref

            # if pref is not None:
            #     # We don't need the rewards from this point on, so just send
            #     # the frames
            #     pref_pipe.put((s1.obs, s2.obs, pref))  # 如果得到偏好了，就把这个段发送出去(并没有在比较的这个段集合里删除)

            # If pref is None, the user answered "incomparable" for the segment
            # pair. The pair has been marked as tested; we just drop it.

            self.recv_segments(seg_pipe)  # 一直有接收新的段，平台是每次你给了偏好，才会接受新的段，因为前面self.ask_user是个while循环，而且一次接收的数量大于1

    def run_WithoutSelect(self, seg_pipe, pref_pipe, kill_processes, log_level):
        log_name = 'pref_interface.run_WithoutSelect'
        pref_interface_fake_log = partial(fake_log, log_name=log_name, log_level=log_level)
        while True: 
            if not seg_pipe.empty():
                pref_interface_fake_log(f"Preference interface has received segments, starting to test", logging.INFO)
                break
        
        pref = None
        last_s1 = None
        last_s2 = None
        last_pref = None
        put_num = 0
        max_wait_seconds = 0.5

        success_pair = 0

        # Open or create the CSV file in write mode
        with open('preference_log.csv', 'w', newline='') as csvfile:
            fieldnames = ['success_pair', 'put_num', 'success_rate','sum_r1', 'sum_r2', 'diff', 'isSuccess']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()  # Write the header
            while True and kill_processes.value == 0:
                if pref!='R':
                    print(seg_pipe.qsize())
                    segment = seg_pipe.get(block=True, timeout=max_wait_seconds)
                    s1 = segment['video_1']
                    s2 = segment['video_2']
                    s1_sa = segment['sa_t_1']
                    s2_sa = segment['sa_t_2']
                    s1_r = segment['r_t_1']
                    s2_r = segment['r_t_2']

                if kill_processes.value == 1:   # 是否终止进程
                    pref_interface_fake_log("Pref interface got kill signal, exiting", logging.INFO)
                    return
                
                pref_interface_fake_log(f"Querying preference for segments", logging.DEBUG)

                if not self.synthetic_prefs:
                    pref = self.ask_user(s1, s2, log_func = pref_interface_fake_log)  # Ask for preferences
                    if sum(s1_r) > sum(s2_r):
                        pref_synthetic = 0
                    elif sum(s1_r) < sum(s2_r):
                        pref_synthetic = 1
                    else:
                        pref_synthetic = None
                else:
                # No need, we use B-pref to estimate synthetic preferences
                    if sum(s1_r) > sum(s2_r):
                        pref = 0
                    elif sum(s1_r) < sum(s2_r):
                        pref = 1
                    else:
                        pref = None

                    time.sleep(5)   # 这里的时间挺久的

                if pref == 'R':
                    last_pref = None
                    continue

                if last_pref is not None:
                    pref_pipe.put([last_s1, last_s2, last_pref])
                    put_num += 1
                    print("Put preference num: ", put_num, "this segment preference is ", last_pref, "the synthetic preference is ", pref_synthetic)
                    if pref == pref_synthetic:
                        success_pair += 1

                    print("Current success pair: ", success_pair, "total pair: ", put_num, "Current success rate: ", success_pair/put_num*100, "%")
                    # Calculate the current success rate
                    success_rate = (success_pair / put_num) * 100 if put_num != 0 else 0

                    # Write the data to the CSV file
                    writer.writerow({'success_pair': success_pair, 'put_num': put_num, 'success_rate': success_rate, 'sum_r1': sum(s1_r), 'sum_r2': sum(s2_r), 'diff': sum(s1_r) - sum(s2_r), 'isSuccess': pref == pref_synthetic})
                last_s1 = s1_sa
                last_s2 = s2_sa
                last_pref = pref

    def recv_segments(self, seg_pipe):
        """
        Receive segments from `seg_pipe` into circular buffer `segments`.
        将段从seg_pipe接收到循环缓冲区“segments”中
        """
        max_wait_seconds = 0.5
        start_time = time.time()
        n_recvd = 0
        while time.time() - start_time < max_wait_seconds:  # 这里还要等待一层，用来收集段
            try:
                segment = seg_pipe.get(block=True, timeout=max_wait_seconds)
            except queue.Empty:
                return

            if len(self.segments) < self.max_segs:
                self.segments.append(segment)
                self.seg_idx = self.seg_idx + 1
                if self.seg_idx >1:
                    for i in range(self.seg_idx-1):
                        self.zp_shuffle_buffer[self.zp_buffer_index][0] = self.seg_idx-1
                        self.zp_shuffle_buffer[self.zp_buffer_index][1] = i

                        self.zp_constant_buffer[self.zp_buffer_index][0] = self.seg_idx-1
                        self.zp_constant_buffer[self.zp_buffer_index][1] = i
                        self.zp_buffer_index +=1
                    # print(self.zp_shuffle_buffer)

                if self.seg_idx == self.max_segs:
                    self.seg_idx = 0

            else:
                self.segments[self.seg_idx] = segment  # 这里是如果大于最大值，就覆盖之前的
                new_index1, new_index2 = np.where(self.zp_constant_buffer == self.seg_idx)
                for i in range(len(new_index1)):
                    self.zp_shuffle_buffer[new_index1[i]][new_index2[i]] = self.zp_constant_buffer[new_index1[i]][new_index2[i]]
                self.seg_idx = (self.seg_idx + 1) % self.max_segs  # 这里一直在循环覆盖之前的索引

            n_recvd += 1
        print('segment_idx', self.seg_idx)
        print('n_segments_rcvd', n_recvd)
        print('n_segments', len(self.segments))

    def sample_seg_pair(self):  # 比较段对的采样
        """
        Sample a random pair of segments (which may already have been tested).
        随机抽取一对段（可能已经过测试）
        """
        segment_idxs = list(range(len(self.segments)))
        shuffle(segment_idxs)  # 这是洗牌算法，现在洗的是ID
        ind1, ind2 = segment_idxs[:2]  # 选择ID
        return self.segments[ind1], self.segments[ind2]

    def zp_sample_seg_pair(self):  # 比较段对的采样
        """
        Sample a random pair of segments (which may already have been tested).
        随机抽取一对段（可能已经过测试）
        """
        segment_idxs = list(range(self.num_select_segs))
        shuffle(segment_idxs)  # 这是洗牌算法，现在洗的是ID
        for i in range(self.num_select_segs):
            if self.zp_shuffle_buffer[segment_idxs[i]][0] != -1:
                select_segments = list(self.zp_shuffle_buffer[segment_idxs[i]])
                self.zp_shuffle_buffer[segment_idxs[i]][0] = -1
                break
        return self.segments[select_segments[0]], self.segments[select_segments[1]]


    def ask_user(self, s1, s2, log_func):  # 询问用户偏好
        vid = []
        seg_len = len(s1)
        frame_shape = s1[0][:, :, -1].shape
        log_func(f"Creating user-facing video of length {seg_len}", logging.DEBUG)
        for t in range(seg_len):
            border = np.zeros((frame_shape[0], 10, self.channels), dtype=np.uint8)  # 这里是横向两个图之间加间隔
            # -1 => show only the most recent frame of the 4-frame stack
            frame = np.hstack((s1[t][:, :, -self.channels:],
                               border,
                               s2[t][:, :, -self.channels:]))
            down_border = np.zeros((30, frame.shape[1], self.channels), dtype=np.uint8)  # 这里是上下加间隔
            frame1 = np.vstack((down_border, frame, down_border))
            vid.append(frame1)
        for _ in range(self.n_pause_frames):
            vid.append(np.copy(vid[-1]))
        print(f"Choose between segments (L) and (R). (E) for equal. Video length: {len(vid)}: ")
        while True:
            choice = self.renderer.render(vid)
            choice = choice.upper()
            # if keyinput != "":
            #     print("interface key input!", keyinput)
            #
            # A = "I prefer the left segment"
            # D = "I prefer the right segment"
            # S = "I don't have a clear preference between the two segments"
            # W = "The segments are incomparable"
            if choice == "A" or choice == "D" or choice == "W" or choice == "S" or choice == "R" or choice == "Q" or choice == "E": # A左边，D右边，S相等，W弃权
                break
            else:
                print(choice)
                log_func(f"Invalid choice {choice}", logging.WARNING)
                continue
        if choice == "A":
            pref = 0
        elif choice == "D":
            pref = 1
        elif choice == "S":
            pref = None
        elif choice == "W":
            pref = None
        elif choice == "R":
            pref = "R"
        elif choice == "Q":
            pref = 5
        elif choice == "E":
            pref = 5

        # self.vid_q.put([np.zeros(vid[0].shape, dtype=np.uint8)])

        return pref