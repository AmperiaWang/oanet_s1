#!/usr/bin/env python3
import rospy
import time
import threading
import os
import json
from modules.movement_analysis import MovementAnalysis
from modules.force_controller import K, ForceFilter
from utils.global_utils import *
from utils.ev_utils import *
from utils.converter import *
from utils.visualization import *
from sensor_msgs.msg import Image
from oanet_s1.msg import UInt32Mat, Float64Mat
import numpy as np
import torch
from rich import print

# 定义发布者
publisherInitialized = False
nodePub = None

# 定义订阅者 
subscriberInitialized = False
nodeSub = None

package_dir = get_node_address()
config_path = os.path.join(package_dir, "config", "config.json")
with open(config_path, "r") as f:
    config = json.load(f)

# 定义处理数据的模块
fsnn = MovementAnalysis(
    model_path = os.path.join(package_dir, "assets", "model"),
    time_steps = config["mta"]["ts"],
    tpp = config["mta"]["tpp"]
).single_step_mode_()
fsnn.decoder.multi_step_mode_()
fk = K(2)
fff = ForceFilter(
    d = config["ff"]["k_d"],
    i = config["ff"]["k_i"],
    th = config["ff"]["th"],
)

from cv_bridge import CvBridge
br = CvBridge()

result = np.zeros((2, 128, 128), dtype = np.float32)
f = np.zeros((3,), dtype = np.float32)
last_f = None
last_t = None


def nodeSubCallback(msg: UInt32Mat) -> None:
    global config, fsnn, fk, fff, publisherInitialized, nodePub, result, f, last_f, last_t
    h, w = config["size"]["h"] // config["mta"]["scale"], config["size"]["w"] // config["mta"]["scale"]
    offset = (w - 1) - ((w - h) // 2)
    cur_t = time.time()
    if last_t is not None and cur_t - last_t < config["ff"]["t_ref"]:
        return
    eventData = np.array(msg.data, dtype = np.uint32)
    if eventData.shape[0]:
        eventSize = len(msg.column)
        eventData = eventData.reshape((eventData.shape[0] // eventSize, eventSize)) # [sec, nsec, y, x, s]
        eventData = events_5col_to_4col(eventData)
        eventData = event_scale(eventData, 1.0 / config["mta"]["scale"])
        eventData[:, 2] = offset - eventData[:, 2]
        spike_input = events_2_tensor(torch.from_numpy(eventData))
        with torch.no_grad():
            direction_out = fsnn(spike_input)
        k_i = torch.tanh(torch.relu(torch.max(direction_out))).item()
        res = fff(direction_out.clone().detach().cpu().numpy(), k_i)
        result = spike_input[0].clone().detach().cpu().numpy()
        f = fff.current_force.copy()
    else:
        res = np.zeros((4,), dtype = np.float32)
    if res[0]:
        last_f = res[1:].copy()
        last_t = cur_t
        fsnn.reset()
    pubRes = Float64Mat()
    pubRes.header = msg.header
    pubRes.data = list(res)
    pubRes.column = ["s", "vx", "vy", "vz"]
    if pubRes.data[0]:
        if publisherInitialized:
            print("[green bold]Force command: (%.3f, %.3f, %.3f).[/green bold]" % tuple(pubRes.data[1:]))
            nodePub.publish(pubRes)


def subThreadFunc() -> None:
    global config, subscriberInitialized, nodeSub
    nodeSub = rospy.Subscriber("/oanet_s1/ego_motion_comp_res", UInt32Mat, nodeSubCallback)  # 订阅事件消息
    subscriberInitialized = True
    rospy.spin()  # 开始循环监听消息


def pubThreadFunc() -> None:
    global config, publisherInitialized, nodePub, result, f, last_f, br
    nodePub = rospy.Publisher("/oanet_s1/results", Float64Mat, queue_size = 1)  # 创建一个发布者
    publisherInitialized = True


if __name__ == "__main__":
    rospy.init_node("process_snn", anonymous = True)  # 初始化ROS环境

    subT = threading.Thread(target=subThreadFunc)  # 定义订阅者线程
    pubT = threading.Thread(target=pubThreadFunc)  # 定义发布者线程

    subT.start()  # 启动订阅者线程
    pubT.start()  # 启动发布者线程

    subT.join()  # 加入订阅者线程
    pubT.join()  # 加入发布者线程
