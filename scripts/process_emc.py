#!/usr/bin/env python3
import time

import rospy
import numpy as np
import os

from modules.ego_motion_comp import EgoMotionComp
from utils.global_utils import *
from utils.ev_utils import *
from utils.converter import *
from utils.timers import Timer
from utils.visualization import *
from sensor_msgs.msg import Image
from oanet_s1.msg import CameraData, UInt32Mat, Float64Mat
from rich import print

# 定义发布者
publisherInitialized = False
nodePub = None

# 定义订阅者
subscriberInitialized = False
nodeSub = None
resSub = None

# 定义处理数据的模块
femc = EgoMotionComp(
    a = config["emc"]["a"],
    b = config["emc"]["b"],
)

from cv_bridge import CvBridge
br = CvBridge()

imu_end = np.zeros([1, 4])
sum_init_num = 0
sum_result_num = 0

"""
该节点的回调函数
@params:
    msg: EventVecInline 收到的（多个事件）消息
"""
def nodeSubCallback(msg: CameraData) -> None:
    global config, femc, publisherInitialized, nodePub, br, imu_end, sum_init_num, sum_result_num
    eventData = np.array(msg.events.data, dtype = np.uint32)
    imuData = np.array(msg.imu.data, dtype = np.float64)
    if imuData.shape[0]:
        imuSize = len(msg.imu.column)
        imuData = imuData.reshape((imuData.shape[0] // imuSize, imuSize)) # [t, wz, wy, wx]
        imu_end[0] = imuData[-1,:]
    if eventData.shape[0]:
        eventSize = len(msg.events.column)
        eventData = eventData.reshape((eventData.shape[0] // eventSize, eventSize)) # [sec, nsec, p, y, x]
        eventData = events_5col_to_4col(eventData)
        position = event_scale(eventData, 1.0 / config["emc"]["scale"])
    else:
        position = eventData.copy()
    vals, th = femc(position, imuData)
    if vals is not None:
        res = eventData[vals >= th]
    pubRes = UInt32Mat()
    ov = events_4col_to_5col(res.reshape(-1, 4)).flatten()
    pubRes.header = msg.header
    pubRes.data = ov.tolist()
    pubRes.column = msg.events.column
    if publisherInitialized:
        nodePub.publish(pubRes)


# 重置模块
def resSubCallback(msg: Float64Mat) -> None:
    global config, device
    signal = 1 if msg.data[0] != 0 else 0
    if signal:
        pass


if __name__ == "__main__":
    rospy.init_node("process_emc", anonymous=True)  # 初始化ROS环境

    nodePub = rospy.Publisher("/oanet_s1/ego_motion_comp_res", UInt32Mat, queue_size = 1)  # 创建一个发布者
    publisherInitialized = True

    nodeSub = rospy.Subscriber("/celex5_mipi/camera_data", CameraData, nodeSubCallback)  # 订阅事件消息
    resSub = rospy.Subscriber("/oanet_s1/results", Float64Mat, resSubCallback)
    subscriberInitialized = True

    rospy.spin()  # 开始循环监听消息