#!/usr/bin/env python3
import rospy
import threading
import torch
from utils.global_utils import *
from utils.ev_utils import *
from utils.converter import *
from utils.visualization import *
from sensor_msgs.msg import Image
from oanet_s1.msg import CameraData, UInt32Mat, Float64Mat
from cv_bridge import CvBridge
from rich import print


publisherInitialized = False
rawPub = None
emcPub = None
resPub = None

subscriberInitialized = False
rawSub = None
emcSub = None
resSub = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
br = CvBridge()
rawImg = None
emcImg = None
resImg = None


def rawSubCallback(msg: CameraData) -> None:
    global config, publisherInitialized, nodePub, device, br, rawImg
    eventData = np.array(msg.events.data, dtype = np.int64)
    img = white_bg(config["size"]["h"] // config["emc"]["scale"], config["size"]["w"] // config["emc"]["scale"])
    # img = white_bg(config["size"]["h"], config["size"]["w"])
    if eventData.shape[0]:
        eventSize = len(msg.events.column)
        eventData = eventData.reshape(eventData.shape[0] // eventSize, eventSize) # [sec, nsec, p, y, x]
        eventData = events_5col_to_4col(eventData)
        eventData[:, -2:] //= config["emc"]["scale"]
        img = add_events(img, eventData)
    rawImg = img


def emcSubCallback(msg: UInt32Mat) -> None:
    global config, publisherInitialized, nodePub, device, br, emcImg
    eventData = np.array(msg.data, dtype = np.int64)
    img = white_bg(config["size"]["h"] // config["emc"]["scale"], config["size"]["w"] // config["emc"]["scale"])
    if eventData.shape[0]:
        eventSize = len(msg.column)
        eventData = eventData.reshape(eventData.shape[0] // eventSize, eventSize) # [sec, nsec, p, y, x]
        eventData = events_5col_to_4col(eventData)
        eventData[:, -2:] //= config["emc"]["scale"]
        img = add_events(img, eventData)
    emcImg = img


def resSubCallback(msg: Float64Mat) -> None:
    global config, publisherInitialized, nodePub, device, br, resImg
    img = resize_img(emcImg if emcImg is not None else rawImg, (config["size"]["w"] // config["mta"]["scale"], config["size"]["h"] // config["mta"]["scale"]))
    signal = 1 if msg.data[0] != 0 else 0
    if signal:
        x, y, z = msg.data[1:]
        cx, cy = int(config["size"]["w"] / 2 / config["mta"]["scale"]), int(config["size"]["h"] / 2 / config["mta"]["scale"])
        img = cv2.arrowedLine(img, (cx, cy), (cx - int(200 // config["mta"]["scale"] * y), cy - int(200 // config["mta"]["scale"] * z)), (0, 191, 255), 2)
    resImg = img


def subThreadFunc() -> None:
    global subscriberInitialized, rawSub, emcSub, resSub
    rawSub = rospy.Subscriber("/celex5_mipi/camera_data", CameraData, rawSubCallback)
    emcSub = rospy.Subscriber("/oanet_s1/ego_motion_comp_res", UInt32Mat, emcSubCallback)
    resSub = rospy.Subscriber("/oanet_s1/results", Float64Mat, resSubCallback)
    subscriberInitialized = True
    rospy.spin()


def pubThreadFunc() -> None:
    global publisherInitialized, rawPub, emcPub, resPub, allPub, rawImg, emcImg, resImg
    rawPub = rospy.Publisher("/oanet_s1/raw_img", Image, queue_size = 1)
    emcPub = rospy.Publisher("/oanet_s1/emc_img", Image, queue_size = 1)
    resPub = rospy.Publisher("/oanet_s1/res_img", Image, queue_size = 1)
    allPub = rospy.Publisher("/oanet_s1/all_img", Image, queue_size = 1)
    publisherInitialized = True
    frame_rate = rospy.Rate(config["view"]["fr"])
    watermark = config["view"]["watermark"]
    size = (config["size"]["w"], config["size"]["h"])
    g = lambda img, title: cv2.resize(cv2.putText(img, title, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 2) if watermark else img, (config["size"]["w"] // 2, config["size"]["h"] // 2))
    while not rospy.is_shutdown():
        if publisherInitialized:
            img1 = resize_img(rawImg, size)
            img2 = resize_img(emcImg, size)
            img3 = resize_img(resImg, size)
            bb_vert = np.zeros((config["size"]["h"] // 2, 1, 3), dtype = np.uint8)
            bb_horiz = np.zeros((1, 2 * (config["size"]["w"] // 2) + 1, 3), dtype = np.uint8)
            img4 = np.concatenate([
                g(img1, "Raw Events"), bb_vert,
                g(img2, "Ego-motion Compensation"), bb_vert,
                g(img3, "Force Control")
            ], axis = 1)
            rawPub.publish(br.cv2_to_imgmsg(img1, encoding = "bgr8"))
            emcPub.publish(br.cv2_to_imgmsg(img2, encoding = "bgr8"))
            resPub.publish(br.cv2_to_imgmsg(img4, encoding = "bgr8"))
            frame_rate.sleep()


if __name__ == "__main__":
    rospy.init_node("view", anonymous = True)

    subT = threading.Thread(target = subThreadFunc)
    pubT = threading.Thread(target = pubThreadFunc)

    subT.start()
    pubT.start()

    subT.join()
    pubT.join()