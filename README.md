# Rapid Dynamic Obstacle Avoidance for UAVs Enhanced by DVS and Neuromorphic Computing

## Installation

### 1 System Environment

We recommend you to install Ubuntu 20.04 and ROS Noetic. Installing is easy by FishROS:

```sh
wget http://fishros.com/install -O fishros && bash fishros
```

### 2 ROS Packages for DVS

The DVS we used for experiment is CelePixel CeleX5. For CeleX5 camera, we recommend you to [install CeleX5-ROS package by the instructions](https://github.com/kehanXue/CeleX5-ROS). If you use other DVS cameras for your experiment, please make sure your data is aligned by time following the message type provided in `msg/CameraData.msg`:

```msg
Header header
sensor_msgs/Image image
UInt32Mat events
Float64Mat imu
```

where `Header` indicates the time when the events are captured, `image` is the image captured by RGB camera, `events` are the events captured by the DVS, `imu` is the motion information recorded by the IMU.

### 3 Pull the package from Git

```sh
# If there is not a folder whose path is ~/celex_ws/src, please execute the following command first:
mkdir -p ~/celex_ws/src
# Then, we execute:
cd ~/celex_ws/src
git clone https://github.com/AmperiaWang/oanet_s1
```

### 3 Python Requirements

As for Python requirements, we prepared a list for your installation:

```sh
cd oanet_s1
pip install -r requirements.txt
```

However, we strongly recommend you to install PyTorch independently first for better GPU performance. You can [install PyTorch by following the instructions](https://pytorch.org/get-started/previous-versions/).

### 4 Compile the Package

```sh
cd ~/celex_ws
catkin_make
```

## Running

```sh
source ~/celex_ws/devel/setup.bash
roslaunch oanet_s1 process.launch
```

For CeleX5 camera, you can directly use `CeleX5-ROS` package and `cam.launch` launc file to receive events:

```sh
# Terminal 1
source ~/celex_ws/devel/setup.bash
roslaunch celex5_ros celex5_ros_node.launch
```

```sh
# Terminal 2
source ~/celex_ws/devel/setup.bash
roslaunch oanet_s1 cam.launch
```

For other DVS cameras, please make sure you defined the publisher that publish to topic `/celex5_mipi/camera_data` using `CameraData` message format.

```cpp
ros::Publisher nodePub = n.advertise<oanet_s1::CameraData>("/celex5_mipi/camera_data", 1);
```

```py
nodePub: rospy.Publisher = rospy.Publisher("/celex5_mipi/camera_data", CameraData, queue_size = 1)
```

## Visualization

We developed a simple processing program for visualization. You can use

```sh
rqt_image_view
```

to see the visualized images. If it's not necessary, you can shut down the visualization program by deleting the following line in `launch/process.launch`:

```xml
    <node pkg="oanet_s1" type="process_view.py" name="process_view" output="screen" respawn="true"></node>
```

## Cite

```bibtex
@inproceedings{wang2025rapid,
  title={Rapid Dynamic Obstacle Avoidance for UAVs Enhanced by DVS and Neuromorphic Computing},
  author={Wang, Siyang and Yu, Sheng and Liang, Tingbang and Shi, Yilin and Ma, Yongqiang and Ren, Pengju},
  booktitle={2025 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={16155--16161},
  year={2025},
  organization={IEEE}
}
```