import torch
import rospy
from typing import Tuple, Iterable


class Calculator:
    def __init__(self):
        self.message = ["id", "vx", "vy", "vh", "x", "y", "w", "h"]

        self.k_d = 0.15
        self.k_i = 0.8
        self.k_x = 0.01
        self.k_y = 0.01

        # 输出控制参数
        print(f"Control parameters set:\n k_d={self.k_d}\n k_i={self.k_i}\n k_x={self.k_x}\n k_y={self.k_y}")

        self.data = torch.tensor(0)

        self.ans = [0.0, 0.0]
        self.ans_last = [0.0, 0.0]
        self.force = [0.0, 0.0]

    def count_each_obstacle(self) -> Tuple[Iterable, Iterable, Iterable]:
        x = self.data[self.message.index("x")]
        y = self.data[self.message.index("y")]
        v = [self.data[self.message.index("vx")], self.data[self.message.index("vy")]]

        vh = self.data[self.message.index("vh")]

        # 计算垂直向量
        v_vertical = [0, 0]

        # 计算视角加权速度
        x -= 160
        y += 100

        v_add = [vh * self.k_x * -x , vh * self.k_y * -y]
        # v_add = [self.k_x * -x, self.k_y * -y]
        v_ru = [v[0] + v_add[0], v[1] + v_add[1]]

        if v_ru[0] >= 0:
            v_vertical[0] = -v_ru[1]
            v_vertical[1] = v_ru[0]
        else:
            v_vertical[0] = v_ru[1]
            v_vertical[1] = -v_ru[0]

        self.ans[0] += v_vertical[0]
        self.ans[1] += v_vertical[1]

        return v, v_ru, v_vertical

    def count_force(self) -> list:
        self.force[0] = self.ans[0] * self.k_d + self.ans_last[0] * self.k_i
        self.force[1] = self.ans[1] * self.k_d + self.ans_last[1] * self.k_i
        self.ans_last = self.ans

        # 转轴
        force_flu = [0, 0, 0]
        force_flu[1] = -self.force[0]
        force_flu[2] = self.force[1]

        return force_flu


    def clear(self):
        self.ans = [0.0, 0.0]
        self.ans_last = [0.0, 0.0]
        self.force = [0.0, 0.0]
