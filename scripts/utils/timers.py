import time
from functools import wraps
import torch
from rich import print


class Timer:
    def __init__(self, timer_name: str = '', display: bool = False):
        self.timer_name = timer_name
        self.record_times = []
    
    def record(self, time_diff_s: float):
        self.record_times.append(time_diff_s)
    
    def val(self):
        counts = len(self.record_times)
        sum_time = sum(self.record_times)
        return sum_time / counts if counts else 0.0
    
    def disp(self):
        counts = len(self.record_times)
        if counts and not (counts % 10):
            print("Average time for %s: %.4f ms" % (self.timer_name, self.val * 1000))

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        end = time.time()
        time_diff_s = end - self.start
        self.record_times.append(time_diff_s)