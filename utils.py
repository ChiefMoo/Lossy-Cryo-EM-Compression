import numpy as np
import time
import logging, colorlog


class TrainingStopper:
    def __init__(self, buffer_size=200, percent_eps=0.003):
        self.buffer = np.zeros(buffer_size)
        self.buffer_size = buffer_size
        self.percent_eps = percent_eps
        self.cnt = 0

    def judge(self, l):
        if self.cnt < self.buffer_size:
            self.buffer[self.cnt] = l
            self.cnt += 1
            return False
        self.buffer[:-1] = self.buffer[1:]
        self.buffer[-1] = l
        past_mean = np.mean(self.buffer[:int(self.buffer_size/2)])
        now_mean = np.mean(self.buffer[int(self.buffer_size/2):])
        #logging.debug(f'past_mean:{past_mean}, now_mean:{now_mean}')
        if past_mean - now_mean < self.percent_eps * now_mean:
            return True
        return False


# All levels will be shown in console, but only levels above debug (not include) will be written to log file.
def configure_global_logger(filename, console_level=logging.DEBUG, file_level=logging.DEBUG):
    log_colors_config = {
        'DEBUG': 'cyan',
        'INFO': 'green',
        'WARNING': 'yellow',
        'ERROR': 'red',
        'CRITICAL': 'red,bg_white',
    }
    format_str = '[%(asctime)s - %(levelname)s]: %(message)s'

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(colorlog.ColoredFormatter(f'%(log_color)s{format_str}', log_colors=log_colors_config))

    file_handler = logging.FileHandler(filename, mode='w')
    file_handler.setLevel(file_level)
    file_handler.setFormatter(logging.Formatter(format_str))

    logger.handlers.clear()
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


class Timer:
    def __init__(self):
        self.start_time = time.time()
        self.last_time = time.time()
        self.is_print = True

    def restart(self):
        self.start_time = time.time()
        self.last_time = time.time()

    def count(self, reset_time=True):
        temp = time.time() - self.last_time
        if reset_time:
            self.last_time = time.time()
        return temp

    def count_from_start(self, reset_time=True):
        if reset_time:
            self.last_time = time.time()
        return time.time() - self.start_time

    def print(self, text, from_start=False, reset_time=True):
        if from_start:
            print(text, self.count_from_start(reset_time))
        else:
            print(text, self.count(reset_time))
