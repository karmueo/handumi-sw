#!/usr/bin/env python3
"""从手持 UMI 的 V4L2 相机估计夹爪开度，通过私有管道发送结果。"""

from __future__ import annotations

import argparse
import os
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from handumi.calibration.umi import estimator, verify
from handumi.cameras.v4l2 import V4L2MjpegCameraDevice


def stream(calibration: Path, write_fd: int) -> None:
    """持续处理最新相机帧，发送单调纳秒采集时间和归一化开度；漏检用 -1。"""
    config = verify(yaml.safe_load(calibration.read_text()), require_time=False)
    if config["fourcc"].upper() != "MJPG" or not float(config["fps"]).is_integer():
        raise ValueError("手持 UMI 相机需要 MJPG 和整数 FPS")
    cv2.setNumThreads(1)
    detector = estimator(config)
    width, height = config["resolution"]
    camera = V4L2MjpegCameraDevice(
        config["camera_device"], width, height, int(config["fps"]), buffer_size=8
    )
    sequence = 0
    camera.connect()
    try:
        while True:
            samples = camera.samples_since(sequence)
            if not samples:
                time.sleep(0.005)
                continue
            frame = samples[-1]
            sequence = frame.sequence
            gray = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            estimate = detector.estimate(gray, track_roi=True) if gray is not None else None
            opening = -1.0 if estimate is None else estimate.openness
            try:
                os.write(write_fd, struct.pack("=qd", frame.capture_time_ns, opening))
            except BlockingIOError:
                # 只提供最新视觉结果。管道满时不让过时结果拖慢后续采样。
                continue
    finally:
        camera.disconnect()


def main() -> None:
    """解析控制节点传来的配置路径与私有管道文件描述符。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("fd", type=int)
    args = parser.parse_args()
    try:
        stream(args.calibration, args.fd)
    except (KeyboardInterrupt, BrokenPipeError):
        pass


if __name__ == "__main__":
    main()
