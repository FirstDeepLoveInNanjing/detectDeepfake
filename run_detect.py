#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_detect.py - Deepfake 视频检测包装脚本

此脚本作为 GUI 与后端 detect.py 之间的桥梁。
它接收视频路径作为命令行参数，调用 detect_video 函数进行检测。

使用方法:
    python run_detect.py "视频路径"

注意:
    - checkpoint_path 固定为 "./latest_checkpoint.pth"
    - pretrained_path 固定为 "./xception.pth"
    - 确保这两个文件存在于当前工作目录
"""

import sys
import os

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUTF8", "1")

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 将后端脚本所在目录添加到 Python 路径
# 假设 detect.py 在同一目录或可通过 PYTHONPATH 找到
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

try:
    from detect import detect_video
except ImportError as e:
    print(f"错误: 无法导入 detect 模块 - {e}")
    print("请确保 detect.py 文件存在于当前目录或 Python 路径中")
    sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("错误: 缺少视频路径参数")
        print("使用方法: python run_detect.py \"视频路径\"")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    # 检查视频文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 视频文件不存在 - {video_path}")
        sys.exit(1)
    
    # 固定路径
    checkpoint_path = "./latest_checkpoint.pth"
    pretrained_path = "./xception.pth"
    
    # 检查模型文件是否存在
    if not os.path.exists(checkpoint_path):
        print(f"警告: 检查点文件不存在 - {checkpoint_path}")
        print("检测可能会失败，请确保模型文件存在")
    
    if not os.path.exists(pretrained_path):
        print(f"警告: 预训练模型文件不存在 - {pretrained_path}")
        print("检测可能会失败，请确保模型文件存在")
    
    print(f"开始检测视频: {video_path}")
    print("=" * 50)
    
    try:
        detect_video(video_path, checkpoint_path, pretrained_path)
    except Exception as e:
        print(f"检测过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("=" * 50)
    print("检测完成")
