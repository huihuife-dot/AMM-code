#!/usr/bin/env python3
"""
BVMD-PAM-TWGCNet(HL) 根目录运行脚本
套壳脚本，自动切换到model文件夹运行真正的run.py
"""

import os
import sys
import subprocess

def main():
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(current_dir, "model")
    model_run_script = os.path.join(model_dir, "run.py")

    # 检查model文件夹和run.py是否存在
    if not os.path.exists(model_dir):
        print(f"❌ 错误: model文件夹不存在: {model_dir}")
        sys.exit(1)

    if not os.path.exists(model_run_script):
        print(f"❌ 错误: model/run.py不存在: {model_run_script}")
        sys.exit(1)

    # 构建命令
    args = sys.argv[1:]  # 去掉脚本名
    cmd = [sys.executable, model_run_script] + args

    # 显示信息
    print("=" * 60)
    print("BVMD-PAM-TWGCNet(HL) 模型运行")
    print("=" * 60)
    print(f"工作目录: {model_dir}")
    print(f"命令: {' '.join(cmd)}")
    print("-" * 60)

    # 切换到model目录并运行
    original_dir = os.getcwd()
    try:
        os.chdir(model_dir)
        # 运行命令
        result = subprocess.run(cmd)
        return result.returncode
    finally:
        os.chdir(original_dir)

if __name__ == "__main__":
    sys.exit(main())