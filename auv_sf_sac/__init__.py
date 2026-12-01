"""auv_sf_sac —— 直接用 Stonefish 当物理引擎训练 AUV 航迹跟踪策略。

导入本包即完成 gymnasium 环境注册：

    - ``AUV-SF-track-v0``        传感器（含噪声/丢帧）+ 6 帧历史
    - ``AUV-SF-track-nostack-v0`` 无历史（消融）
    - ``AUV-SF-track-truth-v0``  真值观测（性能上限参考）

与 auv-sim-sac 的关系：观测、奖励、航线、传感器噪声、域随机化、评估口径全部相同，
被替换掉的只有"运动学/动力学积分器"——从自己写的 3 自由度 Python 模型，换成
Stonefish 的多体+浮力+推进器模型。既然验证端本来就是 Stonefish，训练端直接用
它，sim2sim 的差距就从"未知"变成"零"。

第一次使用前先编译 C++ 绑定（见 README）：

    ./scripts/build.sh
"""
from __future__ import annotations

from .env import AUVSFTrackEnv, DEPTH_TRUE, U_MAX
from .paths import DEFAULT_KINDS, PATH_LENGTH, make_path
from .register import BASE, ENV_IDS, PROFILES
from .sim import StonefishAUV

__all__ = [
    "AUVSFTrackEnv", "StonefishAUV",
    "DEPTH_TRUE", "U_MAX",
    "PATH_LENGTH", "DEFAULT_KINDS", "make_path",
    "ENV_IDS", "PROFILES", "BASE",
]
