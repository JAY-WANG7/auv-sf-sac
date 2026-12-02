"""gymnasium 环境注册（auv-sf-sac）。

用法::

    import auv_sf_sac            # 导入即注册
    import gymnasium as gym
    env = gym.make("AUV-SF-track-v0")

和 auv-sim-sac 一样，用环境变量切配置，不改训练脚本一行：
    AUV_PROFILE=dr2|dr6|dr6w|dr7|dr8
    AUV_PATHS=random|line|arc|sine
    AUV_QUALITY=baseline|high|degraded|severe
    AUV_OBS_MODE=raw|truth
    AUV_HISTORY=6
    AUV_DR=1|0
    AUV_LOOKAHEAD=1|0
    AUV_DR_WEAK=1|0
    AUV_TAU=0.0
    AUV_W_CROSS=2.0
    AUV_W_SMOOTH=0.05
    AUV_W_POT=0.0       # 势函数塑形：每收敛 1 m 给的正奖励（补折扣视野）
    AUV_YAW_MODE=torque # 动作 a1 的语义：torque（差动量，旧）/ heading（期望航向偏置，新）
    AUV_SIGMA_OBS=0     # 1 = 观测里加一维"横向误差估计标准差"（可信度指标）
    AUV_PSI_OFF_MAX=0.35  # heading 档下 ±1 动作对应的角度偏置 [rad]（≈20°）
    AUV_KP_YAW=3.0      # heading 档内环 P 增益（scripts/yaw_loop_check.py 标定）
    AUV_KD_YAW=1.0      # heading 档内环 D 增益
    AUV_LOS_OBS=0|1     # 观测里加 LOS 制导误差 sin/cos（每帧 17→19 维）
    AUV_LOS=1|0
    AUV_LOS_DELTA=4.0
    AUV_YAW_GATE=6.0
    AUV_W_YAW=0.5
    AUV_DT=0.1          # 控制周期 [s]
    AUV_FPS=100         # 物理步频 [Hz]
    AUV_SCENARIO=path   # 换 .scn 场景

优先级：档位默认 < 环境变量 < 显式参数。

另外两个与旧项目不同的点（都是因为换成了真物理）：
* 不再是 `sway_bias_max` 那种"手工加一个假的横漂"——Stonefish 里的推进器不对称
  本身就会产生 0.02~0.08 m/s 的常值横漂，只靠车体几何就有，所以训练里直接有了。
* 深度不是给定常量，而是由内部 PD 真的维持在 20 m；DR 档可以改深度。
"""
from __future__ import annotations

import os

import gymnasium as gym

from .env import AUVSFTrackEnv


# ---------------------------------------------------------------------- #
# 训练档位：一个变量切整套配置
# ---------------------------------------------------------------------- #
PROFILES: dict[str, dict] = {
    # dr2：与 auv-sim-sac 论文主结果同一套分布（宽域 DR、无滞后、18~30 m 圆弧）
    "dr2": {},
    # dr6：dr2 的超集，只放宽"任务分布"（更陡的弧 + 可达性过滤）
    "dr6": dict(path_wide=True, use_feasible_filter=True),
    # dr7：dr2 + 航迹角奖励（治"车头对正却慢慢漂"）
    "dr7": dict(use_course_reward=True),
    # dr8：dr2 + LOS 期望航向奖励 + 距离门控
    "dr8": dict(use_los_reward=True, los_delta=4.0, yaw_gate_e=6.0, w_smooth=0.03),
    # dr6w：dr6 + 25% 弱权限域 + 更大的起步瞬态
    "dr6w": dict(path_wide=True, use_feasible_filter=True,
                 dr_weak_prob=0.25, start_off_max=5.0, start_yaw_max=25.0),
}

BASE = dict(
    path_kind="random",
    sensor_quality="baseline",
    obs_mode="raw",
    history=6,
    use_dr=True,
    use_lookahead=True,
    dr_weak=False,
    tau_act=0.0,
    w_cross=2.0,
    w_smooth=0.05,
    use_los_reward=False,
    los_delta=4.0,
    yaw_gate_e=0.0,
    w_yaw=0.5,
    dt_ctrl=0.1,
    fps=100.0,
)

# 环境变量 → 构造参数（只覆盖显式设置过的，没设的沿用档位默认值）
_ENV_MAP = {
    "AUV_PATHS": ("path_kind", str),
    "AUV_QUALITY": ("sensor_quality", str),
    "AUV_OBS_MODE": ("obs_mode", str),
    "AUV_HISTORY": ("history", int),
    "AUV_DR": ("use_dr", lambda v: v != "0"),
    "AUV_LOOKAHEAD": ("use_lookahead", lambda v: v != "0"),
    "AUV_DR_WEAK": ("dr_weak", lambda v: v != "0"),
    "AUV_TAU": ("tau_act", float),
    "AUV_W_CROSS": ("w_cross", float),
    "AUV_W_SMOOTH": ("w_smooth", float),
    "AUV_W_POT": ("w_pot", float),
    "AUV_LOS_OBS": ("los_obs", lambda v: bool(int(v))),
    "AUV_LOS": ("use_los_reward", lambda v: v != "0"),
    "AUV_LOS_DELTA": ("los_delta", float),
    "AUV_YAW_GATE": ("yaw_gate_e", float),
    "AUV_W_YAW": ("w_yaw", float),
    "AUV_DT": ("dt_ctrl", float),
    "AUV_FPS": ("fps", float),
    "AUV_SIGMA_OBS": ("sigma_obs", lambda v: bool(int(v))),
    "AUV_YAW_MODE": ("yaw_mode", str),
    "AUV_PSI_OFF_MAX": ("psi_off_max", float),
    "AUV_KP_YAW": ("kp_yaw", float),
    "AUV_KD_YAW": ("kd_yaw", float),
    "AUV_SCENARIO": ("scenario", str),
}


def _from_env() -> dict:
    out = {}
    for env_name, (key, conv) in _ENV_MAP.items():
        val = os.environ.get(env_name)
        if val is not None:
            out[key] = conv(val)
    return out


def _make(**overrides) -> AUVSFTrackEnv:
    """优先级：档位默认 < 环境变量 < 显式参数。"""
    profile = os.environ.get("AUV_PROFILE", "dr2")
    if profile not in PROFILES:
        raise ValueError(f"unknown AUV_PROFILE {profile!r}, 可选 {sorted(PROFILES)}")
    kw = dict(BASE)
    kw.update(PROFILES[profile])
    kw.update(_from_env())
    kw.update(overrides)
    return AUVSFTrackEnv(**kw)


def make_track_env(**overrides) -> AUVSFTrackEnv:
    return _make(**overrides)


def make_nostack_env(**overrides) -> AUVSFTrackEnv:
    return _make(history=1, **overrides)


def make_truth_env(**overrides) -> AUVSFTrackEnv:
    return _make(obs_mode="truth", **overrides)


ENV_IDS = {
    "AUV-SF-track-v0": make_track_env,            # 传感器 + 历史帧（默认 6）
    "AUV-SF-track-nostack-v0": make_nostack_env,  # 无记忆消融
    "AUV-SF-track-truth-v0": make_truth_env,      # 真值观测（上限参考）
}

for _id, _entry in ENV_IDS.items():
    if _id in gym.registry:
        continue
    gym.register(id=_id, entry_point=_entry, max_episode_steps=None)


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    for _id in ENV_IDS:
        _e = gym.make(_id).unwrapped
        check_env(_e, skip_render_check=True)
        _o, _info = _e.reset(seed=0)
        _ret, _n = 0.0, 0
        while True:
            _o, _r, _te, _tr, _info = _e.step(_e.action_space.sample())
            _ret += _r
            _n += 1
            if _te or _tr:
                break
        print(f"{_id:26s} obs={_e.observation_space.shape} "
              f"随机策略 {_n} 步 回报 {_ret:+.1f} check_env 通过")
        _e.close()
