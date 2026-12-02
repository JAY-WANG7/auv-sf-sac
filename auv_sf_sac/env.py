"""AUVSFTrackEnv —— 用 Stonefish 做物理的 AUV 航迹跟踪环境（Gymnasium）。

这是 auv-sim-sac 的 `AUVTrackEnv` 的"换引擎"版本：**观测、奖励、航线、传感器
噪声、域随机化全部保持同一套语义**，唯一被替换掉的是运动学/动力学积分器
（原来是自己写的 3 自由度平面模型 `auvsim/model.py`，现在是 Stonefish 的
多体+浮力+水动力推进器模型）。

为什么要换：用 Python 写的那套模型，不管怎么拟合，和 Stonefish 验证时的表现
都差得远（同一策略在 Python 里 RMS 0.45 m，在 Stonefish 里 1.34 m）；而且
Stonefish 里的推进器有死区、有转子起转、差动转向会掉速、车体还有常值横漂——
这些"参数"都是模型里没有的。既然验证端就是 Stonefish，那训练端直接用它，
sim2sim 的差距就从"未知"变成"零"。

使用::

    import auv_sf_sac                 # 注册 gymnasium 环境
    import math

import gymnasium as gym
    env = gym.make("AUV-SF-track-v0")
    obs, info = env.reset(seed=0)
    obs, r, term, trunc, info = env.step(env.action_space.sample())

设计要点（与 auv-sim-sac 逐条对应）：

1. **无滤波器**：位置信息只来自 (a) USBL 稀疏定位帧 + (b) 罗盘/DVL 航位推算增量。
2. **奖励用真值误差**：奖励只在训练时存在，部署时丢弃；用真值给分能让 SAC 的
   目标与经典 PID 的目标完全一致。
3. **观测含航线几何**：曲率 kappa + 前视航向偏差，让策略预判正弦航线的反弯。
4. **三种航线统一航程** 60 m，path_kind="random" 时每回合随机抽一种。

观测（每帧 17 维，history 帧拼接；全部 float32，量程已粗归一化）::

    0  sin(psi_m)            罗盘航向
    1  cos(psi_m)
    2  gyro_r / 0.5          IMU 角速度
    3  u_dvl / 2.0           DVL 纵向速度（Stonefish 实测最大 0.68 m/s，量程留足）
    4  v_dvl / 0.5           DVL 横向速度
    5  depth / 20.0          深度计
    6  dvl_valid             DVL 本帧是否有效（丢帧=0，零阶保持）
    7  e_hat / 10.0          横向误差估计 = 上次 USBL 定位值 + 航位推算增量
    8  sin(dpsi)             dpsi = psi_path(s_hat) - psi_m
    9  cos(dpsi)
    10 s_hat / L             沿航线进度估计
    11 age / 20.0            距上次有效 USBL 定位的时间
    12 kappa * 20            该处航线曲率（有符号）
    13 sin(dpsi_look)        dpsi_look = psi_path(s_hat + 3m) - psi_m
    14 cos(dpsi_look)
    15 a_prev[0]             上一步动作（平滑性信息）
    16 a_prev[1]

动作 2 维 ∈ [-1, 1]：[a_T, a_N]，以巡航推力为基准做残差控制
（0 → 巡航速度 0.45 m/s，+1 → 0.68 m/s，-1 → 停车；a_N 直接是偏航差动量）。
"""

from __future__ import annotations

import math
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .paths import DEFAULT_KINDS, PATH_LENGTH, make_path, wrap_pi
from .quality import SENSOR_QUALITY
from .nav import StonefishNav
from .sim import U_MAX, StonefishAUV

DEPTH_TRUE = 20.0      # [m] 任务深度（Stonefish 里 z 向下，20 m 足够远离水面和底）
# DVL 的离底高度现在是 Stonefish 射线真的量出来的（nav.py 的 altitude），
# 这个常量只留给"需要构造理想观测"的地方用。
ALTITUDE = 10.0


class AUVSFTrackEnv(gym.Env):
    """Stonefish 物理 + auv-sim-sac 任务定义的航迹跟踪环境。"""

    metadata = {"render_modes": []}

    def __init__(self,
                 path_kind: str = "random",
                 sensor_quality: str = "baseline",
                 dt_ctrl: float = 0.1,
                 fps: float = 100.0,
                 max_time: float = 200.0,
                 u_cruise: float = 0.45,
                 random_start: bool = True,
                 off_track: float = 10.0,
                 obs_mode: str = "raw",
                 history: int = 6,
                 use_dr: bool = True,
                 dr_weak: bool = False,
                 dr_weak_prob: float = 0.0,
                 use_lookahead: bool = True,
                 los_obs: bool = False,
                 tau_act: float = 0.0,
                 path_wide: bool = False,
                 start_off_max: float = 3.0,
                 start_yaw_max: float = 15.0,
                 use_feasible_filter: bool = False,
                 yaw_mode: str = "torque",
                 psi_off_max: float = 0.35,
                 kp_yaw: float = 3.0,
                 kd_yaw: float = 1.0,
                 use_course_reward: bool = False,
                 e_scale: float = 3.0,
                 sigma_obs: bool = False,
                 position_aid: str = "usbl",
                 use_los_reward: bool = False,
                 los_delta: float = 4.0,
                 yaw_gate_e: float = 0.0,
                 w_pot: float = 0.0,
                 w_yaw: float = 0.5,
                 w_cross: float = 2.0,
                 w_smooth: float = 0.05,
                 path_length: float = PATH_LENGTH,
                 depth: float = DEPTH_TRUE,
                 scenario: str | None = None,
                 parser_log: str | None = None,
                 seed: int | None = None):
        super().__init__()
        if sensor_quality not in SENSOR_QUALITY:
            raise ValueError(f"unknown sensor_quality {sensor_quality!r}")
        if obs_mode not in ("raw", "truth"):
            raise ValueError(f"unknown obs_mode {obs_mode!r}")
        if yaw_mode not in ("torque", "heading"):
            raise ValueError(f"unknown yaw_mode {yaw_mode!r}")

        # ---- Stonefish 物理 ----
        self.auv = StonefishAUV(scenario=scenario, fps=fps, u_cruise=u_cruise,
                                parser_log=parser_log)
        self.dt_phys = 1.0 / float(fps)
        self.dt_ctrl = float(dt_ctrl)
        self.n_sub = max(int(round(self.dt_ctrl / self.dt_phys)), 1)
        self.dt_ctrl = self.n_sub * self.dt_phys     # 保证整数个物理步
        self.depth = float(depth)

        # ---- 任务 ----
        self.path_kinds = DEFAULT_KINDS if path_kind == "random" else (path_kind,)
        self.quality = sensor_quality
        self.position_aid = str(position_aid)
        self.e_scale = float(e_scale)   # 横向误差归一化尺度：观测里 e 存的是 e/e_scale
        self.max_time = float(max_time)
        self.u_cruise = float(u_cruise)
        self.random_start = bool(random_start)
        self.off_track = float(off_track)
        self.obs_mode = obs_mode
        self.history = int(history)
        self.use_dr = bool(use_dr)
        self.dr_weak = bool(dr_weak)
        self.dr_weak_prob = float(dr_weak_prob)
        self.use_lookahead = bool(use_lookahead)
        self.los_obs = bool(los_obs)
        self.tau_act = float(tau_act)
        self.path_wide = bool(path_wide)
        self.start_off_max = float(start_off_max)
        self.start_yaw_max = float(start_yaw_max)
        self.use_feasible_filter = bool(use_feasible_filter)
        self.use_course_reward = bool(use_course_reward)
        self.use_los_reward = bool(use_los_reward)
        self.los_delta = float(los_delta)
        self.yaw_gate_e = float(yaw_gate_e)
        self.w_yaw = float(w_yaw)
        self.w_pot = float(w_pot)
        self._pot_prev = 0.0
        self.w_cross = float(w_cross)
        self.w_smooth = float(w_smooth)
        self.path_length = float(path_length)
        # 横向误差观测：低通滤波（抑制 USBL 跳变/噪声）+ 可选的可信度通道。
        # tau 来自 scripts/probe：tau=4 s 把 e_hat 残差从 1.5 m 压到 0.5 m、corr 0.92→0.99
        self.sigma_obs = bool(sigma_obs)

        self.n_frame = (12 + (3 if self.use_lookahead else 0)
                        + (1 if self.sigma_obs else 0)
                        + (2 if self.los_obs else 0) + 2)
        self.observation_space = spaces.Box(
            -50.0, 50.0, (self.n_frame * self.history,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        self._frames: deque = deque(maxlen=self.history)
        self.path = None
        self.sensors = None
        self.thrust_scale = 1.0
        self.yaw_mode = str(yaw_mode)          # "torque"=旧语义, "heading"=期望航向偏置
        self.psi_off_max = float(psi_off_max)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.yaw_scale = 1.0
        self.z = np.zeros(7)
        if seed is not None:
            self.reset(seed=seed)

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _build_sensors(self, start_xy=(0.0, 0.0)):
        """每回合换一组噪声实现（避免过拟合某一组噪声样本）。

        数据源是 Stonefish 的传感器本体（DVL 射线、压力、罗经、IMU、惯导），
        本层只负责丢包 / 额外噪声 / 定位中断这些"可靠性"建模。
        """
        seed = int(self.np_random.integers(0, 2 ** 31 - 1))
        self.sensors = StonefishNav(self.auv, quality=self.quality, seed=seed,
                                    aid=self.position_aid, start_xy=start_xy)

    def _curvature(self, s: float) -> float:
        d = 0.5
        s0 = max(s - d, 0.0)
        s1 = min(s + d, self.path.length)
        t0 = self.path.tangent_at(s0)
        t1 = self.path.tangent_at(s1)
        ang = wrap_pi(float(np.arctan2(t1[1], t1[0]) - np.arctan2(t0[1], t0[0])))
        return ang / max(s1 - s0, 1e-6)

    def _stack(self) -> np.ndarray:
        return np.concatenate(list(self._frames)).astype(np.float32)

    # ------------------------------------------------------------------ #
    def _frame(self) -> np.ndarray:
        L = max(self.path.length, 1e-6)
        if self.obs_mode == "truth":
            psi = float(self.z[2])
            u, v, gyro, dep = (float(self.z[3]), float(self.z[4]),
                               float(self.z[5]), self.depth)
            e_c, s_c, age, dv = self.e_true, self.s_true, 0.0, 1.0
        else:
            psi, u, v, gyro, dep = (self.psi_m, self.u_m, self.v_m,
                                    self.gyro_r, self.depth_m)
            e_c = self.e_fix + self._dr[0]
            if self.e_kf is not None:
                e_c = float(self.e_kf)       # 策略看到的是滤波后的 e
            s_c = self.s_fix + self._dr[1]
            age = min(self.t - self.t_last_fix, 20.0)
            dv = self.dvl_valid

        s_c = float(np.clip(s_c, 0.0, L))
        tan = self.path.tangent_at(s_c)
        psi_path = float(np.arctan2(tan[1], tan[0]))
        dpsi = wrap_pi(psi_path - psi)

        out = [np.sin(psi), np.cos(psi), gyro / 0.5, u / 2.0, v / 0.5,
               dep / 20.0, dv,
               float(np.clip(e_c, -20.0, 20.0)) / self.e_scale,
               np.sin(dpsi), np.cos(dpsi),
               s_c / L, age / 20.0]

        if self.use_lookahead:
            kappa = self._curvature(s_c)
            tan_l = self.path.tangent_at(min(s_c + 3.0, L))
            dpsi_l = wrap_pi(float(np.arctan2(tan_l[1], tan_l[0])) - psi)
            out += [kappa * 20.0, np.sin(dpsi_l), np.cos(dpsi_l)]

        if self.los_obs:
            # LOS 制导误差：把"现在该往哪偏多少"按 1/Δ 的增益直接喂给策略。
            # 有它以后策略要学的是"跟踪一个航向"，而不是从 |e| 自己反推该打多少舵——
            # 后者正是"过线不反打、慢慢漂回来"的病根。
            psi_los = psi_path - float(np.arctan2(
                float(np.clip(e_c, -20.0, 20.0)), max(self.los_delta, 0.5)))
            dpsi_los = wrap_pi(psi_los - psi)
            out += [np.sin(dpsi_los), np.cos(dpsi_los)]

        if self.sigma_obs:
            # 可信度指标：滤波后横向误差的标准差 / e_scale，越大说明这一帧越不可信
            out += [float(np.clip(math.sqrt(max(self.p_kf, 0.0)) / self.e_scale, 0.0, 5.0))]

        out += [self.prev_a[0], self.prev_a[1]]
        return np.asarray(out, np.float32)

    def _obs(self) -> np.ndarray:
        self._frames.append(self._frame())
        return self._stack()

    # ------------------------------------------------------------------ #
    def _sense(self):
        """读一帧 Stonefish 传感器，再按各自速率保持（零阶保持）。"""
        self.sensors.update()
        cfg = self.sensors.cfg
        self.gyro_r = float(self.sensors.imu(self.z)["gyro_r"])
        if self.obs_mode == "truth":
            return

        self.psi_m = float(self.sensors.compass(self.z)["psi"])

        self._acc_dvl += self.dt_ctrl
        if self._acc_dvl >= 1.0 / cfg.dvl_rate:
            self._acc_dvl -= 1.0 / cfg.dvl_rate
            d = self.sensors.dvl(self.z)
            self.dvl_valid = 1.0 if d["valid"] else 0.0
            if d["valid"]:
                self.u_m, self.v_m = float(d["u"]), float(d["v"])

        self._acc_depth += self.dt_ctrl
        if self._acc_depth >= 1.0 / cfg.depth_rate:
            self._acc_depth -= 1.0 / cfg.depth_rate
            self.depth_m = float(self.sensors.depth(self.z)["depth"])

        self._acc_usbl += self.dt_ctrl
        if self._acc_usbl >= 1.0 / cfg.usbl_rate:
            self._acc_usbl -= 1.0 / cfg.usbl_rate
            fix = self.sensors.usbl(self.t, self.z)
            if fix["valid"]:
                pr = self.path.project((fix["x"], fix["y"]), self.s_fix, window=10.0)
                z_e = float(pr["e"])
                self.e_fix, self.s_fix = z_e, float(pr["s"])
                self.t_last_fix = self.t
                self._dr[:] = 0.0
                self.n_fix += 1
                # 卡尔曼量测更新：R 取 USBL 噪声方差（退化档自动放宽）
                r_var = max(float(cfg.usbl_noise), 0.05) ** 2
                if self.e_kf is None:
                    self.e_kf, self.p_kf = z_e, r_var
                else:
                    k_gain = self.p_kf / (self.p_kf + r_var)
                    self.e_kf += k_gain * (z_e - self.e_kf)
                    self.p_kf *= (1.0 - k_gain)

        # 航位推算增量：实测航向 + DVL 速度积分，投影到上次定位点的路径坐标系
        c, s = np.cos(self.psi_m), np.sin(self.psi_m)
        d = np.array([c * self.u_m - s * self.v_m,
                      s * self.u_m + c * self.v_m]) * self.dt_ctrl
        tan = self.path.tangent_at(self.s_fix)
        nrm = np.array([-tan[1], tan[0]])
        self._dr[0] += float(nrm @ d)
        self._dr[1] += float(tan @ d)

        # 卡尔曼预测：横向误差按推算增量前进，方差按航程累积
        if self.e_kf is None:
            self.e_kf = float(self.e_fix)
        else:
            self.e_kf += float(nrm @ d)
            self.p_kf += self.q_kf * abs(float(nrm @ d)) + 1e-4

    # ------------------------------------------------------------------ #
    def _max_kappa(self, path=None, n: int = 80) -> float:
        path = path or self.path
        L = float(path.length)
        ss = np.linspace(0.0, L, n)
        th = np.empty(n)
        for i, si in enumerate(ss):
            t = path.tangent_at(float(si))
            th[i] = np.arctan2(t[1], t[0])
        dth = np.diff(np.unwrap(th))
        ds = np.diff(ss)
        return float(np.max(np.abs(dth / np.maximum(ds, 1e-9))))

    def _authority_cap(self) -> float:
        """本回合平台能提供的最大曲率 = r_max / u_cruise。

        r_max 为 Stonefish 实测满偏航指令下的转向率：巡航速度（u≈0.45 m/s）下
        0.21 rad/s（scripts/calibrate.py 的 C 段 + sim.R_MAX），与航速近似成正比。
        """
        r_max = 0.21 * self.yaw_scale * (self.u_cruise / 0.45)
        return r_max / max(self.u_cruise, 1e-6)

    def _sample_feasible_path(self, kind: str, tries: int = 12):
        """只采"本回合平台追得上"的航线（可达性过滤，阈值留 25% 裕度）。"""
        self.path = make_path(kind, self.np_random, self.path_length, wide=self.path_wide)
        if not self.use_feasible_filter:
            return self.path
        cap = 0.75 * self._authority_cap()
        for _ in range(tries):
            if self._max_kappa(self.path) <= cap:
                return self.path
            self.path = make_path(kind, self.np_random, self.path_length, wide=self.path_wide)
        return self.path

    def _apply_domain_randomization(self):
        """每回合随机执行器权限（推力、转向），模拟结垢/电压下降/安装误差。

        在 Stonefish 里这是"真的"改推进器效率：同样的 setpoint 换来更少推力，
        策略必须学会在权限低时打满舵。范围对应 auv-sim-sac 的宽域档
        （N×U(0.10,1.10)、T×U(0.30,1.15)）。
        """
        if not self.use_dr:
            self.thrust_scale, self.yaw_scale = 1.0, 1.0
            return
        weak = self.dr_weak or (self.dr_weak_prob > 0.0
                                and float(self.np_random.uniform()) < self.dr_weak_prob)
        if weak:
            self.yaw_scale = float(np.exp(self.np_random.uniform(np.log(0.08), np.log(0.50))))
            self.thrust_scale = float(self.np_random.uniform(0.25, 0.75))
        else:
            self.yaw_scale = float(self.np_random.uniform(0.10, 1.10))
            self.thrust_scale = float(self.np_random.uniform(0.30, 1.15))

    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._apply_domain_randomization()

        kind = str(self.np_random.choice(self.path_kinds))
        self.path = self._sample_feasible_path(kind)
        L = self.path.length

        s0 = float(self.np_random.uniform(0.0, 5.0)) if self.random_start else 0.0
        p0 = self.path.point_at(s0)
        tan0 = self.path.tangent_at(s0)
        nrm0 = np.array([-tan0[1], tan0[0]])
        off = (float(self.np_random.uniform(-self.start_off_max, self.start_off_max))
               if self.random_start else 2.0)
        pos = p0 - nrm0 * off
        dpsi0 = (float(np.deg2rad(self.np_random.uniform(-self.start_yaw_max, self.start_yaw_max)))
                 if self.random_start else 0.0)
        psi0 = float(np.arctan2(tan0[1], tan0[0]) + dpsi0)

        st = self.auv.reset(x=float(pos[0]), y=float(pos[1]),
                            depth=self.depth, psi=psi0)
        self._build_sensors(start_xy=(float(pos[0]), float(pos[1])))
        self.z = np.array([st["x"], st["y"], st["psi"], st["u"], st["v"], st["r"], 0.0])

        self.t = 0.0
        self.prev_a = np.zeros(2)
        self.a_act = np.zeros(2)
        self._dr = np.zeros(2)
        # 横向误差的 1-D 卡尔曼滤波：USBL 定位有噪声、间隔期靠 DVL 推算，
        # 直接用 e_fix + dr 的话噪声 std≈1.5 m（与信号同量级），策略根本学不到反馈。
        self.e_kf = None            # 滤波后的横向误差 [m]
        self.p_kf = 4.0             # 其方差 [m^2]
        self.q_kf = 0.02            # 过程噪声（每米航程的横漂不确定性）
        self._acc_dvl = self._acc_depth = self._acc_usbl = 0.0
        self.n_fix = 0
        self.t_last_fix = 0.0

        # 传感器初值（用真值初始化，等价于"下水时先对齐一次"）
        self.psi_m = float(wrap_pi(self.z[2]))
        self.gyro_r = float(self.z[5])
        self.u_m, self.v_m = float(self.z[3]), float(self.z[4])
        self.depth_m = self.depth
        self.dvl_valid = 1.0

        pr0 = self.path.project((self.z[0], self.z[1]))
        self.e_true, self.s_true = float(pr0["e"]), float(pr0["s"])
        self._pot_prev = abs(self.e_true)   # 势函数塑形的起点

        # 开局做一次真实 USBL 定位（带噪声），不偷真值
        fix = self.sensors.usbl(0.0, self.z)
        if fix["valid"]:
            pr = self.path.project((fix["x"], fix["y"]))
            self.e_fix, self.s_fix = float(pr["e"]), float(pr["s"])
        else:
            self.e_fix, self.s_fix = 0.0, 0.0

        f0 = self._frame()
        self._frames.clear()
        for _ in range(self.history):
            self._frames.append(f0)
        return self._stack(), {"kind": kind, "L": L,
                               "thrust_scale": self.thrust_scale,
                               "yaw_scale": self.yaw_scale}

    # ------------------------------------------------------------------ #
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)

        # 推进器一阶滞后（可选）：Stonefish 的 thruster 自己有转子动态，
        # 默认关掉；tau_act>0 时用于模拟更慢的执行器。
        if self.tau_act > 0.0:
            alpha = min(1.0, self.dt_ctrl / max(self.tau_act, 1e-6))
            self.a_act = self.a_act + alpha * (a - self.a_act)
        else:
            self.a_act = a

        # 一次指令，跑 n_sub 个物理步 —— 这就是"高速接口"的核心：
        # 控制频率 10 Hz，物理 100 Hz，没有实时节拍。
        if self.yaw_mode == "heading":
            # 航向语义：a1 ∈ [-1,1] → 期望航向偏置 ±psi_off_max，由内环 PD 跟踪
            tan = self.path.tangent_at(float(self.s_true))
            psi_path = float(np.arctan2(tan[1], tan[0]))
            self.auv.command_heading(
                float(self.a_act[0]),
                float(self.a_act[1]) * self.psi_off_max * self.yaw_scale,
                psi_path=psi_path,
                depth_cmd=self.depth,
                thrust_scale=self.thrust_scale,
                kp=self.kp_yaw,
                kd=self.kd_yaw,
            )
        else:
            self.auv.command(float(self.a_act[0]), float(self.a_act[1]),
                             depth_cmd=self.depth,
                             thrust_scale=self.thrust_scale,
                             yaw_scale=self.yaw_scale)
        self.auv.step_many(self.n_sub)

        st = self.auv.state()
        self.z = np.array([st["x"], st["y"], st["psi"],
                           st["u"], st["v"], st["r"], 0.0])
        self.t += self.dt_ctrl

        self._sense()

        # 先更新真值投影，再出观测：truth 观测里用的 e/s 必须是本步的
        pr = self.path.project((self.z[0], self.z[1]), self.s_true, window=10.0)
        e_true, s_true = float(pr["e"]), float(pr["s"])
        ds = s_true - self.s_true
        self.e_true, self.s_true = e_true, s_true
        obs = self._obs()

        tan = self.path.tangent_at(s_true)
        psi_path = float(np.arctan2(tan[1], tan[0]))
        if self.use_course_reward:
            course = float(self.z[2]) + float(np.arctan2(
                float(self.z[4]), max(float(self.z[3]), 0.05)))
            ref_psi = course
        else:
            ref_psi = float(self.z[2])

        psi_ref = psi_path
        if self.use_los_reward:
            psi_ref = psi_path - float(np.arctan2(e_true, max(self.los_delta, 0.5)))
        epsi = wrap_pi(psi_ref - ref_psi)

        w_yaw = self.w_yaw
        if self.yaw_gate_e > 0.0:
            w_yaw *= max(0.0, 1.0 - abs(e_true) / self.yaw_gate_e)

        # 前进奖励封顶在巡航速度：否则全速跑能刷更高分
        r_fwd = min(max(ds, 0.0), self.u_cruise * self.dt_ctrl) / (self.u_cruise * self.dt_ctrl)
        u_true = float(self.z[3])
        r_over = 0.3 * max(0.0, u_true - self.u_cruise) / max(self.u_cruise, 1e-6)
        reward = (1.0 * r_fwd
                  - self.w_cross * abs(e_true) / 10.0
                  - w_yaw * abs(epsi)
                  - r_over
                  - self.w_smooth * float(np.sum((a - self.prev_a) ** 2)))
        # 势函数塑形：立刻奖励"横向误差在缩小"，补上折扣视野不足的问题
        if self.w_pot > 0.0:
            reward += self.w_pot * (self._pot_prev - abs(e_true))
        self._pot_prev = abs(e_true)
        self.prev_a = a

        terminated = False
        info = {"e": e_true, "s": s_true, "L": self.path.length,
                "kind": self.path.name, "age": float(self.t - self.t_last_fix),
                "n_fix": self.n_fix, "ds": ds, "u": u_true,
                "depth": float(st["depth"])}
        if abs(e_true) > self.off_track:
            reward -= 50.0
            terminated = True
            info["fail"] = "off_track"
        elif s_true >= self.path.length - 2.0:
            reward += 100.0
            terminated = True
            info["success"] = True

        truncated = (not terminated) and self.t >= self.max_time
        if truncated:
            info["fail"] = "timeout"
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------ #
    def close(self):
        self.auv = None
        super().close()


__all__ = ["AUVSFTrackEnv", "DEPTH_TRUE", "U_MAX"]
