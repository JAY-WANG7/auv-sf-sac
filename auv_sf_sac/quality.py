"""传感器质量档位（纯 numpy，无 gym 依赖）。

单独成文件的原因：训练端（auv_rl/envs.py）和部署端（ros2/auv_track_node.py）
必须用**同一份**噪声参数，否则"在仿真里能跑"这件事就没有意义。部署端跑在
系统 python3（ROS 2 Jazzy）里，那里没有装 gymnasium，所以这份定义不能放在
会 import gym 的模块里。

数值与原始 auvsim/env.py 的 QUALITY 完全一致；severe 档额外含
20~100 s 的 USBL 中断（模拟任务中段丢星）。
"""

SENSOR_QUALITY = {
    "high": dict(gyro_noise=0.003, compass_noise_deg=0.5, compass_bias_deg=0.5,
                 dvl_noise=0.005, dvl_scale=0.002, dvl_dropout=0.01, usbl_noise=0.8),
    "baseline": dict(),
    "degraded": dict(gyro_noise=0.02, compass_noise_deg=3.5, compass_bias_deg=6.0,
                     dvl_noise=0.06, dvl_scale=0.02, dvl_dropout=0.15, dvl_rate=5.0,
                     usbl_noise=4.0, usbl_rate=0.2),
    "severe": dict(gyro_noise=0.04, compass_noise_deg=6.0, compass_bias_deg=10.0,
                   dvl_noise=0.10, dvl_scale=0.03, dvl_dropout=0.40, dvl_rate=4.0,
                   usbl_noise=6.0, usbl_rate=0.1,
                   usbl_blackout=((20.0, 100.0),)),
}
