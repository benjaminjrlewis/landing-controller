# Multi-planet landing controller

Gravity-aware powered descent + vision final approach.

## Install
```bash
pip install numpy opencv-python
```

## Usage
```python
from landing_controller import landing_step, reset

# each control tick
throttle, vx, vy, mode = landing_step(
    h=radar_alt_m,
    vz=vertical_speed_down_positive,
    g=local_gravity,
    Tmax_over_m=max_thrust_accel,
    frame_bgr=downward_camera_frame,
    dt=timestep_s,
)
# throttle → engine 0-1
# vx, vy   → lateral velocity cmds (m/s, camera frame)
# mode     → "physics" or "visual"
```

Call `reset()` at the start of each landing attempt.

Physics owns vertical velocity at all times. Vision only supplies lateral commands after a stable feature lock.
