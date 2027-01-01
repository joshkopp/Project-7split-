"""Vectorised 6-DOF quadrotor flight: rigid body, rotors, drag, wind, control, separation.

Axes: world z up, body z along the thrust. Quaternions are (w, x, y, z), body to world.
Motion is random-waypoint survey flight. Models, sources and limits: notes/hifi_flight.md.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from .battery import class_values
from .environment import Environment, Grid

G = 9.81                       # m/s^2
INNER_DT_S = 0.005             # rigid body and attitude control
OUTER_EVERY = 4                # inner steps per position-control, wind and power update (20 ms)

# Invented but typical airframes: 5-inch, 9.4-inch and 13-inch propellers.
CLASS_DEFAULTS: dict[str, dict[str, float]] = {
    "scout": {
        "mass_kg": 0.50,            # with battery; 0.25..0.8
        "rotor_radius_m": 0.0635,   # 0.05..0.08
        "arm_m": 0.11,              # centre to rotor; 0.08..0.15
        "inertia_xy_kg_m2": 2.5e-3,  # 1e-3..6e-3
        "inertia_z_kg_m2": 4.5e-3,
        "thrust_to_weight": 3.0,    # 2..5
        "motor_tau_s": 0.03,        # thrust lag; 0.02..0.06
        "drag_linear_kg_s": 0.10,   # rotor drag; 0.05..0.3
        "drag_area_m2": 0.010,      # Cd times frontal area; 0.005..0.02
        "cruise_mps": 6.0,          # 2..12
        "exclusion_radius_m": 0.75,  # half the minimum centre distance between two of these; 0.3..2
        "attitude_bw_rad_s": 12.0,  # 8..25
    },
    "worker": {
        "mass_kg": 1.40, "rotor_radius_m": 0.12, "arm_m": 0.225,
        "inertia_xy_kg_m2": 1.25e-2, "inertia_z_kg_m2": 2.2e-2, "thrust_to_weight": 2.2,
        "motor_tau_s": 0.04, "drag_linear_kg_s": 0.20, "drag_area_m2": 0.030, "cruise_mps": 5.0,
        "exclusion_radius_m": 1.0, "attitude_bw_rad_s": 10.0,
    },
    "gateway": {
        "mass_kg": 3.20, "rotor_radius_m": 0.165, "arm_m": 0.325,
        "inertia_xy_kg_m2": 5.5e-2, "inertia_z_kg_m2": 1.0e-1, "thrust_to_weight": 2.0,
        "motor_tau_s": 0.05, "drag_linear_kg_s": 0.35, "drag_area_m2": 0.055, "cruise_mps": 3.0,
        "exclusion_radius_m": 1.25, "attitude_bw_rad_s": 8.0,
    },
}
COMMON_DEFAULTS: dict[str, float] = {
    "altitude_agl_m": 30.0,         # survey height above smoothed ground; 10..120
    "altitude_spread_m": 4.0,       # random per-drone offset, half range; 0..10
    "obstacle_clearance_m": 8.0,    # minimum planned height over the highest nearby obstacle; 5..20
    "climb_mps": 3.0,               # 1..6
    "descent_mps": 2.0,             # kept low to stay out of vortex ring state; 1..3
    "accel_max_mps2": 7.0,          # horizontal command; here the tilt limit binds first; 3..8
    "jerk_max_mps3": 30.0,          # slew limit of that command; 10..60
    "tilt_max_deg": 35.0,           # 20..45
    "waypoint_radius_m": 3.0,       # 1..10
    "pos_gain_per_s": 0.8,          # 0.5..1.5
    "vel_gain_per_s": 2.5,          # 1.5..4
    "vel_int_gain_per_s2": 0.8,     # removes the steady offset due to wind; 0..2
    "thrust_coeff": 0.0129,         # CT = T / (rho A (Omega R)^2); 0.008..0.016
    "profile_power_coeff": 5.4e-4,  # CP0, blade drag; 3e-4..8e-4
    "induced_factor": 1.15,         # non-ideal inflow; 1.1..1.3
    "drive_efficiency": 0.80,       # motor and speed controller; 0.65..0.88
    "att_int_gain": 0.3,            # roll/pitch integral gain / bandwidth; trims steady drag torque; 0..0.6
    "cop_offset_m": 0.02,           # drag acts this far above the centre of mass; 0..0.05
    "rot_damping_per_s": 0.5,       # aerodynamic damping of body rates; 0.1..2
}
_AVOID_MARGIN_M = 10.0              # avoidance starts this far outside the exclusion distance
_AVOID_SPEED_MPS = 4.0              # avoidance velocity at the exclusion distance
_AVOID_LOOKAHEAD_S = 1.0            # closing pairs react this much earlier
_ROTOR_X = np.array([1.0, -1.0, -1.0, 1.0]) / np.sqrt(2)     # X layout: front-left, rear-left,
_ROTOR_Y = np.array([1.0, 1.0, -1.0, -1.0]) / np.sqrt(2)     # rear-right, front-right
_ROTOR_SPIN = np.array([1.0, -1.0, 1.0, -1.0])               # yaw reaction sign


def induced_velocity(thrust_n, disk_area_m2, rho, climb_mps, edgewise_mps, iterations: int = 5):
    """Momentum-theory (Glauert) induced velocity of one rotor, by Newton's method.

    Solves v * sqrt(Ve^2 + (Vc + v)^2) = T / (2 rho A). Descent is clipped at the hover value,
    because momentum theory fails in the vortex ring state.
    """
    vh2 = np.maximum(thrust_n, 0.0) / (2 * rho * disk_area_m2)
    vh = np.sqrt(vh2) + 1e-9
    climb = np.maximum(climb_mps, -vh)
    v = vh + np.maximum(-climb, 0.0)            # start on the right-hand side of the root
    for _ in range(iterations):
        through = climb + v
        speed = np.sqrt(edgewise_mps**2 + through**2) + 1e-9
        v = np.maximum(v - (v * speed - vh2) / (speed + v * through / speed), 0.0)
    return v


class FlightModel:
    """Flies n drones between random waypoints. `step` covers dt_s using 5 ms substeps.

    Call `env.step(dt_s)` first, then `step(dt_s, alive)` with the same dt_s. Drones that are not
    alive lose thrust and fall; they stay where they land.
    """

    def __init__(self, classes: list[str], pos_xy: np.ndarray, env: Environment,
                 rng: np.random.Generator, params: dict | None = None):
        table = {c: {**COMMON_DEFAULTS, **v} for c, v in CLASS_DEFAULTS.items()}
        self._p = p = class_values(classes, table, params)
        self.env, self.n = env, len(classes)
        self._rng = np.random.default_rng(int(rng.integers(2**63)))
        pos_xy = np.asarray(pos_xy, dtype=float).reshape(self.n, 2)
        self._alt_offset = self._rng.uniform(-1, 1, self.n) * p["altitude_spread_m"]
        self._plan_altitude()

        self.pos = np.column_stack([pos_xy, self._target_z(pos_xy[:, 0], pos_xy[:, 1])])
        self.vel = np.zeros((self.n, 3))
        self._yaw_sp = self._rng.uniform(-np.pi, np.pi, self.n)
        self.quat = np.column_stack([np.cos(self._yaw_sp / 2), np.zeros((self.n, 2)),
                                     np.sin(self._yaw_sp / 2)])
        self.omega = np.zeros((self.n, 3))                       # body rates, rad/s
        self._weight = p["mass_kg"] * G
        self._rotor_n = np.repeat(self._weight[:, None] / 4, 4, axis=1)    # thrust per rotor
        self.rotor_max_n = p["thrust_to_weight"] * self._weight / 4
        self.thrust_scale = np.ones(self.n)    # caller may lower this, e.g. for battery sag
        self._vel_int = np.zeros((self.n, 3))
        self._acc_xy = np.zeros((self.n, 2))   # last horizontal acceleration command
        self._att_int = np.zeros((self.n, 2))  # roll/pitch error integral times gain, rad

        self.auto_waypoints = True             # False: hold `waypoint_xy` as set by the caller
        self.waypoint_xy = np.zeros((self.n, 2))
        self._new_waypoints(np.ones(self.n, dtype=bool))

        self.propulsion_power_w = np.zeros(self.n)
        self.hover_power_w = self.rotor_power_w(self._rotor_n, 0.0, 0.0)
        self._alive = np.ones(self.n, dtype=bool)
        self.exclusion_violations = 0          # new pairs closer than their exclusion distance
        self.ground_contacts = 0               # alive drones that touched terrain (events)
        self.min_separation_m = np.inf         # over the last step, alive airborne pairs
        self._violating: set[tuple[int, int]] = set()
        self._touching = np.zeros(self.n, dtype=bool)

    # --------------------------------------------------------------- planning
    def _plan_altitude(self) -> None:
        """Flight-level grids: smoothed ground, and obstacles widened so climbs start early."""
        area = self.env.area_m
        m = int(np.clip(np.ceil(area / 5.0) + 1, 8, 513))
        axis = np.linspace(0, area, m)
        gx, gy = np.meshgrid(axis, axis)
        h = self.env.terrain_height(np.column_stack([gx.ravel(), gy.ravel()])).reshape(m, m)
        cell = area / (m - 1)
        wide = maximum_filter(h, size=2 * int(np.ceil(25.0 / cell)) + 1)
        self._ground_grid = Grid(gaussian_filter(h, 20.0 / cell, mode="nearest"), area)
        self._obstacle_grid = Grid(gaussian_filter(wide, 5.0 / cell, mode="nearest"), area)

    def _target_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        survey = self._ground_grid(x, y) + self._p["altitude_agl_m"] + self._alt_offset
        return np.maximum(survey, self._obstacle_grid(x, y) + self._p["obstacle_clearance_m"])

    def _new_waypoints(self, which: np.ndarray) -> None:
        k = int(which.sum())
        if k:
            self.waypoint_xy[which] = self._rng.uniform(0.05, 0.95, (k, 2)) * self.env.area_m

    # ------------------------------------------------------------------ power
    def rotor_power_w(self, rotor_n: np.ndarray, climb_mps, edgewise_mps) -> np.ndarray:
        """Electrical power per drone: induced + blade profile + work against axial flow."""
        p, rho = self._p, getattr(self.env, "air_density_kg_m3", 1.225)
        radius = p["rotor_radius_m"][:, None]
        area = np.pi * radius**2
        climb = np.broadcast_to(climb_mps, (self.n,))[:, None]
        edge = np.broadcast_to(edgewise_mps, (self.n,))[:, None]
        vi = induced_velocity(rotor_n, area, rho, climb, edge)
        tip = np.sqrt(np.maximum(rotor_n, 0.0) / (rho * p["thrust_coeff"][:, None] * area))
        profile = p["profile_power_coeff"][:, None] * rho * area * tip * (tip**2 + 4.65 * edge**2)
        axial = rotor_n * (p["induced_factor"][:, None] * vi + climb)
        # No regeneration: a rotor never returns power to the battery.
        return (np.maximum(axial, 0.0) + profile).sum(axis=1) / p["drive_efficiency"]

    def power_breakdown(self) -> dict[str, float]:
        """Means over alive drones: still-air hover requirement, and actual power last step.

        These are alternatives to compare, not parts to add. NaN if no drone is alive.
        """
        a = self._alive
        if not a.any():
            return {"hover_w": float("nan"), "transit_w": float("nan")}
        return {"hover_w": float(self.hover_power_w[a].mean()),
                "transit_w": float(self.propulsion_power_w[a].mean())}

    # ------------------------------------------------------------- separation
    def _avoidance(self, alive: np.ndarray) -> np.ndarray:
        """Velocity correction away from near neighbours, and bookkeeping of violations."""
        push = np.zeros((self.n, 3))
        ids = np.flatnonzero(alive & ~self._touching)
        if len(ids) < 2:
            return push
        reach = 2 * self._p["exclusion_radius_m"].max() + _AVOID_MARGIN_M
        pairs = cKDTree(self.pos[ids]).query_pairs(reach, output_type="ndarray")
        if len(pairs) == 0:
            self._violating.clear()
            return push
        pairs = ids[pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]]
        i, j = pairs[:, 0], pairs[:, 1]
        d = self.pos[i] - self.pos[j]
        dist = np.linalg.norm(d, axis=1)
        unit = d / np.maximum(dist, 1e-6)[:, None]
        unit[dist < 1e-6] = (1.0, 0.0, 0.0)
        limit = self._p["exclusion_radius_m"][i] + self._p["exclusion_radius_m"][j]
        self.min_separation_m = min(self.min_separation_m, float(dist.min()))
        now = {(int(a), int(b)) for a, b in pairs[dist < limit]}
        self.exclusion_violations += len(now - self._violating)
        self._violating = now
        closing = -((self.vel[i] - self.vel[j]) * unit).sum(axis=1)
        gap = dist - limit - _AVOID_LOOKAHEAD_S * np.maximum(closing, 0.0)
        strength = _AVOID_SPEED_MPS * np.clip(1 - gap / _AVOID_MARGIN_M, 0, 2)
        # The sideways part (both turn right) stops head-on pairs from simply stalling.
        side = np.column_stack([unit[:, 1], -unit[:, 0], np.zeros(len(unit))])
        move = strength[:, None] * (unit + 0.7 * side)
        np.add.at(push, i, move)
        np.add.at(push, j, -move)
        return push

    # ------------------------------------------------------------------- step
    def step(self, dt_s: float, alive: np.ndarray | None = None) -> None:
        alive = np.ones(self.n, bool) if alive is None else np.asarray(alive, dtype=bool).copy()
        self._alive = alive
        if dt_s <= 0:
            return
        self.min_separation_m = np.inf
        outer = max(1, int(np.ceil(dt_s / (INNER_DT_S * OUTER_EVERY) - 1e-9)))
        h_outer = dt_s / outer
        energy = np.zeros(self.n)
        for k in range(outer):
            energy += h_outer * self._outer_step(h_outer, (k + 0.5) * h_outer, alive)
        self.propulsion_power_w = energy / dt_s

    def _outer_step(self, h: float, offset_s: float, alive: np.ndarray) -> np.ndarray:
        p, pos, vel = self._p, self.pos, self.vel
        wind = self.env.wind_at(pos, offset_s)
        ground = self.env.terrain_height(pos[:, :2])

        # --- position loop: waypoint -> velocity -> acceleration
        to_wp = self.waypoint_xy - pos[:, :2]
        gap = np.hypot(to_wp[:, 0], to_wp[:, 1])
        if self.auto_waypoints:
            reached = alive & (gap < p["waypoint_radius_m"])
            if reached.any():
                self._new_waypoints(reached)
                to_wp = self.waypoint_xy - pos[:, :2]
                gap = np.hypot(to_wp[:, 0], to_wp[:, 1])
        speed = np.minimum(p["pos_gain_per_s"] * gap, p["cruise_mps"])
        v_ref = np.empty((self.n, 3))
        v_ref[:, :2] = to_wp * (speed / np.maximum(gap, 1e-6))[:, None]
        dz = self._target_z(pos[:, 0], pos[:, 1]) - pos[:, 2]
        v_ref[:, 2] = p["pos_gain_per_s"] * dz
        v_ref += self._avoidance(alive)
        v_ref[:, 2] = np.clip(v_ref[:, 2], -p["descent_mps"], p["climb_mps"])
        err = v_ref - vel
        acc = p["vel_gain_per_s"][:, None] * err + self._vel_int
        horizontal = np.hypot(acc[:, 0], acc[:, 1])
        limited = horizontal > p["accel_max_mps2"]
        acc[:, :2] *= np.minimum(1.0, p["accel_max_mps2"] / np.maximum(horizontal, 1e-9))[:, None]
        slew = acc[:, :2] - self._acc_xy
        size = np.hypot(slew[:, 0], slew[:, 1])
        slew *= np.minimum(1.0, p["jerk_max_mps3"] * h / np.maximum(size, 1e-9))[:, None]
        self._acc_xy = acc[:, :2] = self._acc_xy + slew
        # Anti-windup: integrate only while the command is not limited.
        gain = np.where(limited | ~alive, 0.0, p["vel_int_gain_per_s2"] * h)
        self._vel_int = np.clip(self._vel_int + gain[:, None] * err, -7.0, 7.0)
        up = np.maximum(acc[:, 2] + G, 0.3 * G)
        horizontal = np.hypot(acc[:, 0], acc[:, 1])
        tilt_scale = np.minimum(1.0, up * np.tan(np.deg2rad(p["tilt_max_deg"]))
                                / np.maximum(horizontal, 1e-9))
        force = p["mass_kg"][:, None] * np.column_stack(
            [acc[:, 0] * tilt_scale, acc[:, 1] * tilt_scale, up])

        # --- desired attitude: tilt towards the force, then yaw towards the waypoint (slew limited)
        course = np.arctan2(to_wp[:, 1], to_wp[:, 0])
        turn = np.where(gap > 2.0, (course - self._yaw_sp + np.pi) % (2 * np.pi) - np.pi, 0.0)
        self._yaw_sp = self._yaw_sp + np.clip(turn, -0.8 * h, 0.8 * h)
        bx, by, bz = (force / np.linalg.norm(force, axis=1, keepdims=True)).T
        s = np.sqrt(2 * (1 + bz))
        tw, tx, ty = (1 + bz) / s, -by / s, bx / s
        cy, sy = np.cos(self._yaw_sp / 2), np.sin(self._yaw_sp / 2)
        desired = (tw * cy, tx * cy + ty * sy, ty * cy - tx * sy, tw * sy)

        air_speed_axial, edgewise = self._fly(h, force, desired, wind, ground, alive)
        return np.where(alive, self.rotor_power_w(self._rotor_n, air_speed_axial, edgewise), 0.0)

    def _fly(self, h_outer, force, desired, wind, ground, alive):
        """Inner loop: attitude control, mixer, motor lag and rigid-body integration."""
        p, h = self._p, h_outer / OUTER_EVERY
        m, jxy, jz = p["mass_kg"], p["inertia_xy_kg_m2"], p["inertia_z_kg_m2"]
        rho = getattr(self.env, "air_density_kg_m3", 1.225)
        arm, radius, bw = p["arm_m"], p["rotor_radius_m"], p["attitude_bw_rad_s"]
        yaw_bw = 0.35 * bw                            # yaw authority is small
        # Rotor torque / thrust at hover inflow: Q/T = (CP/CT) R
        cp = p["induced_factor"] * p["thrust_coeff"]**1.5 / np.sqrt(2) + p["profile_power_coeff"]
        torque_ratio = cp / p["thrust_coeff"] * radius
        t_max = self.rotor_max_n * self.thrust_scale * alive
        t_min = 0.03 * t_max
        lag = np.exp(-h / p["motor_tau_s"])
        spin_decay = 1 / (1 + h * p["rot_damping_per_s"])
        dw, dx, dy, dz = desired
        fx, fy, fz = force.T
        x, y, z = self.pos.T.copy()
        vx, vy, vz = self.vel.T.copy()
        qw, qx, qy, qz = self.quat.T.copy()
        p_, q_, r_ = self.omega.T.copy()
        ix, iy = self._att_int.T.copy()
        int_gain = h * p["att_int_gain"] * bw * alive
        rotor = self._rotor_n
        wx, wy, wz = wind.T
        # Cheeseman-Bennett ground effect, rotor height limited to half a radius
        height = np.maximum(z - ground, 0.5 * radius)
        ground_gain = 1 / (1 - (radius / (4 * height))**2)

        for _ in range(OUTER_EVERY):
            b3x, b3y, b3z = 2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx**2 + qy**2)
            # --- attitude PD on the quaternion error conj(desired) * q
            ew = dw * qw + dx * qx + dy * qy + dz * qz
            sign = np.where(ew < 0, -2.0, 2.0)
            ex = sign * (dw * qx - dx * qw - dy * qz + dz * qy)
            ey = sign * (dw * qy + dx * qz - dy * qw - dz * qx)
            ez = sign * (dw * qz - dx * qy + dy * qx - dz * qw)
            # Integrate small errors only, so large manoeuvres do not wind the trim up.
            gain = int_gain * (ex**2 + ey**2 < 0.15**2)
            ix = np.minimum(np.maximum(ix + gain * ex, -0.3), 0.3)
            iy = np.minimum(np.maximum(iy + gain * ey, -0.3), 0.3)
            tau_x = jxy * (-bw**2 * (ex + ix) - 1.8 * bw * p_) + (jz - jxy) * q_ * r_
            tau_y = jxy * (-bw**2 * (ey + iy) - 1.8 * bw * q_) + (jxy - jz) * p_ * r_
            tau_z = jz * (-yaw_bw**2 * ez - 1.8 * yaw_bw * r_)

            # --- mixer: roll/pitch first, then total thrust, yaw limited to a small share
            yaw = np.clip(tau_z / (4 * torque_ratio), -0.12 * t_max, 0.12 * t_max)
            delta = (np.outer(tau_x / (4 * arm), 2 * _ROTOR_Y) - np.outer(tau_y / (4 * arm), 2 * _ROTOR_X)
                     + yaw[:, None] * _ROTOR_SPIN)
            hi, lo = delta.max(axis=1), delta.min(axis=1)
            fit = np.minimum(1.0, (t_max - t_min) / np.maximum(hi - lo, 1e-9))
            base = np.maximum(fx * b3x + fy * b3y + fz * b3z, 0.0) / 4
            base = np.minimum(np.maximum(base, t_min - fit * lo), t_max - fit * hi)
            command = np.minimum(np.maximum(base[:, None] + fit[:, None] * delta, t_min[:, None]),
                                 t_max[:, None])
            rotor = command + (rotor - command) * lag[:, None]

            # --- forces
            thrust = rotor.sum(axis=1) * ground_gain
            ux, uy, uz = vx - wx, vy - wy, vz - wz            # velocity through the air
            axial = ux * b3x + uy * b3y + uz * b3z
            speed = np.sqrt(ux**2 + uy**2 + uz**2)
            quad = 0.5 * rho * p["drag_area_m2"] * speed
            lin = p["drag_linear_kg_s"] * alive               # rotor drag acts in the rotor plane
            dfx = -quad * ux - lin * (ux - axial * b3x)
            dfy = -quad * uy - lin * (uy - axial * b3y)
            dfz = -quad * uz - lin * (uz - axial * b3z)
            ax, ay = (thrust * b3x + dfx) / m, (thrust * b3y + dfy) / m
            az = (thrust * b3z + dfz) / m - G

            # --- torques: rotors, plus drag acting above the centre of mass (body axes)
            cop = p["cop_offset_m"]
            b1x, b1y, b1z = 1 - 2 * (qy**2 + qz**2), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)
            b2x, b2y, b2z = 2 * (qx * qy - qw * qz), 1 - 2 * (qx**2 + qz**2), 2 * (qy * qz + qw * qx)
            drag_b1 = dfx * b1x + dfy * b1y + dfz * b1z
            drag_b2 = dfx * b2x + dfy * b2y + dfz * b2z
            mx = arm * (rotor @ _ROTOR_Y) - cop * drag_b2
            my = -arm * (rotor @ _ROTOR_X) + cop * drag_b1
            mz = torque_ratio * (rotor @ _ROTOR_SPIN)
            p_new = (p_ + h * (mx - (jz - jxy) * q_ * r_) / jxy) * spin_decay
            q_new = (q_ + h * (my - (jxy - jz) * p_ * r_) / jxy) * spin_decay
            r_ = (r_ + h * mz / jz) * spin_decay
            p_, q_ = p_new, q_new

            # --- integrate: trapezoidal position, exponential-map attitude
            nvx, nvy, nvz = vx + h * ax, vy + h * ay, vz + h * az
            x, y, z = x + h * (vx + nvx) / 2, y + h * (vy + nvy) / 2, z + h * (vz + nvz) / 2
            vx, vy, vz = nvx, nvy, nvz
            hx, hy, hz = 0.5 * h * p_, 0.5 * h * q_, 0.5 * h * r_
            a2 = hx**2 + hy**2 + hz**2
            c, sc = 1 - a2 / 2 + a2**2 / 24, 1 - a2 / 6 + a2**2 / 120
            hx, hy, hz = sc * hx, sc * hy, sc * hz
            qw, qx, qy, qz = (c * qw - qx * hx - qy * hy - qz * hz, c * qx + qw * hx + qy * hz - qz * hy,
                              c * qy + qw * hy - qx * hz + qz * hx, c * qz + qw * hz + qx * hy - qy * hx)
            norm = 1 / np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
            qw, qx, qy, qz = qw * norm, qx * norm, qy * norm, qz * norm

        landed = (self._touching & ~alive)[:, None]           # wreckage does not move again
        self.pos = np.where(landed, self.pos, np.column_stack([x, y, z]))
        self.vel = np.where(landed, 0.0, np.column_stack([vx, vy, vz]))
        self.quat = np.where(landed, self.quat, np.column_stack([qw, qx, qy, qz]))
        self.omega = np.where(landed, 0.0, np.column_stack([p_, q_, r_]))
        self._att_int = np.column_stack([ix, iy])
        self._rotor_n = rotor
        self._ground_contact(alive)
        return axial, np.sqrt(np.maximum(speed**2 - axial**2, 0.0))

    def _ground_contact(self, alive: np.ndarray) -> None:
        """Inelastic contact: a drone at ground level stops there."""
        floor = self.env.terrain_height(self.pos[:, :2])
        hit = self.pos[:, 2] <= floor
        if hit.any():
            self.pos[hit, 2] = floor[hit]
            self.vel[hit, :2] = 0.0
            self.vel[hit, 2] = np.maximum(self.vel[hit, 2], 0.0)
            self.omega[hit] = 0.0
            self.ground_contacts += int((hit & alive & ~self._touching).sum())
        self._touching = hit
