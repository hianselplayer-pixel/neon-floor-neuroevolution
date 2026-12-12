"""Exact-physics Python simulator for Don't Trust The Floor: Neon Edition (8 levels)."""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any
import numpy as np

WIDTH = 720
HEIGHT = 380
TOTAL_LEVELS = 8


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float
    trap_drop: bool = False
    dropped: bool = False
    hidden: bool = False
    trigger_x: float = 0.0
    upside_down: bool = False


def rect_hit(ax: float, ay: float, aw: float, ah: float, b: Rect) -> bool:
    return ax < b.x + b.w and ax + aw > b.x and ay < b.y + b.h and ay + ah > b.y


class NeonGameEnv:
    def __init__(self, level_idx: int = 0):
        self.level = level_idx
        self.reset(level_idx)

    def reset(self, level_idx: int = None) -> np.ndarray:
        if level_idx is not None:
            self.level = level_idx
        idx = self.level
        self.px = 46.0
        self.py = 260.0
        self.vx = 0.0
        self.vy = 0.0
        self.pw = 24.0
        self.ph = 24.0
        self.on_ground = False
        self.coyote = 0
        self.facing = 1
        self.can_double_jump = True
        self.on_wall = 0
        self.dash_timer = 0
        self.dash_cooldown = 0
        self.grav_dir = 1
        self.grav_cooldown = 0
        self.prev_jump = False
        self.prev_dash = False

        self.inverted = False
        self.flag_moved = False
        self.ceiling_y = -40.0
        self.steps = 0
        self.done = False
        self.won = False
        self.death_cause = None
        self.wrapped = False
        self.max_x = 46.0
        self.stats = {
            "jumps": 0,
            "double_jumps": 0,
            "wall_jumps": 0,
            "dashes": 0,
            "grav_flips": 0,
        }

        self.platforms: List[Rect] = []
        self.spikes: List[Rect] = []
        self.grav_pads: List[Rect] = []

        if idx == 0:
            self.platforms = [
                Rect(0, 310, 240, 70),
                Rect(240, 310, 120, 70, trap_drop=True),
                Rect(360, 310, 360, 70),
            ]
            self.goal = Rect(520, 274, 26, 36)
            self.goal_run_away = True
        elif idx == 1:
            self.platforms = [
                Rect(0, 310, 190, 70),
                Rect(250, 280, 140, 24),
                Rect(460, 310, 260, 70),
            ]
            self.spikes = [
                Rect(300, 280, 38, 16, hidden=True, trigger_x=255),
                Rect(540, 310, 42, 16, hidden=True, trigger_x=500),
            ]
            self.goal = Rect(650, 274, 26, 36)
            self.goal_run_away = False
        elif idx == 2:
            self.platforms = [
                Rect(0, 310, 210, 70),
                Rect(260, 285, 170, 24),
                Rect(490, 310, 230, 70),
            ]
            self.spikes = [Rect(330, 269, 28, 16, hidden=False)]
            self.goal = Rect(650, 274, 26, 36)
            self.goal_run_away = False
        elif idx == 3:
            self.ceiling_y = 0.0
            self.platforms = [
                Rect(0, 310, 720, 70),
                Rect(580, 180, 26, 130),
            ]
            self.goal = Rect(645, 274, 26, 36)
            self.goal_run_away = False
        elif idx == 4:
            self.platforms = [
                Rect(0, 310, 220, 70),
                Rect(290, 290, 120, 24, trap_drop=True),
                Rect(480, 310, 240, 70),
            ]
            self.goal = Rect(640, 274, 26, 36)
            self.goal_run_away = False
        elif idx == 5:
            self.platforms = [
                Rect(0, 310, 180, 70),
                Rect(350, 295, 90, 22, trap_drop=True),
                Rect(540, 310, 180, 70),
            ]
            self.spikes = [Rect(585, 294, 28, 16, hidden=False)]
            self.goal = Rect(655, 274, 26, 36)
            self.goal_run_away = False
        elif idx == 6:
            self.platforms = [
                Rect(0, 320, 210, 60),
                Rect(230, 120, 24, 200),
                Rect(340, 190, 24, 150),
                Rect(440, 150, 280, 24),
            ]
            self.spikes = [Rect(254, 364, 466, 16, hidden=False)]
            self.goal = Rect(645, 114, 26, 36)
            self.goal_run_away = False
        else:
            self.platforms = [
                Rect(0, 310, 220, 70),
                Rect(180, 40, 320, 28),
                Rect(480, 310, 240, 70),
            ]
            self.grav_pads = [
                Rect(175, 260, 28, 50),
                Rect(455, 68, 28, 50),
            ]
            self.spikes = [Rect(310, 68, 36, 16, hidden=False, upside_down=True)]
            self.goal = Rect(640, 274, 26, 36)
            self.goal_run_away = False

        return self.get_sensors()

    def get_sensors(self) -> np.ndarray:
        dx_goal = (self.goal.x - self.px) / 720.0
        dy_goal = (self.goal.y - self.py) / 380.0
        look_x = self.px + (self.pw + 18.0 if self.facing > 0 else -18.0)
        ground_ahead = 0.0
        wall_ahead = 0.0
        for p in self.platforms:
            if p.dropped:
                continue
            if p.x <= look_x <= p.x + p.w:
                if self.grav_dir == 1 and self.py + self.ph - 4 <= p.y <= self.py + self.ph + 45:
                    ground_ahead = 1.0
                if self.grav_dir == -1 and self.py - 45 <= p.y + p.h <= self.py + 4:
                    ground_ahead = 1.0
                if self.py + self.ph > p.y + 2 and self.py < p.y + p.h - 2:
                    wall_ahead = 1.0

        nearest_spike_dx = 1.0
        for s in self.spikes:
            if s.hidden:
                continue
            d = (s.x - self.px) / 720.0
            if abs(d) < abs(nearest_spike_dx):
                nearest_spike_dx = d

        pad_dx = 0.0
        if self.grav_pads:
            best = 999.0
            for gp in self.grav_pads:
                d = gp.x - self.px
                if abs(d) < abs(best):
                    best = d
            pad_dx = best / 720.0

        extra = (self.py - self.ceiling_y) / 380.0 if self.level == 3 else pad_dx

        return np.array([
            self.px / 720.0,
            self.py / 380.0,
            self.vx / 12.0,
            self.vy / 12.0,
            dx_goal,
            dy_goal,
            1.0 if self.on_ground else 0.0,
            1.0 if self.can_double_jump else 0.0,
            1.0 if self.dash_cooldown <= 0 else 0.0,
            float(self.on_wall),
            float(self.grav_dir),
            ground_ahead,
            wall_ahead,
            nearest_spike_dx,
            extra,
        ], dtype=np.float32)

    def step(self, left: bool, right: bool, jump: bool, dash: bool) -> Tuple[np.ndarray, bool, bool]:
        if self.done:
            return self.get_sensors(), self.done, self.won

        self.steps += 1
        if self.level == 2 and self.px > 215 and not self.inverted:
            self.inverted = True

        go_l = right if self.inverted else left
        go_r = left if self.inverted else right

        if self.dash_cooldown > 0:
            self.dash_cooldown -= 1
        if self.grav_cooldown > 0:
            self.grav_cooldown -= 1

        jump_pressed = jump and not self.prev_jump
        dash_pressed = dash and not self.prev_dash
        self.prev_jump = jump
        self.prev_dash = dash

        if dash_pressed and self.dash_cooldown <= 0 and self.dash_timer <= 0:
            self.dash_timer = 8
            self.dash_cooldown = 42
            self.vx = self.facing * 11.5
            self.vy = 0.0
            self.stats["dashes"] += 1

        if self.dash_timer > 0:
            self.dash_timer -= 1
            self.vx = self.facing * 11.5
            self.vy = 0.0
        else:
            if go_l:
                self.vx = -4.2
                self.facing = -1
            elif go_r:
                self.vx = 4.2
                self.facing = 1
            else:
                self.vx *= 0.72

            if self.on_ground:
                self.coyote = 6
                self.can_double_jump = True
            elif self.coyote > 0:
                self.coyote -= 1

            if jump_pressed:
                if self.coyote > 0:
                    self.vy = -9.6 * self.grav_dir
                    self.on_ground = False
                    self.coyote = 0
                    self.stats["jumps"] += 1
                elif self.on_wall != 0:
                    self.vx = -self.on_wall * 6.5
                    self.vy = -9.2 * self.grav_dir
                    self.facing = -self.on_wall
                    self.can_double_jump = True
                    self.stats["wall_jumps"] += 1
                elif self.can_double_jump:
                    self.vy = -9.0 * self.grav_dir
                    self.can_double_jump = False
                    self.stats["double_jumps"] += 1

            self.vy += 0.52 * self.grav_dir
            if self.on_wall != 0 and not self.on_ground and self.vy * self.grav_dir > 2.2:
                self.vy = 2.2 * self.grav_dir
            self.vy = max(-12.0, min(12.0, self.vy))

        self.px += self.vx

        if self.level == 3 and self.px < -18:
            self.px = WIDTH - 30.0
            self.wrapped = True
        else:
            self.px = max(0.0, min(WIDTH - self.pw, self.px))

        if self.px > self.max_x:
            self.max_x = self.px

        self.on_wall = 0
        for p in self.platforms:
            if p.dropped:
                continue
            if rect_hit(self.px, self.py, self.pw, self.ph, p):
                if self.vx > 0:
                    self.px = p.x - self.pw
                    self.on_wall = 1
                elif self.vx < 0:
                    self.px = p.x + p.w
                    self.on_wall = -1

        self.py += self.vy
        self.on_ground = False
        for p in self.platforms:
            if p.trap_drop and not p.dropped and self.px + self.pw > p.x + 26 and self.px < p.x + p.w:
                p.dropped = True
            if p.dropped:
                continue
            if rect_hit(self.px, self.py, self.pw, self.ph, p):
                if self.vy > 0:
                    self.py = p.y - self.ph
                    self.vy = 0.0
                    if self.grav_dir == 1:
                        self.on_ground = True
                elif self.vy < 0:
                    self.py = p.y + p.h
                    self.vy = 0.0
                    if self.grav_dir == -1:
                        self.on_ground = True

        for gp in self.grav_pads:
            if self.grav_cooldown <= 0 and rect_hit(self.px, self.py, self.pw, self.ph, gp):
                self.grav_dir *= -1
                self.grav_cooldown = 18
                self.can_double_jump = True
                self.stats["grav_flips"] += 1

        if self.goal_run_away and not self.flag_moved and self.px > 470:
            self.flag_moved = True
            self.goal.x = 668

        if self.level == 3:
            self.ceiling_y += 0.36
            if self.py < self.ceiling_y + 24:
                self.done = True
                self.death_cause = "ceiling"
                return self.get_sensors(), True, False

        for s in self.spikes:
            if s.hidden and self.px + self.pw > s.trigger_x:
                s.hidden = False
                s.y -= 16
            if not s.hidden and rect_hit(self.px, self.py, self.pw, self.ph, s):
                self.done = True
                self.death_cause = "spike"
                return self.get_sensors(), True, False

        if self.py > HEIGHT + 24 or self.py < -40:
            self.done = True
            self.death_cause = "pitfall"
            return self.get_sensors(), True, False

        if rect_hit(self.px, self.py, self.pw, self.ph, self.goal):
            self.done = True
            self.won = True
            return self.get_sensors(), True, True

        return self.get_sensors(), False, False
