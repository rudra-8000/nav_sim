"""
2D Quadruped Navigation Simulation
- Global Planner: A* on fixed obstacle grid (warehouse racks)
- Local Planner: PPO-based RL policy (Pi_local) for dynamic/static obstacle avoidance
- Renderer: Pygame visualization
- Hardware: CUDA-accelerated training via PyTorch + stable-baselines3
"""

import numpy as np
import pygame
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
import heapq
import math
import argparse
import os
import time

# ─── CONSTANTS ───────────────────────────────────────────────────────────────
GRID_W, GRID_H = 40, 30          # logical grid cells
CELL  = 30                        # pixels per cell
WIN_W, WIN_H = GRID_W * CELL, GRID_H * CELL

ROBOT_RADIUS = 0.4               # in grid units
HUMAN_RADIUS = 0.45
BOX_HALF     = 0.4

FPS = 30
MAX_STEPS = 550

# Action: delta velocity added to Pi_g output  (dx, dy) in [-1,1]
ACTION_SCALE = 0.35              # max correction per step (grid units)
BASE_SPEED   = 0.12              # Pi_g follows path at this speed

# Reward shaping
R_GOAL         =  300.0
R_COLLISION    = -150.0
R_STEP         =   -0.05
R_DEVIATION    =   -0.02         # per unit deviation from global path
R_PATH_CLEAR   =    0.075         # rewarded when corridor ahead is clear

N_HUMANS   = 30
N_BOXES    = 10
LIDAR_RAYS = 36
LIDAR_RANGE = 2.0                # grid units

# ─── FIXED WAREHOUSE RACKS (grid cells that are permanently blocked) ──────────
def build_rack_map():
    """Returns a 2-D boolean array: True = rack cell (impassable)."""
    occ = np.zeros((GRID_H, GRID_W), dtype=bool)
    # Vertical rack columns at x = 8,9 | 15,16 | 23,24 | 31,32
    for col_start in [8, 15, 23, 31]:
        for y in range(3, GRID_H - 3):
            # Leave 3-cell gaps for aisles
            if (y % 8) not in (0, 1, 2):
                occ[y, col_start]     = True
                occ[y, col_start + 1] = True
    # Top/bottom walls
    occ[0, :] = True
    occ[GRID_H - 1, :] = True
    occ[:, 0] = True
    occ[:, GRID_W - 1] = True
    return occ

RACK_MAP = build_rack_map()
FREE_CELLS = [(r, c) for r in range(1, GRID_H - 1)
                      for c in range(1, GRID_W - 1)
                      if not RACK_MAP[r, c]]

# ─── A* GLOBAL PLANNER ───────────────────────────────────────────────────────
def heuristic(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def astar(occ, start, goal):
    """A* on grid. start/goal are (row, col) ints."""
    open_heap = []
    heapq.heappush(open_heap, (0, start))
    came_from = {}
    g_score = {start: 0}
    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path
        r, c = current
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            nb = (r + dr, c + dc)
            if 0 <= nb[0] < GRID_H and 0 <= nb[1] < GRID_W and not occ[nb[0], nb[1]]:
                tentative = g_score[current] + math.hypot(dr, dc)
                if tentative < g_score.get(nb, float('inf')):
                    came_from[nb] = current
                    g_score[nb] = tentative
                    f = tentative + heuristic(nb, goal)
                    heapq.heappush(open_heap, (f, nb))
    return None  # no path

def path_to_waypoints(path):
    """Convert grid path to continuous (x,y) waypoints (cell centre coords)."""
    return [(c + 0.5, r + 0.5) for (r, c) in path]

# ─── HELPER: next waypoint direction ─────────────────────────────────────────
def global_velocity(pos, waypoints, wp_idx):
    """Return unit vector toward the nearest upcoming waypoint."""
    while wp_idx < len(waypoints) - 1:
        wp = waypoints[wp_idx]
        if math.hypot(pos[0] - wp[0], pos[1] - wp[1]) < 0.4:
            wp_idx += 1
        else:
            break
    if wp_idx >= len(waypoints):
        wp_idx = len(waypoints) - 1
    wp = waypoints[wp_idx]
    dx, dy = wp[0] - pos[0], wp[1] - pos[1]
    dist = math.hypot(dx, dy) + 1e-8
    return dx / dist, dy / dist, wp_idx

# ─── DYNAMIC HUMAN AGENT ─────────────────────────────────────────────────────
class Human:
    def __init__(self):
        self.reset()

    def reset(self):
        rc = FREE_CELLS[np.random.randint(len(FREE_CELLS))]
        self.pos = np.array([rc[1] + 0.5, rc[0] + 0.5], dtype=np.float32)
        angle = np.random.uniform(0, 2 * math.pi)
        self.vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * 0.06
        self.timer = 0

    def step(self):
        self.timer += 1
        if self.timer > np.random.randint(40, 120):
            angle = np.random.uniform(0, 2 * math.pi)
            self.vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * 0.06
            self.timer = 0
        new_pos = self.pos + self.vel
        # Keep within bounds and avoid racks
        r, c = int(new_pos[1]), int(new_pos[0])
        if 0 <= r < GRID_H and 0 <= c < GRID_W and not RACK_MAP[r, c]:
            self.pos = new_pos
        else:
            angle = np.random.uniform(0, 2 * math.pi)
            self.vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * 0.06

# ─── GYMNASIUM ENVIRONMENT ───────────────────────────────────────────────────
class WarehouseNavEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.rack_map = RACK_MAP.copy()

        # Observation: lidar (LIDAR_RAYS,) + goal_dir(2) + global_vel(2) + robot_vel(2)
        obs_dim = LIDAR_RAYS + 6
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        # Action: correction (dx, dy) added to Pi_g output
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Static boxes (placed once per episode in reset)
        self.boxes = []
        self.humans = [Human() for _ in range(N_HUMANS)]

        # Pygame
        self.screen = None
        self.clock  = None
        if render_mode == "human":
            self._init_pygame()

    def _init_pygame(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("Warehouse Nav – Pi_g + Pi_local")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", 14)

    def _random_free_pos(self):
        while True:
            rc = FREE_CELLS[np.random.randint(len(FREE_CELLS))]
            pos = np.array([rc[1] + 0.5, rc[0] + 0.5], dtype=np.float32)
            # Ensure not overlapping boxes
            if all(math.hypot(pos[0]-b[0], pos[1]-b[1]) > 1.2 for b in self.boxes):
                return pos

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Place static boxes (added to occupancy for A*)
        self.boxes = []
        box_occ = self.rack_map.copy()
        for _ in range(N_BOXES):
            for attempt in range(50):
                rc = FREE_CELLS[np.random.randint(len(FREE_CELLS))]
                bpos = np.array([rc[1]+0.5, rc[0]+0.5], dtype=np.float32)
                if all(math.hypot(bpos[0]-b[0], bpos[1]-b[1]) > 2.0 for b in self.boxes):
                    self.boxes.append(bpos)
                    box_occ[rc[0], rc[1]] = True
                    break
        self.box_occ = box_occ  # A* uses this

        # Robot start & goal
        self.robot_pos = self._random_free_pos()
        self.goal_pos  = self._random_free_pos()
        while math.hypot(self.goal_pos[0]-self.robot_pos[0],
                         self.goal_pos[1]-self.robot_pos[1]) < 8.0:
            self.goal_pos = self._random_free_pos()

        # Plan global path (A* ignores dynamic obstacles)
        sr = int(self.robot_pos[1]); sc = int(self.robot_pos[0])
        gr = int(self.goal_pos[1]);  gc = int(self.goal_pos[0])
        path = astar(self.box_occ, (sr, sc), (gr, gc))
        if path is None:
            path = [(sr, sc), (gr, gc)]
        self.waypoints = path_to_waypoints(path)
        self.wp_idx = 0

        # Reset humans
        for h in self.humans:
            h.reset()

        self.robot_vel = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self.prev_dist  = math.hypot(self.goal_pos[0]-self.robot_pos[0],
                                     self.goal_pos[1]-self.robot_pos[1])
        self.episode_path = [self.robot_pos.copy()]
        return self._get_obs(), {}

    # ── Lidar cast ──
    def _cast_lidar(self):
        readings = np.ones(LIDAR_RAYS, dtype=np.float32)  # normalised 0-1
        for i, angle in enumerate(np.linspace(0, 2*math.pi, LIDAR_RAYS, endpoint=False)):
            dx_u = math.cos(angle); dy_u = math.sin(angle)
            for t in np.linspace(0.1, LIDAR_RANGE, 60):
                px = self.robot_pos[0] + dx_u * t
                py = self.robot_pos[1] + dy_u * t
                ri, ci = int(py), int(px)
                hit = False
                if not (0 <= ri < GRID_H and 0 <= ci < GRID_W):
                    hit = True
                elif self.rack_map[ri, ci]:
                    hit = True
                else:
                    for b in self.boxes:
                        if math.hypot(px-b[0], py-b[1]) < BOX_HALF + 0.1:
                            hit = True; break
                    if not hit:
                        for h in self.humans:
                            if math.hypot(px-h.pos[0], py-h.pos[1]) < HUMAN_RADIUS + 0.1:
                                hit = True; break
                if hit:
                    readings[i] = t / LIDAR_RANGE
                    break
        return readings

    def _get_obs(self):
        lidar = self._cast_lidar()
        # Direction to goal (normalised)
        dg = self.goal_pos - self.robot_pos
        dist = math.hypot(*dg) + 1e-8
        goal_dir = (dg / dist).astype(np.float32)
        # Pi_g velocity direction
        gvx, gvy, self.wp_idx = global_velocity(self.robot_pos, self.waypoints, self.wp_idx)
        gv = np.array([gvx, gvy], dtype=np.float32)
        obs = np.concatenate([lidar, goal_dir, gv, np.clip(self.robot_vel / BASE_SPEED, -1, 1)])
        return obs.astype(np.float32)

    def step(self, action):
        # Pi_g output
        gvx, gvy, self.wp_idx = global_velocity(self.robot_pos, self.waypoints, self.wp_idx)
        base_vel = np.array([gvx * BASE_SPEED, gvy * BASE_SPEED], dtype=np.float32)

        # Pi_local correction (capped)
        correction = np.clip(action, -1, 1).astype(np.float32) * ACTION_SCALE
        self.robot_vel = base_vel + correction
        # Cap total speed
        speed = math.hypot(*self.robot_vel)
        max_speed = BASE_SPEED * 2.5
        if speed > max_speed:
            self.robot_vel *= max_speed / speed

        new_pos = self.robot_pos + self.robot_vel
        # Collision check against racks
        ri, ci = int(new_pos[1]), int(new_pos[0])
        rack_hit = not (0 <= ri < GRID_H and 0 <= ci < GRID_W) or self.rack_map[ri, ci]

        # Collision with boxes
        box_hit = any(math.hypot(new_pos[0]-b[0], new_pos[1]-b[1]) < ROBOT_RADIUS + BOX_HALF
                      for b in self.boxes)
        # Collision with humans
        human_hit = any(math.hypot(new_pos[0]-h.pos[0], new_pos[1]-h.pos[1]) < ROBOT_RADIUS + HUMAN_RADIUS
                        for h in self.humans)

        collision = rack_hit or box_hit or human_hit
        if not collision:
            self.robot_pos = new_pos
        self.episode_path.append(self.robot_pos.copy())

        # Step humans
        for h in self.humans:
            h.step()

        self.step_count += 1
        dist = math.hypot(self.goal_pos[0]-self.robot_pos[0],
                          self.goal_pos[1]-self.robot_pos[1])

        # Deviation from global path
        if self.wp_idx < len(self.waypoints):
            wp = self.waypoints[self.wp_idx]
            dev = math.hypot(self.robot_pos[0]-wp[0], self.robot_pos[1]-wp[1])
        else:
            dev = 0.0

        # Reward
        reward = R_STEP
        reward += (self.prev_dist - dist) * 2.0   # progress reward
        reward -= R_DEVIATION * max(0, dev - 1.0)
        if collision:
            reward += R_COLLISION
        # Min lidar reward (reward being in open space)
        min_lidar = float(np.min(self._cast_lidar()))
        if min_lidar > 0.3:
            reward += R_PATH_CLEAR * min_lidar

        terminated = dist < 0.6
        truncated  = self.step_count >= MAX_STEPS or collision

        if terminated:
            reward += R_GOAL
        self.prev_dist = dist

        info = {"dist_to_goal": dist, "collision": collision, "steps": self.step_count}
        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    # ── Rendering ──
    def render(self):
        if self.screen is None:
            self._init_pygame()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); raise SystemExit

        self.screen.fill((20, 20, 30))

        # Draw rack cells
        for r in range(GRID_H):
            for c in range(GRID_W):
                if RACK_MAP[r, c]:
                    pygame.draw.rect(self.screen, (60, 60, 80),
                                     (c*CELL, r*CELL, CELL, CELL))

        # Draw global path (green)
        if len(self.waypoints) > 1:
            pts = [(int(wx*CELL), int(wy*CELL)) for (wx, wy) in self.waypoints]
            pygame.draw.lines(self.screen, (0, 210, 60), False, pts, 2)

        # Draw actual traversed path (blue)
        if len(self.episode_path) > 1:
            pts = [(int(p[0]*CELL), int(p[1]*CELL)) for p in self.episode_path[-300:]]
            pygame.draw.lines(self.screen, (60, 120, 255), False, pts, 2)

        # Boxes (grey)
        for b in self.boxes:
            bx, by = int(b[0]*CELL), int(b[1]*CELL)
            s = int(BOX_HALF * 2 * CELL)
            pygame.draw.rect(self.screen, (130, 100, 60), (bx-s//2, by-s//2, s, s))

        # Humans (orange circles)
        for h in self.humans:
            hx, hy = int(h.pos[0]*CELL), int(h.pos[1]*CELL)
            pygame.draw.circle(self.screen, (255, 100, 20), (hx, hy), int(HUMAN_RADIUS*CELL))
            # velocity indicator
            ex = hx + int(h.vel[0]*CELL*4)
            ey = hy + int(h.vel[1]*CELL*4)
            pygame.draw.line(self.screen, (255, 200, 50), (hx, hy), (ex, ey), 2)

        # Robot (white dot)
        rx, ry = int(self.robot_pos[0]*CELL), int(self.robot_pos[1]*CELL)
        pygame.draw.circle(self.screen, (255, 255, 255), (rx, ry), int(ROBOT_RADIUS*CELL)+2)
        pygame.draw.circle(self.screen, (80, 180, 255), (rx, ry), int(ROBOT_RADIUS*CELL))

        # Heading arrow
        if math.hypot(*self.robot_vel) > 1e-4:
            ex = rx + int(self.robot_vel[0]*CELL*4)
            ey = ry + int(self.robot_vel[1]*CELL*4)
            pygame.draw.line(self.screen, (80, 180, 255), (rx, ry), (ex, ey), 3)

        # Goal
        gx, gy = int(self.goal_pos[0]*CELL), int(self.goal_pos[1]*CELL)
        pygame.draw.circle(self.screen, (255, 60, 60), (gx, gy), 8, 2)
        pygame.draw.line(self.screen, (255, 60, 60), (gx-6, gy), (gx+6, gy), 2)
        pygame.draw.line(self.screen, (255, 60, 60), (gx, gy-6), (gx, gy+6), 2)

        # HUD
        dist = math.hypot(self.goal_pos[0]-self.robot_pos[0],
                          self.goal_pos[1]-self.robot_pos[1])
        txt = self.font.render(
            f"Steps: {self.step_count}  Dist-to-goal: {dist:.2f}  WP: {self.wp_idx}/{len(self.waypoints)}",
            True, (200, 200, 200))
        self.screen.blit(txt, (8, 6))

        pygame.display.flip()
        self.clock.tick(FPS)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None


# ─── TRAINING ────────────────────────────────────────────────────────────────
def train(total_timesteps=1_000_000, n_envs=8, checkpoint_dir="checkpoints_2"):
    os.makedirs(checkpoint_dir, exist_ok=True)

    def make_env():
        def _init():
            return WarehouseNavEnv(render_mode=None)
        return _init

    vec_env = SubprocVecEnv([make_env() for _ in range(n_envs)])
    vec_env = VecMonitor(vec_env)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    policy_kwargs = dict(
        # net_arch=[dict(pi=[256, 256, 128], vf=[256, 256, 128])],
        net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
        activation_fn=torch.nn.Tanh,
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device="cpu",
        tensorboard_log="./tb_logs/",
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=50_000 // n_envs,
        save_path=checkpoint_dir,
        name_prefix="warehouse_ppo",
    )

    model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)
    model.save(os.path.join(checkpoint_dir, "warehouse_ppo_final"))
    print("Training complete. Model saved.")
    vec_env.close()
    return model


# ─── DEMO / EVAL ─────────────────────────────────────────────────────────────
def run_demo(model_path=None, num_episodes=10):
    env = WarehouseNavEnv(render_mode="human")

    if model_path and os.path.exists(model_path + ".zip"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = PPO.load(model_path, device=device)
        print(f"Loaded model from {model_path}.zip")
    else:
        print("No trained model found — running with RANDOM policy (untrained)")
        model = None

    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        print(f"Episode {ep+1}: reward={total_reward:.1f}  "
              f"dist={info['dist_to_goal']:.2f}  "
              f"collision={info['collision']}  steps={info['steps']}")
    env.close()


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Warehouse Quadruped Nav Sim")
    parser.add_argument("--mode", choices=["train", "demo", "train_then_demo"],
                        default="train_then_demo",
                        help="train | demo | train_then_demo")
    parser.add_argument("--timesteps", type=int, default=1_000_000,
                        help="Total training timesteps")
    parser.add_argument("--n_envs", type=int, default=8,
                        help="Parallel envs for training (uses SubprocVecEnv)")
    parser.add_argument("--model", type=str, default="checkpoints/warehouse_ppo_final",
                        help="Path to saved model (without .zip)")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Demo episodes after training")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.timesteps, args.n_envs)
    elif args.mode == "demo":
        run_demo(args.model, args.episodes)
    elif args.mode == "train_then_demo":
        model = train(args.timesteps, args.n_envs)
        run_demo("checkpoints/warehouse_ppo_final", args.episodes)