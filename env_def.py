import os
import math
import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces

WIDTH, HEIGHT = 700, 700
TOP_BAR_HEIGHT = 104
WINDOW_HEIGHT = HEIGHT + TOP_BAR_HEIGHT
BORDER_THICKNESS = 18
FPS = 60

BG_COLOR = (46, 50, 56)
TOP_BAR_COLOR = (28, 31, 36)
PANEL_BORDER_COLOR = (52, 57, 66)
WALL_COLOR = (95, 100, 108)
WALL_INNER_TRIM = (65, 70, 78)
AGENT_COLOR = (35, 145, 225)
HEADING_COLOR = (100, 240, 255)
OBSTACLE_FILL = (155, 65, 65)
OBSTACLE_OUTLINE = (210, 105, 105)
STATIC_OBSTACLE_FILL = (115, 125, 140)
STATIC_OBSTACLE_OUTLINE = (180, 195, 215)
GOAL_COLOR = (45, 200, 70)
RAY_ACTIVE = (235, 175, 50)
RAY_FAINT = (110, 60, 60)

NUM_RAYS = 18
RENDER_RAY_STRIDE = 1
MAX_LIDAR_RANGE = 450.0
AGENT_RADIUS = 16
OBSTACLE_RADIUS = 28
STATIC_OBSTACLE_RADIUS = 24
GOAL_RADIUS = 24
MAX_LINEAR_SPEED = 4.0
MAX_ANGULAR_SPEED = 0.08
OBSTACLE_MIN_SPEED = 0.8
OBSTACLE_MAX_SPEED = 2.0
MAX_DYNAMIC_OBSTACLES = 15
MAX_STEPS = 500
MAX_ARENA_DIAG = math.hypot(WIDTH, HEIGHT)


class LidarNavEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        render_mode=None,
        randomize=True,
        num_dynamic_obstacles=6,
        randomize_obstacles=True,
        dynamic_obstacles=True,
        static_obstacles=None,
        robot_sprite_path="robot_sprite.png",
        obstacle_sprite_path="obstacle_sprite.png",
        goal_sprite_path="goal_sprite.png",
        floor_texture_path="indoor_floor.png",
    ):
        super().__init__()
        self.render_mode = render_mode
        self.randomize = randomize
        self.num_dynamic_obstacles = int(max(0, min(MAX_DYNAMIC_OBSTACLES, num_dynamic_obstacles)))
        self.randomize_obstacles = randomize_obstacles
        self.dynamic_obstacles = dynamic_obstacles
        self.static_obstacles = [list(pt) for pt in static_obstacles] if static_obstacles else []
        self.robot_sprite_path = robot_sprite_path
        self.obstacle_sprite_path = obstacle_sprite_path
        self.goal_sprite_path = goal_sprite_path
        self.floor_texture_path = floor_texture_path

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # 18 LiDAR rays [0, 1] + normalized goal distance [0, 1] + relative goal heading [-1, 1] (20-D total)
        obs_dim = NUM_RAYS + 2
        low_bounds = np.zeros(obs_dim, dtype=np.float32)
        low_bounds[-1] = -1.0
        high_bounds = np.ones(obs_dim, dtype=np.float32)

        self.observation_space = spaces.Box(
            low=low_bounds, high=high_bounds, shape=(obs_dim,), dtype=np.float32
        )

        self.screen = None
        self.clock = None
        self.font = None
        self.floor_surface = None
        self.robot_surface = None
        self.obstacle_surface = None
        self.goal_surface = None

        self.agent_pos = [WIDTH * 0.5, HEIGHT * 0.36]
        self.agent_angle = math.pi * 1.08
        self.goal_pos = [WIDTH - 85.0, HEIGHT - 85.0]
        self.obstacles = []
        self.obstacle_velocities = []
        self.obstacle_angles = []
        self.lidar_distances = np.zeros(NUM_RAYS, dtype=np.float32)
        self.lidar_endpoints = np.zeros((NUM_RAYS, 2), dtype=np.float32)
        self.lidar_hits = np.zeros(NUM_RAYS, dtype=bool)
        self.prev_goal_dist = 0.0
        self.steps = 0
        self.status_text = "TRAINING"

    def launch_builder(self):
        pygame.init()
        screen = pygame.display.set_mode((WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Arena Builder - Static & Dynamic Obstacle Controls")
        clock = pygame.time.Clock()
        font_bold = pygame.font.SysFont("sans-serif", 15, bold=True)
        font_reg = pygame.font.SysFont("sans-serif", 13)

        self._load_assets()
        self._fixed_agent_and_goal()
        self._preview_builder_obstacles()

        clear_btn = pygame.Rect(WIDTH - 285, 8, 105, 34)
        start_btn = pygame.Rect(WIDTH - 172, 8, 158, 34)

        dec_btn = pygame.Rect(148, 56, 30, 32)
        inc_btn = pygame.Rect(216, 56, 30, 32)
        move_btn = pygame.Rect(262, 56, 130, 32)
        rand_btn = pygame.Rect(402, 56, 156, 32)
        reshuffle_btn = pygame.Rect(568, 56, 118, 32)

        building = True
        while building:
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit("Setup window closed before starting training.")
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        building = False
                    elif event.key == pygame.K_c:
                        self.static_obstacles.clear()
                    elif event.key == pygame.K_UP:
                        self.num_dynamic_obstacles = min(MAX_DYNAMIC_OBSTACLES, self.num_dynamic_obstacles + 1)
                        self._preview_builder_obstacles()
                    elif event.key == pygame.K_DOWN:
                        self.num_dynamic_obstacles = max(0, self.num_dynamic_obstacles - 1)
                        self._preview_builder_obstacles()
                    elif event.key == pygame.K_m:
                        self.dynamic_obstacles = not self.dynamic_obstacles
                    elif event.key == pygame.K_r:
                        self.randomize_obstacles = not self.randomize_obstacles
                        self._preview_builder_obstacles()
                    elif event.key == pygame.K_g:
                        self._preview_builder_obstacles()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = event.pos
                    if event.button == 1:
                        if start_btn.collidepoint(mx, my):
                            building = False
                        elif clear_btn.collidepoint(mx, my):
                            self.static_obstacles.clear()
                        elif dec_btn.collidepoint(mx, my):
                            self.num_dynamic_obstacles = max(0, self.num_dynamic_obstacles - 1)
                            self._preview_builder_obstacles()
                        elif inc_btn.collidepoint(mx, my):
                            self.num_dynamic_obstacles = min(MAX_DYNAMIC_OBSTACLES, self.num_dynamic_obstacles + 1)
                            self._preview_builder_obstacles()
                        elif move_btn.collidepoint(mx, my):
                            self.dynamic_obstacles = not self.dynamic_obstacles
                        elif rand_btn.collidepoint(mx, my):
                            self.randomize_obstacles = not self.randomize_obstacles
                            self._preview_builder_obstacles()
                        elif reshuffle_btn.collidepoint(mx, my):
                            self._preview_builder_obstacles()
                        elif my > TOP_BAR_HEIGHT:
                            ay = my - TOP_BAR_HEIGHT
                            min_b = BORDER_THICKNESS + STATIC_OBSTACLE_RADIUS
                            max_bx = WIDTH - BORDER_THICKNESS - STATIC_OBSTACLE_RADIUS
                            max_by = HEIGHT - BORDER_THICKNESS - STATIC_OBSTACLE_RADIUS
                            if min_b <= mx <= max_bx and min_b <= ay <= max_by:
                                if (
                                    math.hypot(mx - self.agent_pos[0], ay - self.agent_pos[1]) > 55
                                    and math.hypot(mx - self.goal_pos[0], ay - self.goal_pos[1]) > 55
                                ):
                                    self.static_obstacles.append([float(mx), float(ay)])
                                    self._preview_builder_obstacles()
                    elif event.button == 3 and my > TOP_BAR_HEIGHT:
                        ay = my - TOP_BAR_HEIGHT
                        for i in range(len(self.static_obstacles) - 1, -1, -1):
                            sx, sy = self.static_obstacles[i]
                            if math.hypot(mx - sx, ay - sy) <= STATIC_OBSTACLE_RADIUS + 6:
                                self.static_obstacles.pop(i)
                                break

            if self.dynamic_obstacles:
                self._update_obstacles()

            self._cast_lidar()

            screen.fill(TOP_BAR_COLOR)
            pygame.draw.line(screen, PANEL_BORDER_COLOR, (0, 48), (WIDTH, 48), 1)
            pygame.draw.line(screen, PANEL_BORDER_COLOR, (0, TOP_BAR_HEIGHT - 1), (WIDTH, TOP_BAR_HEIGHT - 1), 2)

            hint_surf = font_reg.render(
                f"L-Click: Add Static ({len(self.static_obstacles)}) | R-Click: Remove",
                True,
                (210, 215, 225),
            )
            screen.blit(hint_surf, (14, 17))

            self._draw_button(
                screen, clear_btn, "CLEAR STATIC", font_bold,
                (155, 65, 65) if clear_btn.collidepoint(mouse_pos) else (115, 50, 50)
            )
            self._draw_button(
                screen, start_btn, "START TRAINING", font_bold,
                (45, 205, 85) if start_btn.collidepoint(mouse_pos) else (35, 165, 70)
            )

            dyn_label = font_reg.render("Dynamic Obstacles:", True, (210, 215, 225))
            screen.blit(dyn_label, (14, 64))

            self._draw_button(
                screen, dec_btn, "-", font_bold,
                (80, 90, 105) if dec_btn.collidepoint(mouse_pos) else (58, 65, 76)
            )
            count_surf = font_bold.render(str(self.num_dynamic_obstacles), True, (255, 255, 255))
            screen.blit(count_surf, count_surf.get_rect(center=(197, 72)))
            self._draw_button(
                screen, inc_btn, "+", font_bold,
                (80, 90, 105) if inc_btn.collidepoint(mouse_pos) else (58, 65, 76)
            )

            move_color = (40, 140, 195) if self.dynamic_obstacles else (70, 75, 85)
            self._draw_button(
                screen, move_btn, f"MOVE: {'ON' if self.dynamic_obstacles else 'OFF'}", font_bold, move_color
            )

            rand_color = (165, 115, 40) if self.randomize_obstacles else (70, 75, 85)
            self._draw_button(
                screen, rand_btn, f"RAND POS: {'ON' if self.randomize_obstacles else 'OFF'}", font_bold, rand_color
            )

            self._draw_button(
                screen, reshuffle_btn, "RESHUFFLE", font_bold,
                (80, 90, 105) if reshuffle_btn.collidepoint(mouse_pos) else (58, 65, 76)
            )

            arena_surf = pygame.Surface((WIDTH, HEIGHT))
            self._draw_arena_to_surface(arena_surf)

            mx, my = mouse_pos
            if my > TOP_BAR_HEIGHT:
                ay = my - TOP_BAR_HEIGHT
                pygame.draw.circle(
                    arena_surf, (190, 210, 235), (mx, ay), STATIC_OBSTACLE_RADIUS, 2
                )

            screen.blit(arena_surf, (0, TOP_BAR_HEIGHT))
            pygame.display.flip()
            clock.tick(FPS)

        pygame.quit()
        self.screen = None
        return {
            "static_obstacles": [list(pt) for pt in self.static_obstacles],
            "num_dynamic_obstacles": self.num_dynamic_obstacles,
            "dynamic_obstacles": self.dynamic_obstacles,
            "randomize_obstacles": self.randomize_obstacles,
        }

    @staticmethod
    def _draw_button(surface, rect, text, font, bg_color):
        pygame.draw.rect(surface, bg_color, rect, border_radius=6)
        pygame.draw.rect(surface, (140, 150, 165), rect, 1, border_radius=6)
        txt_surf = font.render(text, True, (255, 255, 255))
        surface.blit(txt_surf, txt_surf.get_rect(center=rect.center))

    def _preview_builder_obstacles(self):
        if self.np_random is None:
            self.np_random = np.random.default_rng()
        if self.randomize_obstacles:
            self._randomize_obstacles()
        else:
            self._fixed_obstacles()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        if self.randomize:
            self._randomize_agent_and_goal()
        else:
            self._fixed_agent_and_goal()

        if self.randomize_obstacles:
            self._randomize_obstacles()
        else:
            self._fixed_obstacles()

        self._cast_lidar()
        self.prev_goal_dist = math.hypot(
            self.goal_pos[0] - self.agent_pos[0],
            self.goal_pos[1] - self.agent_pos[1],
        )

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {}

    def _overlaps_static(self, x, y, clearance):
        return any(
            math.hypot(x - sx, y - sy) < (STATIC_OBSTACLE_RADIUS + clearance)
            for sx, sy in self.static_obstacles
        )

    def _fixed_agent_and_goal(self):
        self.agent_pos = [WIDTH * 0.5, HEIGHT * 0.36]
        self.agent_angle = math.pi * 1.08
        self.goal_pos = [WIDTH - 85.0, HEIGHT - 85.0]

    def _fixed_obstacles(self):
        base_candidates = [
            [WIDTH * 0.75, HEIGHT * 0.16],
            [WIDTH * 0.39, HEIGHT * 0.28],
            [WIDTH * 0.16, HEIGHT * 0.59],
            [WIDTH * 0.40, HEIGHT * 0.74],
            [WIDTH * 0.57, HEIGHT * 0.71],
            [WIDTH * 0.77, HEIGHT * 0.74],
            [WIDTH * 0.22, HEIGHT * 0.20],
            [WIDTH * 0.80, HEIGHT * 0.44],
            [WIDTH * 0.18, HEIGHT * 0.80],
            [WIDTH * 0.55, HEIGHT * 0.18],
            [WIDTH * 0.30, HEIGHT * 0.48],
            [WIDTH * 0.65, HEIGHT * 0.50],
            [WIDTH * 0.48, HEIGHT * 0.84],
            [WIDTH * 0.82, HEIGHT * 0.30],
            [WIDTH * 0.28, HEIGHT * 0.68],
        ]
        headings = [
            math.radians(210), math.radians(45), math.radians(320),
            math.radians(120), math.radians(260), math.radians(150),
            math.radians(30), math.radians(190), math.radians(340),
            math.radians(95), math.radians(275), math.radians(160),
            math.radians(60), math.radians(235), math.radians(15),
        ]
        speeds = [1.2, 1.5, 1.0, 1.4, 1.1, 1.3, 1.2, 1.4, 1.1, 1.3, 1.0, 1.5, 1.2, 1.3, 1.1]

        self.obstacles = []
        self.obstacle_velocities = []
        self.obstacle_angles = []

        for idx, pt in enumerate(base_candidates):
            if len(self.obstacles) >= self.num_dynamic_obstacles:
                break
            if (
                not self._overlaps_static(pt[0], pt[1], OBSTACLE_RADIUS + 8)
                and math.hypot(pt[0] - self.agent_pos[0], pt[1] - self.agent_pos[1]) > 75
                and math.hypot(pt[0] - self.goal_pos[0], pt[1] - self.goal_pos[1]) > 75
            ):
                self.obstacles.append([float(pt[0]), float(pt[1])])
                h = headings[idx % len(headings)]
                s = speeds[idx % len(speeds)]
                vx, vy = math.cos(h) * s, math.sin(h) * s
                self.obstacle_velocities.append([vx, vy])
                self.obstacle_angles.append(-math.degrees(h) - 90.0)

    def _randomize_agent_and_goal(self):
        margin = BORDER_THICKNESS + 55
        for _ in range(300):
            ax = float(self.np_random.uniform(margin, WIDTH - margin))
            ay = float(self.np_random.uniform(margin, HEIGHT - margin))
            if not self._overlaps_static(ax, ay, AGENT_RADIUS + 20):
                self.agent_pos = [ax, ay]
                break
        else:
            self.agent_pos = [WIDTH * 0.5, HEIGHT * 0.36]

        self.agent_angle = float(self.np_random.uniform(0, 2 * math.pi))

        for _ in range(300):
            gx = float(self.np_random.uniform(margin, WIDTH - margin))
            gy = float(self.np_random.uniform(margin, HEIGHT - margin))
            if (
                math.hypot(gx - self.agent_pos[0], gy - self.agent_pos[1]) > 150
                and not self._overlaps_static(gx, gy, GOAL_RADIUS + 20)
            ):
                self.goal_pos = [gx, gy]
                break
        else:
            self.goal_pos = [WIDTH - 85.0, HEIGHT - 85.0]

    def _randomize_obstacles(self):
        margin = BORDER_THICKNESS + 50
        self.obstacles = []
        self.obstacle_velocities = []
        self.obstacle_angles = []
        attempts = 0
        while len(self.obstacles) < self.num_dynamic_obstacles and attempts < 600:
            attempts += 1
            ox = float(self.np_random.uniform(margin, WIDTH - margin))
            oy = float(self.np_random.uniform(margin, HEIGHT - margin))
            if (
                math.hypot(ox - self.agent_pos[0], oy - self.agent_pos[1]) > 80
                and math.hypot(ox - self.goal_pos[0], oy - self.goal_pos[1]) > 80
                and not self._overlaps_static(ox, oy, OBSTACLE_RADIUS + 10)
            ):
                if all(math.hypot(ox - x, oy - y) > (2 * OBSTACLE_RADIUS + 8) for x, y in self.obstacles):
                    self.obstacles.append([ox, oy])
                    heading = float(self.np_random.uniform(0, 2 * math.pi))
                    speed = float(self.np_random.uniform(OBSTACLE_MIN_SPEED, OBSTACLE_MAX_SPEED))
                    vx = math.cos(heading) * speed
                    vy = math.sin(heading) * speed
                    self.obstacle_velocities.append([vx, vy])
                    self.obstacle_angles.append(-math.degrees(heading) - 90.0)

    def _update_obstacles(self):
        n = len(self.obstacles)
        if n == 0:
            return

        min_bound = BORDER_THICKNESS + OBSTACLE_RADIUS
        max_bound_x = WIDTH - BORDER_THICKNESS - OBSTACLE_RADIUS
        max_bound_y = HEIGHT - BORDER_THICKNESS - OBSTACLE_RADIUS

        for i in range(n):
            ox, oy = self.obstacles[i]
            vx, vy = self.obstacle_velocities[i]

            nx = ox + vx
            ny = oy + vy

            if nx <= min_bound:
                nx = min_bound
                vx = abs(vx)
            elif nx >= max_bound_x:
                nx = max_bound_x
                vx = -abs(vx)

            if ny <= min_bound:
                ny = min_bound
                vy = abs(vy)
            elif ny >= max_bound_y:
                ny = max_bound_y
                vy = -abs(vy)

            min_static_sep = OBSTACLE_RADIUS + STATIC_OBSTACLE_RADIUS
            for sx, sy in self.static_obstacles:
                dx = nx - sx
                dy = ny - sy
                dist = math.hypot(dx, dy)
                if 1e-6 < dist < min_static_sep:
                    unx = dx / dist
                    uny = dy / dist
                    nx = sx + unx * min_static_sep
                    ny = sy + uny * min_static_sep
                    vn = vx * unx + vy * uny
                    if vn < 0:
                        vx -= 2.0 * vn * unx
                        vy -= 2.0 * vn * uny

            self.obstacles[i] = [nx, ny]
            self.obstacle_velocities[i] = [vx, vy]

        min_sep = 2.0 * OBSTACLE_RADIUS
        for i in range(n):
            for j in range(i + 1, n):
                dx = self.obstacles[j][0] - self.obstacles[i][0]
                dy = self.obstacles[j][1] - self.obstacles[i][1]
                dist = math.hypot(dx, dy)
                if 1e-6 < dist < min_sep:
                    nx = dx / dist
                    ny = dy / dist
                    overlap = 0.5 * (min_sep - dist)
                    self.obstacles[i][0] -= nx * overlap
                    self.obstacles[i][1] -= ny * overlap
                    self.obstacles[j][0] += nx * overlap
                    self.obstacles[j][1] += ny * overlap

                    v1x, v1y = self.obstacle_velocities[i]
                    v2x, v2y = self.obstacle_velocities[j]
                    rel_vn = (v1x - v2x) * nx + (v1y - v2y) * ny
                    if rel_vn > 0:
                        self.obstacle_velocities[i] = [v1x - rel_vn * nx, v1y - rel_vn * ny]
                        self.obstacle_velocities[j] = [v2x + rel_vn * nx, v2y + rel_vn * ny]

        for i in range(n):
            vx, vy = self.obstacle_velocities[i]
            if abs(vx) > 1e-5 or abs(vy) > 1e-5:
                self.obstacle_angles[i] = -math.degrees(math.atan2(vy, vx)) - 90.0

    def _cast_lidar(self):
        angles = self.agent_angle + np.linspace(0.0, 2.0 * math.pi, NUM_RAYS, endpoint=False)
        dx = np.cos(angles)
        dy = np.sin(angles)

        min_x, max_x = BORDER_THICKNESS, WIDTH - BORDER_THICKNESS
        min_y, max_y = BORDER_THICKNESS, HEIGHT - BORDER_THICKNESS

        closest_dist = np.full(NUM_RAYS, MAX_LIDAR_RANGE, dtype=np.float32)
        hit = np.zeros(NUM_RAYS, dtype=bool)

        pos_dx = dx > 1e-8
        neg_dx = dx < -1e-8
        t_right = np.where(pos_dx, (max_x - self.agent_pos[0]) / np.where(pos_dx, dx, 1.0), np.inf)
        t_left = np.where(neg_dx, (min_x - self.agent_pos[0]) / np.where(neg_dx, dx, 1.0), np.inf)

        pos_dy = dy > 1e-8
        neg_dy = dy < -1e-8
        t_bottom = np.where(pos_dy, (max_y - self.agent_pos[1]) / np.where(pos_dy, dy, 1.0), np.inf)
        t_top = np.where(neg_dy, (min_y - self.agent_pos[1]) / np.where(neg_dy, dy, 1.0), np.inf)

        wall_t = np.minimum(np.minimum(t_right, t_left), np.minimum(t_bottom, t_top))
        valid_wall = (wall_t > 0.0) & (wall_t < closest_dist)
        closest_dist = np.where(valid_wall, wall_t, closest_dist)
        hit |= valid_wall

        all_circles = [(ox, oy, OBSTACLE_RADIUS) for ox, oy in self.obstacles] + [
            (sx, sy, STATIC_OBSTACLE_RADIUS) for sx, sy in self.static_obstacles
        ]

        for cx, cy, rad in all_circles:
            fx = self.agent_pos[0] - cx
            fy = self.agent_pos[1] - cy
            b = 2.0 * (fx * dx + fy * dy)
            c = (fx * fx + fy * fy) - (rad * rad)
            discriminant = b * b - 4.0 * c

            has_root = discriminant >= 0.0
            sqrt_disc = np.sqrt(np.where(has_root, discriminant, 0.0))
            t1 = np.where(has_root, (-b - sqrt_disc) / 2.0, np.inf)

            valid_obs = has_root & (t1 > 0.0) & (t1 < closest_dist)
            closest_dist = np.where(valid_obs, t1, closest_dist)
            hit |= valid_obs

        end_x = self.agent_pos[0] + dx * closest_dist
        end_y = self.agent_pos[1] + dy * closest_dist

        self.lidar_distances = closest_dist
        self.lidar_endpoints = np.stack([end_x, end_y], axis=-1)
        self.lidar_hits = hit

    def _get_obs(self):
        lidar_norm = self.lidar_distances / MAX_LIDAR_RANGE

        dx = self.goal_pos[0] - self.agent_pos[0]
        dy = self.goal_pos[1] - self.agent_pos[1]
        dist_norm = np.float32(min(1.0, math.hypot(dx, dy) / MAX_ARENA_DIAG))

        goal_world_angle = math.atan2(dy, dx)
        rel_angle = (goal_world_angle - self.agent_angle + math.pi) % (2.0 * math.pi) - math.pi
        angle_norm = np.float32(np.clip(rel_angle / math.pi, -1.0, 1.0))

        return np.concatenate(
            [lidar_norm, np.array([dist_norm, angle_norm], dtype=np.float32)]
        ).astype(np.float32)

    def step(self, action):
        self.steps += 1
        linear_act = float(np.clip(action[0], -1.0, 1.0))
        angular_act = float(np.clip(action[1], -1.0, 1.0))

        linear_vel = ((linear_act + 1.0) / 2.0) * MAX_LINEAR_SPEED
        angular_vel = angular_act * MAX_ANGULAR_SPEED

        self.agent_angle = (self.agent_angle + angular_vel) % (2 * math.pi)
        new_x = self.agent_pos[0] + math.cos(self.agent_angle) * linear_vel
        new_y = self.agent_pos[1] + math.sin(self.agent_angle) * linear_vel

        min_bound = BORDER_THICKNESS + AGENT_RADIUS
        max_bound_x = WIDTH - BORDER_THICKNESS - AGENT_RADIUS
        max_bound_y = HEIGHT - BORDER_THICKNESS - AGENT_RADIUS

        hit_wall = (
            new_x <= min_bound
            or new_x >= max_bound_x
            or new_y <= min_bound
            or new_y >= max_bound_y
        )

        self.agent_pos = [
            max(min_bound, min(max_bound_x, new_x)),
            max(min_bound, min(max_bound_y, new_y)),
        ]

        if self.dynamic_obstacles:
            self._update_obstacles()

        self._cast_lidar()

        hit_dynamic = any(
            math.hypot(self.agent_pos[0] - ox, self.agent_pos[1] - oy)
            < (AGENT_RADIUS + OBSTACLE_RADIUS)
            for ox, oy in self.obstacles
        )
        hit_static = any(
            math.hypot(self.agent_pos[0] - sx, self.agent_pos[1] - sy)
            < (AGENT_RADIUS + STATIC_OBSTACLE_RADIUS)
            for sx, sy in self.static_obstacles
        )

        curr_goal_dist = math.hypot(
            self.goal_pos[0] - self.agent_pos[0],
            self.goal_pos[1] - self.agent_pos[1],
        )
        reached_goal = curr_goal_dist < (AGENT_RADIUS + GOAL_RADIUS)

        terminated = False
        truncated = False
        info = {"is_success": False, "is_collision": False}

        if reached_goal:
            reward = 100.0
            terminated = True
            info["is_success"] = True
        elif hit_dynamic or hit_static or hit_wall:
            reward = -50.0
            terminated = True
            info["is_collision"] = True
        else:
            progress = (self.prev_goal_dist - curr_goal_dist) * 0.25
            reward = progress - 0.05

        self.prev_goal_dist = curr_goal_dist

        if self.steps >= MAX_STEPS and not terminated:
            truncated = True

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, info

    def _resolve_asset(self, path):
        if os.path.exists(path):
            return path
        local_candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        if os.path.exists(local_candidate):
            return local_candidate
        return None

    def _load_assets(self):
        floor_file = self._resolve_asset(self.floor_texture_path)
        if floor_file:
            raw_floor = pygame.image.load(floor_file).convert()
            self.floor_surface = pygame.transform.smoothscale(raw_floor, (WIDTH, HEIGHT))
        else:
            self.floor_surface = pygame.Surface((WIDTH, HEIGHT))
            self.floor_surface.fill(BG_COLOR)
            tile_size = 70
            for y in range(0, HEIGHT, tile_size):
                pygame.draw.line(self.floor_surface, (32, 35, 40), (0, y), (WIDTH, y), 2)
            for x in range(0, WIDTH, tile_size):
                pygame.draw.line(self.floor_surface, (32, 35, 40), (x, 0), (x, HEIGHT), 2)

        robot_file = self._resolve_asset(self.robot_sprite_path)
        if robot_file:
            raw_robot = pygame.image.load(robot_file).convert_alpha()
            orig_w, orig_h = raw_robot.get_size()
            target_h = int(AGENT_RADIUS * 2.4)
            target_w = int(target_h * (orig_w / orig_h))
            self.robot_surface = pygame.transform.smoothscale(raw_robot, (target_w, target_h))

        obs_file = self._resolve_asset(self.obstacle_sprite_path)
        if obs_file:
            raw_obs = pygame.image.load(obs_file).convert_alpha()
            orig_w, orig_h = raw_obs.get_size()
            target_w = int(OBSTACLE_RADIUS * 2.2)
            target_h = int(target_w * (orig_h / orig_w))
            self.obstacle_surface = pygame.transform.smoothscale(raw_obs, (target_w, target_h))

        goal_file = self._resolve_asset(self.goal_sprite_path)
        if goal_file:
            raw_goal = pygame.image.load(goal_file).convert_alpha()
            target_size = int(GOAL_RADIUS * 2.3)
            self.goal_surface = pygame.transform.smoothscale(raw_goal, (target_size, target_size))

    def _draw_arena_to_surface(self, target_surface):
        if self.floor_surface is not None:
            target_surface.blit(self.floor_surface, (0, 0))
        else:
            target_surface.fill(BG_COLOR)

        pygame.draw.rect(target_surface, WALL_COLOR, (0, 0, WIDTH, HEIGHT), BORDER_THICKNESS)
        pygame.draw.rect(
            target_surface,
            WALL_INNER_TRIM,
            (BORDER_THICKNESS, BORDER_THICKNESS, WIDTH - 2 * BORDER_THICKNESS, HEIGHT - 2 * BORDER_THICKNESS),
            2,
        )

        gx, gy = int(self.goal_pos[0]), int(self.goal_pos[1])
        if self.goal_surface is not None:
            goal_rect = self.goal_surface.get_rect(center=(gx, gy))
            target_surface.blit(self.goal_surface, goal_rect)
        else:
            pygame.draw.circle(target_surface, GOAL_COLOR, (gx, gy), GOAL_RADIUS)

        for i in range(0, NUM_RAYS, RENDER_RAY_STRIDE):
            color = RAY_ACTIVE if self.lidar_hits[i] else RAY_FAINT
            end_pos = (float(self.lidar_endpoints[i, 0]), float(self.lidar_endpoints[i, 1]))
            pygame.draw.line(target_surface, color, self.agent_pos, end_pos, 1)

        for sx, sy in self.static_obstacles:
            ix, iy = int(sx), int(sy)
            pygame.draw.circle(target_surface, (28, 30, 35), (ix + 3, iy + 4), STATIC_OBSTACLE_RADIUS)
            pygame.draw.circle(target_surface, STATIC_OBSTACLE_FILL, (ix, iy), STATIC_OBSTACLE_RADIUS)
            pygame.draw.circle(target_surface, STATIC_OBSTACLE_OUTLINE, (ix, iy), STATIC_OBSTACLE_RADIUS, 2)
            pygame.draw.circle(target_surface, (85, 95, 110), (ix, iy), int(STATIC_OBSTACLE_RADIUS * 0.55), 1)

        for idx, (ox, oy) in enumerate(self.obstacles):
            if self.obstacle_surface is not None:
                angle_deg = self.obstacle_angles[idx] if idx < len(self.obstacle_angles) else 0.0
                rotated_obs = pygame.transform.rotate(self.obstacle_surface, angle_deg)
                obs_rect = rotated_obs.get_rect(center=(int(ox), int(oy)))
                target_surface.blit(rotated_obs, obs_rect)
            else:
                pygame.draw.circle(target_surface, OBSTACLE_FILL, (int(ox), int(oy)), OBSTACLE_RADIUS)
                pygame.draw.circle(target_surface, OBSTACLE_OUTLINE, (int(ox), int(oy)), OBSTACLE_RADIUS, 2)

        ax, ay = int(self.agent_pos[0]), int(self.agent_pos[1])
        if self.robot_surface is not None:
            angle_deg = -math.degrees(self.agent_angle)
            rotated = pygame.transform.rotate(self.robot_surface, angle_deg)
            rect = rotated.get_rect(center=(ax, ay))
            target_surface.blit(rotated, rect)
        else:
            pygame.draw.circle(target_surface, AGENT_COLOR, (ax, ay), AGENT_RADIUS)
            hx = ax + math.cos(self.agent_angle) * (AGENT_RADIUS + 6)
            hy = ay + math.sin(self.agent_angle) * (AGENT_RADIUS + 6)
            pygame.draw.line(target_surface, HEADING_COLOR, (ax, ay), (hx, hy), 3)

    def render(self):
        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode((WIDTH, WINDOW_HEIGHT))
                pygame.display.set_caption("18-D LiDAR Navigation - Indoor Environment")
            else:
                self.screen = pygame.Surface((WIDTH, WINDOW_HEIGHT))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("sans-serif", 15, bold=True)
            self._load_assets()

        if self.render_mode == "human":
            pygame.event.pump()

        self.screen.fill(TOP_BAR_COLOR)
        if self.font is not None:
            status_surf = self.font.render(
                f"{self.status_text}  |  Static: {len(self.static_obstacles)}  |  Dynamic: {len(self.obstacles)} (Move={'ON' if self.dynamic_obstacles else 'OFF'}, Rand={'ON' if self.randomize_obstacles else 'OFF'})",
                True,
                (120, 230, 150),
            )
            self.screen.blit(status_surf, (16, 42))

        arena_surf = pygame.Surface((WIDTH, HEIGHT))
        self._draw_arena_to_surface(arena_surf)
        self.screen.blit(arena_surf, (0, TOP_BAR_HEIGHT))

        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        elif self.render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
