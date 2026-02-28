"""
Q-learning 迷宫求解游戏（带UI界面）
作者：CDS524 Assignment 1
功能：智能体在网格迷宫中学习从起点到终点的最短路径。
包含主菜单和游戏演示界面，支持地图选择和动态环境变化。
优化点：UI视觉美化、布局优化、交互反馈增强
"""

import numpy as np
import pygame
import sys
import matplotlib.pyplot as plt
import os
import pickle
from collections import deque

# ==================== 全局样式配置（新增）====================
# 颜色主题
COLORS = {
    "primary": (52, 152, 219),  # 主色调（蓝色）
    "secondary": (46, 204, 113),  # 辅助色（绿色）
    "danger": (231, 76, 60),  # 危险色（红色）
    "warning": (241, 196, 15),  # 警告色（黄色）
    "info": (155, 89, 182),  # 信息色（紫色）
    "light": (245, 245, 247),  # 浅色背景
    "dark": (44, 62, 80),  # 深色文本
    "white": (255, 255, 255),  # 白色
    "black": (0, 0, 0),  # 黑色
    "wall": (120, 84, 55),  # 墙壁颜色（深棕色）
    "wall_light": (142, 107, 78),  # 墙壁高光
    "start": (39, 174, 96),  # 起点颜色
    "goal": (211, 84, 0),  # 终点颜色（橙红）
    "agent": (52, 152, 219),  # 智能体颜色
    "arrow": (241, 196, 15),  # 箭头颜色
}

# 字体配置
FONT_SIZES = {
    "title": 80,
    "subtitle": 48,
    "button_large": 36,
    "button_medium": 30,
    "text_normal": 24,
    "text_small": 20,
}

# 按钮样式
BUTTON_STYLE = {
    "corner_radius": 12,  # 圆角半径
    "border_width": 2,  # 边框宽度
    "hover_scale": 1.05,  # hover缩放比例
    "padding": (20, 15),  # 内边距
}

# ==================== 迷宫地图库 ====================
MAZES = {
    "simple": {
        "name": "Simple Maze",
        "grid": np.array([
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0]
        ]),
        "start": (0, 0),
        "goal": (4, 4)
    },
    "medium": {
        "name": "Medium Maze",
        "grid": np.array([
            [0, 0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1],
            [0, 0, 1, 0, 1, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0]
        ]),
        "start": (0, 0),
        "goal": (5, 5)
    },
    "complex": {
        "name": "Complex Maze",
        "grid": np.array([
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 1, 1, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 1],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0, 0, 1, 0],
            [0, 0, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0]
        ]),
        "start": (0, 0),
        "goal": (7, 7)
    }
}


# ==================== 连通性检查 ====================
def is_reachable(maze, start, goal):
    """使用 BFS 检查从起点到终点是否可达"""
    rows, cols = maze.shape
    visited = np.zeros_like(maze, dtype=bool)
    q = deque()
    q.append(start)
    visited[start] = True
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc] and maze[nr, nc] == 0:
                visited[nr, nc] = True
                q.append((nr, nc))
    return False


# ==================== 迷宫环境 ====================
class MazeEnv:
    def __init__(self, maze, start, goal):
        self.maze = maze
        self.start = start
        self.goal = goal
        self.rows, self.cols = maze.shape
        self.n_states = self.rows * self.cols
        self.n_actions = 4
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def pos_to_state(self, r, c):
        return r * self.cols + c

    def state_to_pos(self, s):
        r = s // self.cols
        c = s % self.cols
        return r, c

    def step(self, state, action):
        r, c = self.state_to_pos(state)
        dr, dc = self.actions[action]
        new_r, new_c = r + dr, c + dc

        if (new_r < 0 or new_r >= self.rows or
                new_c < 0 or new_c >= self.cols or
                self.maze[new_r, new_c] == 1):
            return state, -1.0, False

        new_state = self.pos_to_state(new_r, new_c)
        if (new_r, new_c) == self.goal:
            return new_state, 10.0, True

        return new_state, -0.1, False

    def reset(self):
        return self.pos_to_state(*self.start)

    def randomize_walls(self, change_prob=0.1):
        """随机改变墙壁，保持起点终点可达"""
        rows, cols = self.rows, self.cols
        new_maze = self.maze.copy()
        flip_candidates = []
        for r in range(rows):
            for c in range(cols):
                if (r, c) != self.start and (r, c) != self.goal:
                    flip_candidates.append((r, c))
        np.random.shuffle(flip_candidates)
        changes_made = 0
        for r, c in flip_candidates:
            if np.random.random() < change_prob:
                original = new_maze[r, c]
                new_maze[r, c] = 1 - original
                if is_reachable(new_maze, self.start, self.goal):
                    changes_made += 1
                else:
                    new_maze[r, c] = original
        if changes_made > 0:
            self.maze = new_maze
            print(f"环境已改变：翻转了 {changes_made} 个格子")
            return True
        else:
            print("环境未改变")
            return False


# ==================== Q-learning 智能体 ====================
class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.9,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.Q = np.zeros((n_states, n_actions))

    def choose_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            return np.random.choice(np.where(self.Q[state] == np.max(self.Q[state]))[0])

    def update(self, state, action, reward, next_state, done):
        if done:
            max_next_q = 0
        else:
            max_next_q = np.max(self.Q[next_state])
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon

    def save_q_table(self, filename="q_table.pkl"):
        with open(filename, 'wb') as f:
            pickle.dump(self.Q, f)
        print(f"Q表已保存到 {filename}")

    def load_q_table(self, filename="q_table.pkl"):
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.Q = pickle.load(f)
            print(f"Q表已从 {filename} 加载")
            return True
        else:
            print(f"文件 {filename} 不存在，使用初始Q表")
            return False


# ==================== 训练函数（可选，此处保留但主菜单不调用）====================
def train(env, agent, episodes=1000, render_interval=100, save_best=True, tag="",
          change_interval=None, boost_epsilon=True):
    reward_history = []
    step_history = []
    best_reward = -float('inf')
    best_filename = f"q_table_best_{tag}.pkl" if tag else "q_table_best.pkl"
    final_filename = f"q_table_final_{tag}.pkl" if tag else "q_table_final.pkl"

    for ep in range(episodes):
        if change_interval is not None and ep > 0 and ep % change_interval == 0:
            changed = env.randomize_walls()
            if changed and boost_epsilon:
                old_eps = agent.epsilon
                agent.set_epsilon(0.5)
                print(f"Episode {ep}: 环境改变，探索率从 {old_eps:.3f} 提升至 0.5")

        state = env.reset()
        total_reward = 0
        steps = 0
        done = False

        while not done:
            action = agent.choose_action(state, training=True)
            next_state, reward, done = env.step(state, action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1

        agent.decay_epsilon()
        reward_history.append(total_reward)
        step_history.append(steps)

        if save_best and total_reward > best_reward:
            best_reward = total_reward
            agent.save_q_table(best_filename)

        if (ep + 1) % render_interval == 0:
            avg_reward = np.mean(reward_history[-render_interval:])
            avg_steps = np.mean(step_history[-render_interval:])
            print(
                f"[{tag}] Episode {ep + 1}/{episodes} | Avg Reward: {avg_reward:.2f} | Avg Steps: {avg_steps:.1f} | Epsilon: {agent.epsilon:.3f}")

    agent.save_q_table(final_filename)
    return reward_history, step_history


# ==================== 评估函数 ====================
def evaluate(agent, env, n_episodes=100):
    total_rewards = []
    total_steps = []
    successes = 0

    for _ in range(n_episodes):
        state = env.reset()
        done = False
        steps = 0
        total_reward = 0

        while not done:
            action = agent.choose_action(state, training=False)
            next_state, reward, done = env.step(state, action)
            state = next_state
            total_reward += reward
            steps += 1

        total_rewards.append(total_reward)
        total_steps.append(steps)
        if env.state_to_pos(state) == env.goal:
            successes += 1

    avg_reward = np.mean(total_rewards)
    avg_steps = np.mean(total_steps)
    success_rate = successes / n_episodes * 100
    return avg_reward, avg_steps, success_rate


# ==================== UI辅助函数（优化）====================
def draw_rounded_rect(surface, rect, color, radius=20):
    """绘制圆角矩形"""
    x, y, w, h = rect
    pygame.draw.rect(surface, color, (x + radius, y, w - 2 * radius, h))
    pygame.draw.rect(surface, color, (x, y + radius, w, h - 2 * radius))
    pygame.draw.circle(surface, color, (x + radius, y + radius), radius)
    pygame.draw.circle(surface, color, (x + w - radius, y + radius), radius)
    pygame.draw.circle(surface, color, (x + radius, y + h - radius), radius)
    pygame.draw.circle(surface, color, (x + w - radius, y + h - radius), radius)


def draw_button(screen, rect, text, base_color, hover_color, text_color, font, is_hovered=False):
    """绘制优化后的按钮（支持hover效果、圆角、缩放）"""
    # 处理hover缩放
    if is_hovered:
        scale = BUTTON_STYLE["hover_scale"]
        new_w = rect.width * scale
        new_h = rect.height * scale
        new_x = rect.x - (new_w - rect.width) / 2
        new_y = rect.y - (new_h - rect.height) / 2
        rect = pygame.Rect(new_x, new_y, new_w, new_h)

    # 绘制圆角按钮背景
    draw_rounded_rect(screen, rect, hover_color if is_hovered else base_color, BUTTON_STYLE["corner_radius"])

    # 绘制边框
    border_rect = rect.inflate(BUTTON_STYLE["border_width"] * 2, BUTTON_STYLE["border_width"] * 2)
    pygame.draw.rect(screen, COLORS["dark"], border_rect, BUTTON_STYLE["border_width"],
                     border_radius=BUTTON_STYLE["corner_radius"] + 2)

    # 绘制文本
    text_surf = font.render(text, True, text_color)
    text_rect = text_surf.get_rect(center=rect.center)
    screen.blit(text_surf, text_rect)

    return rect  # 返回实际绘制的矩形（用于hover检测）


def check_button_click(pos, rect, is_hovered):
    """检查按钮点击（兼容hover缩放）"""
    if is_hovered:
        scale = BUTTON_STYLE["hover_scale"]
        new_w = rect.width * scale
        new_h = rect.height * scale
        new_x = rect.x - (new_w - rect.width) / 2
        new_y = rect.y - (new_h - rect.height) / 2
        rect = pygame.Rect(new_x, new_y, new_w, new_h)
    return rect.collidepoint(pos)


def draw_info_panel(screen, pos, width, height, content_lines, font):
    """绘制美化的信息面板"""
    x, y = pos
    # 面板背景
    panel_rect = pygame.Rect(x, y, width, height)
    draw_rounded_rect(screen, panel_rect, COLORS["light"], 10)
    pygame.draw.rect(screen, COLORS["dark"], panel_rect, 1, border_radius=10)

    # 绘制文本
    line_height = 28
    start_y = y + 15
    for i, line in enumerate(content_lines):
        text_surf = font.render(line, True, COLORS["dark"])
        screen.blit(text_surf, (x + 15, start_y + i * line_height))


# ==================== 主菜单（优化）====================
def main_menu():
    pygame.init()
    screen_width, screen_height = 800, 600
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("Q-learning Maze Solver - Main Menu")
    clock = pygame.time.Clock()

    # 字体初始化
    font_title = pygame.font.Font(None, FONT_SIZES["title"])
    font_button_large = pygame.font.Font(None, FONT_SIZES["button_large"])
    font_button_medium = pygame.font.Font(None, FONT_SIZES["button_medium"])

    # 标题样式
    title = "Maze Q-Learning"
    title_surf = font_title.render(title, True, COLORS["primary"])
    title_rect = title_surf.get_rect(center=(screen_width // 2, 100))
    # 标题阴影
    title_shadow = font_title.render(title, True, (200, 200, 200))
    title_shadow_rect = title_shadow.get_rect(center=(screen_width // 2 + 5, 105))

    # 按钮尺寸和位置（优化布局）
    btn_width, btn_height = 320, 70
    btn_spacing = 30
    btn_start_y = screen_height // 2 - (btn_height * 3 + btn_spacing * 2) // 2
    btn_start = pygame.Rect((screen_width - btn_width) // 2, btn_start_y, btn_width, btn_height)
    btn_select_map = pygame.Rect((screen_width - btn_width) // 2, btn_start_y + btn_height + btn_spacing, btn_width,
                                 btn_height)
    btn_quit = pygame.Rect((screen_width - btn_width) // 2, btn_start_y + 2 * (btn_height + btn_spacing), btn_width,
                           btn_height)

    # 地图选择
    map_keys = list(MAZES.keys())
    current_map_index = 0
    current_map_key = map_keys[current_map_index]

    running = True
    while running:
        screen.fill(COLORS["white"])

        # 绘制标题（带阴影）
        screen.blit(title_shadow, title_shadow_rect)
        screen.blit(title_surf, title_rect)

        # 获取鼠标位置（用于hover检测）
        mouse_pos = pygame.mouse.get_pos()
        hover_start = btn_start.collidepoint(mouse_pos)
        hover_map = btn_select_map.collidepoint(mouse_pos)
        hover_quit = btn_quit.collidepoint(mouse_pos)

        # 绘制按钮（带hover效果）
        draw_button(screen, btn_start, "Start Game",
                    COLORS["secondary"], COLORS["start"], COLORS["white"],
                    font_button_large, hover_start)
        map_name = MAZES[current_map_key]['name']
        draw_button(screen, btn_select_map, f"Select Map: {map_name}",
                    COLORS["info"], COLORS["primary"], COLORS["white"],
                    font_button_medium, hover_map)
        draw_button(screen, btn_quit, "Quit",
                    COLORS["danger"], (241, 118, 104), COLORS["white"],
                    font_button_large, hover_quit)

        pygame.display.flip()

        # 事件处理
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.MOUSEBUTTONDOWN:
                pos = pygame.mouse.get_pos()
                if check_button_click(pos, btn_start, hover_start):
                    return current_map_key
                elif check_button_click(pos, btn_select_map, hover_map):
                    current_map_index = (current_map_index + 1) % len(map_keys)
                    current_map_key = map_keys[current_map_index]
                elif check_button_click(pos, btn_quit, hover_quit):
                    return None

        clock.tick(30)


# ==================== 游戏演示界面（优化）====================
def visualize(env, agent, cell_size=70, fps=5, q_table_file=None, return_to_menu=False):
    if q_table_file:
        agent.load_q_table(q_table_file)

    rows, cols = env.rows, env.cols
    # ========== 固定窗口大小 ==========
    FIXED_WIDTH = 900
    FIXED_HEIGHT = 700
    info_height = 150  # 增加高度确保文字完全显示
    button_height = 70
    MARGIN = 20
    # =================================
    # ========== 自适应计算格子大小 ==========
    # 可用绘图区域（信息面板上方）
    avail_width = FIXED_WIDTH - 2 * MARGIN
    avail_height = FIXED_HEIGHT - info_height - button_height - 2 * MARGIN

    # 根据行列数计算最大允许的格子大小
    cell_w = avail_width // cols
    cell_h = avail_height // rows
    cell_size = min(cell_w, cell_h)
    # 设置最小格子大小，避免过小
    MIN_CELL_SIZE = 40
    if cell_size < MIN_CELL_SIZE:
        cell_size = MIN_CELL_SIZE
        print(f"警告：格子大小已设为最小值 {MIN_CELL_SIZE}，可能仍显示不全")

    # 实际网格总尺寸
    grid_width = cell_size * cols
    grid_height = cell_size * rows

    # 计算网格居中偏移量（在可用区域内）
    offset_x = (FIXED_WIDTH - grid_width) // 2
    offset_y = MARGIN + (avail_height - grid_height) // 2
    # ======================================

    screen = pygame.display.set_mode((FIXED_WIDTH, FIXED_HEIGHT))
    pygame.display.set_caption("Q-learning Maze Solver - Game")

    # 字体初始化
    font_normal = pygame.font.Font(None, FONT_SIZES["text_normal"])
    font_small = pygame.font.Font(None, FONT_SIZES["text_small"])
    font_button = pygame.font.Font(None, FONT_SIZES["button_medium"])

    clock = pygame.time.Clock()

    # ========== 计算迷宫居中偏移量 ==========
    grid_width = cols * cell_size
    grid_height = rows * cell_size
    # 信息面板区域高度 info_height，按钮区域高度 button_height，再加上间距
    available_height = FIXED_HEIGHT - info_height - button_height - 20
    offset_x = (FIXED_WIDTH - grid_width) // 2
    offset_y = (available_height - grid_height) // 2
    # 确保偏移量非负（若迷宫太大可能为负，但通常不会）
    offset_x = max(offset_x, 10)  # 至少留10像素边距
    offset_y = max(offset_y, 10)
    # ====================================

    # 按钮位置（基于固定窗口底部）
    btn_y = FIXED_HEIGHT - button_height - 10
    btn_reset_width, btn_reset_height = 160, button_height - 10
    btn_menu_width, btn_menu_height = 220, button_height - 10
    btn_spacing = 20
    total_btn_width = btn_reset_width + btn_menu_width + btn_spacing
    btn_group_start_x = (FIXED_WIDTH - total_btn_width) // 2
    btn_reset = pygame.Rect(btn_group_start_x, btn_y, btn_reset_width, btn_reset_height)
    btn_menu = pygame.Rect(btn_group_start_x + btn_reset_width + btn_spacing, btn_y, btn_menu_width, btn_menu_height)

    env_version = 0
    # ========== 新增：学习模式控制 ==========
    learning_mode = False  # 是否处于学习模式
    consecutive_successes = 0  # 连续成功次数
    SUCCESS_THRESHOLD = 10  # 连续成功阈值，达到后退出学习模式
    original_epsilon = agent.epsilon  # 保存原始探索率（用于学习模式结束后恢复）

    # ======================================
    # ... 后续代码保持不变

    def draw_maze(agent_pos, state, step_count, total_reward):
        screen.fill(COLORS["white"])
        has_q_table = agent.Q is not None

        # 绘制迷宫（优化视觉效果）
        for r in range(rows):
            for c in range(cols):
                rect = pygame.Rect(offset_x + c * cell_size, offset_y + r * cell_size, cell_size, cell_size)
                # 墙壁（渐变效果）
                if env.maze[r, c] == 1:
                    draw_rounded_rect(screen, rect, COLORS["wall"], 5)
                    # 墙壁高光
                    pygame.draw.rect(screen, COLORS["wall_light"], rect, 2, border_radius=5)
                else:
                    # 路径背景
                    pygame.draw.rect(screen, COLORS["light"], rect, border_radius=5)
                    pygame.draw.rect(screen, COLORS["dark"], rect, 1, border_radius=5)

                # 起点
                if (r, c) == env.start:
                    draw_rounded_rect(screen, rect, COLORS["start"], cell_size // 2)
                    text = font_normal.render('S', True, COLORS["white"])
                    text_rect = text.get_rect(center=rect.center)
                    screen.blit(text, text_rect)
                # 终点
                if (r, c) == env.goal:
                    draw_rounded_rect(screen, rect, COLORS["goal"], cell_size // 2)
                    text = font_normal.render('G', True, COLORS["white"])
                    text_rect = text.get_rect(center=rect.center)
                    screen.blit(text, text_rect)

        # 绘制智能体（优化样式）
        agent_r, agent_c = agent_pos
        agent_center = (offset_x + agent_c * cell_size + cell_size // 2,
                        offset_y + agent_r * cell_size + cell_size // 2)
        # 主体圆
        pygame.draw.circle(screen, COLORS["agent"], agent_center, cell_size // 3)
        # 内圈装饰
        pygame.draw.circle(screen, COLORS["white"], agent_center, cell_size // 5)
        # 外圈边框
        pygame.draw.circle(screen, COLORS["dark"], agent_center, cell_size // 3, 2)

        # 最优动作箭头（优化）
        if has_q_table:
            best_action = np.argmax(agent.Q[state])
            arrow_length = cell_size // 2 - 5
            if best_action == 0:  # 上
                end = (agent_center[0], agent_center[1] - arrow_length)
            elif best_action == 1:  # 下
                end = (agent_center[0], agent_center[1] + arrow_length)
            elif best_action == 2:  # 左
                end = (agent_center[0] - arrow_length, agent_center[1])
            else:  # 右
                end = (agent_center[0] + arrow_length, agent_center[1])
            # 绘制箭头线
            pygame.draw.line(screen, COLORS["arrow"], agent_center, end, 4)
            # 箭头头部
            arrow_head_size = 8
            angle = np.arctan2(end[1] - agent_center[1], end[0] - agent_center[0])
            pygame.draw.polygon(screen, COLORS["arrow"], [
                (end[0], end[1]),
                (end[0] - arrow_head_size * np.cos(angle - np.pi / 6),
                 end[1] - arrow_head_size * np.sin(angle - np.pi / 6)),
                (end[0] - arrow_head_size * np.cos(angle + np.pi / 6),
                 end[1] - arrow_head_size * np.sin(angle + np.pi / 6))
            ])

        # 信息面板（优化）
        info_x = 10
        info_y = FIXED_HEIGHT - info_height - button_height - 10
        info_width = FIXED_WIDTH - 20
        info_content = [
            f"Step: {step_count}   Reward: {total_reward:.1f}    State: ({agent_r},{agent_c})    Env Ver: {env_version}",
        ]
        if has_q_table:
            q_values = agent.Q[state]
            info_content.extend([
                f"Q Values: up:{q_values[0]:.1f}  down:{q_values[1]:.1f}  left:{q_values[2]:.1f}  right:{q_values[3]:.1f}",
                f"Best: {['up','down','left','right'][np.argmax(q_values)]}"
            ])
        else:
            info_content.append("(Random Agent - No Q-table)")

        # ========== 新增：学习模式状态显示 ==========
        mode_text = "LEARNING MODE" if learning_mode else "EVALUATION MODE"
        info_content.append(
        f"{mode_text} | ε: {agent.epsilon:.3f} | Consecutive Success: {consecutive_successes}/{SUCCESS_THRESHOLD}")
        # ===========================================

        draw_info_panel(screen, (info_x, info_y), info_width, info_height - 20, info_content, font_small)

        # 绘制按钮（带hover）
        mouse_pos = pygame.mouse.get_pos()
        hover_reset = btn_reset.collidepoint(mouse_pos)
        hover_menu = btn_menu.collidepoint(mouse_pos)

        draw_button(screen, btn_reset, "Reset",
                    COLORS["warning"], (247, 220, 111), COLORS["dark"],
                    font_button, hover_reset)
        draw_button(screen, btn_menu, "Main Menu",
                    COLORS["danger"], (241, 118, 104), COLORS["white"],
                    font_button, hover_menu)

        pygame.display.flip()

    state = env.reset()
    step_count = 0
    total_reward = 0
    done = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    state = env.reset()
                    step_count = 0
                    total_reward = 0
                    done = False
                if event.key == pygame.K_d:
                    changed = env.randomize_walls()
                    if changed:
                        env_version += 1
                        # ========== 新增：环境改变后进入学习模式 ==========
                        learning_mode = True
                        consecutive_successes = 0
                        agent.epsilon = 0.5  # 提高探索率以适应新环境
                        state = env.reset()  # 重置智能体位置
                        step_count = 0
                        total_reward = 0
                        done = False
                        print(f"环境已手动改变，当前版本 {env_version}")

                    # ========== 可选：手动切换学习模式的按键 ==========
                    if event.key == pygame.K_l:
                        learning_mode = not learning_mode
                        if learning_mode:
                            agent.epsilon = 0.5
                            consecutive_successes = 0
                            print("手动进入学习模式")
                        else:
                            agent.epsilon = 0.01  # 恢复低探索率
                            print("退出学习模式")
                        # ================================================

            if event.type == pygame.MOUSEBUTTONDOWN:
                pos = pygame.mouse.get_pos()
                mouse_pos = pygame.mouse.get_pos()
                hover_reset = btn_reset.collidepoint(mouse_pos)
                hover_menu = btn_menu.collidepoint(mouse_pos)

                if check_button_click(pos, btn_reset, hover_reset):
                    state = env.reset()
                    step_count = 0
                    total_reward = 0
                    done = False
                elif check_button_click(pos, btn_menu, hover_menu):
                    if return_to_menu:
                        return True
                    else:
                        return False

        if not done:
            action = agent.choose_action(state, training=learning_mode)
            next_state, reward, done = env.step(state, action)

            if learning_mode:
                agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            step_count += 1

            if done:
                print(f"到达终点！步数: {step_count}, 总奖励: {total_reward:.2f}")
                # ========== 学习模式成功计数 ==========
                if learning_mode:
                    consecutive_successes += 1
                    # 连续成功达到阈值，退出学习模式
                    if consecutive_successes >= SUCCESS_THRESHOLD:
                        learning_mode = False
                        agent.epsilon = 0.01  # 恢复低探索率
                        print(f"连续成功 {SUCCESS_THRESHOLD} 次，学习完成，退出学习模式")
                # ====================================

                pygame.time.wait(2000)
                state = env.reset()
                step_count = 0
                total_reward = 0
                done = False

        agent_pos = env.state_to_pos(state)
        draw_maze(agent_pos, state, step_count, total_reward)
        clock.tick(fps)

    pygame.quit()
    return False


# ==================== 主程序入口 ====================
if __name__ == "__main__":
    pygame.init()
    # 设置pygame字体抗锯齿
    pygame.font.init()
    while True:
        map_key = main_menu()
        if map_key is None:
            break  # 用户退出

        maze_data = MAZES[map_key]
        env = MazeEnv(maze_data["grid"], maze_data["start"], maze_data["goal"])
        agent = QLearningAgent(
            n_states=env.n_states,
            n_actions=env.n_actions,
            alpha=0.1,
            gamma=0.9,
            epsilon=1.0,
            epsilon_min=0.01,
            epsilon_decay=0.995
        )
        q_file = f"q_table_best_{map_key}.pkl"
        should_continue = visualize(env, agent, cell_size=70, fps=3, q_table_file=q_file, return_to_menu=True)
        if not should_continue:
            break

    pygame.quit()
    sys.exit()