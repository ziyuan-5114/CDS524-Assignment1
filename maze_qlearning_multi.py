"""
Q-learning 迷宫求解游戏（多地图版本）
功能：智能体在多种复杂程度的网格迷宫中学习从起点到终点的最短路径。
地图库：包含简单、中等、复杂三种迷宫。
算法：Q-learning，ε-greedy 探索。
可视化：Pygame 实时显示智能体移动、Q值、动作方向。
"""

import numpy as np
import pygame
import sys
import matplotlib.pyplot as plt
import os
import pickle
from collections import deque

# ==================== 迷宫地图库 ====================
# 每个地图是一个字典：包含名称、网格、起点、终点
MAZES = {
    "simple": {
        "name": "Simple Maze (5x5, direct route)",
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
        "name": "Medium Maze (6x6, has branches)",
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
        "name": "Complex Maze (8x8, dead-end streets)",
        "grid": np.array([
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 1, 1, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 1],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 0, 1, 0],
            [0, 0, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0]
        ]),
        "start": (0, 0),
        "goal": (7, 7)
    }
}


# ==================== 迷宫环境 ====================
def is_reachable(maze, start, goal):
    """使用BFS检查从起点到终点是否可达"""
    rows, cols = maze.shape
    visited = np.zeros_like(maze, dtype=bool)
    q = deque()
    q.append(start)
    visited[start] = True
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr,nc] and maze[nr,nc] == 0:
                visited[nr,nc] = True
                q.append((nr, nc))
    return False

class MazeEnv:
    """迷宫环境类：处理状态转移、奖励计算和边界检查"""
    def __init__(self, maze, start, goal):
        """
        参数:
            maze: 2D numpy数组，0=可通行，1=墙壁
            start: 起点坐标 (r, c)
            goal: 终点坐标 (r, c)
        """
        self.maze = maze
        self.start = start
        self.goal = goal
        self.rows, self.cols = maze.shape
        self.n_states = self.rows * self.cols
        self.n_actions = 4
        # 动作映射：0:上, 1:下, 2:左, 3:右
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def pos_to_state(self, r, c):
        """将行列坐标转换为状态索引（一维）"""
        return r * self.cols + c

    def state_to_pos(self, s):
        """将状态索引转换为行列坐标"""
        r = s // self.cols
        c = s % self.cols
        return r, c

    def step(self, state, action):
        """
        执行动作，返回下一个状态、奖励和是否结束
        参数:
            state: 当前状态索引
            action: 动作索引 (0-3)
        返回:
            next_state: 下一个状态索引
            reward: 即时奖励
            done: 是否到达终点
        """
        r, c = self.state_to_pos(state)
        dr, dc = self.actions[action]
        new_r, new_c = r + dr, c + dc

        # 检查是否撞墙或出界
        if (new_r < 0 or new_r >= self.rows or
            new_c < 0 or new_c >= self.cols or
            self.maze[new_r, new_c] == 1):
            # 撞墙：留在原地，给予惩罚
            return state, -1.0, False

        # 检查是否到达终点
        new_state = self.pos_to_state(new_r, new_c)
        if (new_r, new_c) == self.goal:
            return new_state, 10.0, True

        # 正常移动：给予微小步长惩罚，鼓励尽快到达
        return new_state, -0.1, False

    def reset(self):
        """重置到起点，返回初始状态"""
        return self.pos_to_state(*self.start)

    def randomize_walls(self, change_prob=0.1, max_attempts=50):
        """
        随机改变迷宫墙壁布局，保持起点终点不变且可达。
        参数:
            change_prob: 每个非起点终点格子改变的概率
            max_attempts: 最大尝试次数，若多次尝试仍无法生成可达迷宫则放弃
        返回:
            bool: 是否成功改变
        """
        rows, cols = self.rows, self.cols
        new_maze = self.maze.copy()
        # 收集所有可以翻转的格子（排除起点和终点）
        flip_candidates = []
        for r in range(rows):
            for c in range(cols):
                if (r, c) != self.start and (r, c) != self.goal:
                    flip_candidates.append((r, c))

        # 随机打乱
        np.random.shuffle(flip_candidates)
        changes_made = 0
        for r, c in flip_candidates:
            if np.random.random() < change_prob:
                # 尝试翻转
                original = new_maze[r, c]
                new_maze[r, c] = 1 - original  # 0变1，1变0
                # 检查是否可达
                if is_reachable(new_maze, self.start, self.goal):
                    changes_made += 1
                else:
                    # 不可达，恢复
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
    """Q-learning 智能体类：维护Q表、选择动作、学习更新"""
    def __init__(self, n_states, n_actions, alpha=0.08, gamma=0.9,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        """
        参数:
            n_states: 状态总数
            n_actions: 动作总数
            alpha: 学习率
            gamma: 折扣因子
            epsilon: 初始探索率
            epsilon_min: 最小探索率
            epsilon_decay: 探索率衰减系数
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        # 初始化Q表为全零
        self.Q = np.zeros((n_states, n_actions))


    def choose_action(self, state, training=True):
        """
        根据ε-greedy策略选择动作
        参数:
            state: 当前状态索引
            training: 是否处于训练模式（若是，则使用epsilon探索；否则完全利用）
        返回:
            action: 动作索引
        """
        if training and np.random.random() < self.epsilon:
            # 探索：随机选择
            return np.random.randint(self.n_actions)
        else:
            # 利用：选择Q值最大的动作（若有多个最大值，随机选一个）
            return np.random.choice(np.where(self.Q[state] == np.max(self.Q[state]))[0])

    def update(self, state, action, reward, next_state, done):
        """
        更新Q表：Q(s,a) = Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]
        参数:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        if done:
            max_next_q = 0  # 终止状态后没有未来奖励
        else:
            max_next_q = np.max(self.Q[next_state])
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        """每轮结束后衰减探索率"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def set_epsilon(self, epsilon):
        """直接设置探索率"""
        self.epsilon = epsilon

    def save_q_table(self, filename="q_table.pkl"):
        """保存Q表到文件"""
        with open(filename, 'wb') as f:
            pickle.dump(self.Q, f)
        print(f"Q表已保存到 {filename}")

    def load_q_table(self, filename="q_table.pkl"):
        """从文件加载Q表"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.Q = pickle.load(f)
            print(f"Q表已从 {filename} 加载")
            return True
        else:
            print(f"文件 {filename} 不存在，使用初始Q表")
            return False

class RandomAgent:
    """随机智能体：始终随机选择动作，用于演示训练前的行为"""
    def __init__(self, n_actions):
        self.n_actions = n_actions
        self.Q = None  # 没有 Q 表，用于兼容 visualize 函数

    def choose_action(self, state, training=False):
        """忽略状态，完全随机选择动作"""
        return np.random.randint(self.n_actions)


# ==================== 训练函数 ====================
def train(env, agent, episodes=1000, render_interval=100, save_best=True, tag="",
          change_interval=None, boost_epsilon=True):
    """
    训练智能体
    参数:
        env: MazeEnv实例
        agent: QLearningAgent实例
        episodes: 训练轮数
        render_interval: 每多少轮打印一次进度
        save_best: 是否保存最佳Q表
        tag: 地图标识，用于保存Q表文件名
        change_interval: 每隔多少 episode 改变一次环境，None 表示不改变
        boost_epsilon: 环境改变后是否将 epsilon 重置为 0.5（便于重新探索）
    返回:
        reward_history: 每轮累积奖励列表
        step_history: 每轮步数列表
    """
    reward_history = []
    step_history = []
    best_reward = -float('inf')
    best_filename = f"q_table_best_{tag}.pkl" if tag else "q_table_best.pkl"
    final_filename = f"q_table_final_{tag}.pkl" if tag else "q_table_final.pkl"

    for ep in range(episodes):
        # 检查是否需要改变环境
        if change_interval is not None and ep > 0 and ep % change_interval == 0:
            changed = env.randomize_walls()
            if changed and boost_epsilon:
                old_eps = agent.epsilon
                agent.set_epsilon(0.5)  # 重置探索率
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
            print(f"[{tag}] Episode {ep+1}/{episodes} | Avg Reward: {avg_reward:.2f} | Avg Steps: {avg_steps:.1f} | Epsilon: {agent.epsilon:.3f}")

    agent.save_q_table(final_filename)
    return reward_history, step_history


# ==================== 评估函数 ====================
def evaluate(agent, env, n_episodes=100):
    """
    评估当前智能体的表现（不探索，只利用）
    参数:
        agent: QLearningAgent实例
        env: MazeEnv实例
        n_episodes: 测试的回合数
    返回:
        avg_reward: 平均累积奖励
        avg_steps: 平均步数
        success_rate: 成功到达终点的比例（百分比）
    """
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


# ==================== Pygame 可视化 ====================
def visualize(env, agent, cell_size=60, fps=5, q_table_file=None):
    """
    使用Pygame可视化训练好的策略
    参数:
        env: MazeEnv实例
        agent: 训练好的QLearningAgent实例
        cell_size: 每个格子像素大小（根据地图大小自动调整）
        fps: 帧率（控制移动速度）
        q_table_file: 可选的Q表文件路径，如果提供则加载
    """
    if q_table_file:
        agent.load_q_table(q_table_file)

    pygame.init()
    rows, cols = env.rows, env.cols
    # 窗口大小：迷宫区域 + 底部信息栏（120像素）
    screen = pygame.display.set_mode((cols * cell_size, rows * cell_size + 120))
    pygame.display.set_caption("Q-learning 迷宫求解 - 演示模式")
    font = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()

    # 颜色定义
    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    BLUE = (0, 0, 255)
    GREEN = (0, 255, 0)
    RED = (255, 0, 0)
    YELLOW = (255, 255, 0)

    def draw_brick_wall(screen, rect):
        """
        在指定矩形区域内绘制砖块墙壁效果
        :param screen: pygame 屏幕对象
        :param rect: pygame.Rect 对象，表示墙壁区域
        """
        # 基础颜色：砖块色（深橙红），砖缝色（黑灰色）
        brick_color = (139, 69, 19)  # 棕色
        mortar_color = (40, 40, 40)  # 深灰色

        # 砖块尺寸（根据格子大小动态计算，这里让砖块宽度约为格子宽度的1/4，高度约为格子高度的1/3）
        brick_w = rect.width // 4
        brick_h = rect.height // 3
        if brick_w < 4: brick_w = 4
        if brick_h < 4: brick_h = 4

        # 绘制砖块背景（可以用纯色填充，也可以直接在上面画线，这里用填充+画线方式）
        pygame.draw.rect(screen, brick_color, rect)

        # 绘制水平砖缝（横向线条）
        for y in range(rect.top, rect.bottom, brick_h):
            pygame.draw.line(screen, mortar_color, (rect.left, y), (rect.right, y), 2)

        # 绘制垂直砖缝（纵向线条，注意错位）
        # 为了模拟真实的砌砖效果，奇数行的垂直缝偏移半个砖块宽度
        row = 0
        for y in range(rect.top, rect.bottom, brick_h):
            offset = (brick_w // 2) if (row % 2 == 1) else 0
            for x in range(rect.left + offset, rect.right, brick_w):
                pygame.draw.line(screen, mortar_color, (x, y), (x, y + brick_h), 2)
            row += 11

    def draw_maze(agent_pos, state, step_count, total_reward):
        """绘制迷宫和智能体"""
        screen.fill(WHITE)
        has_q_table = agent.Q is not None


        for r in range(rows):
            for c in range(cols):
                rect = pygame.Rect(c * cell_size, r * cell_size, cell_size, cell_size)

                if env.maze[r, c] == 1:
                    draw_brick_wall(screen, rect)

                if (r, c) == env.start:
                    pygame.draw.rect(screen, GREEN, rect)
                    text = font.render('S', True, WHITE)
                    screen.blit(text, (c * cell_size + cell_size//2 - 5, r * cell_size + cell_size//2 - 8))

                if (r, c) == env.goal:
                    pygame.draw.rect(screen, RED, rect)
                    text = font.render('G', True, WHITE)
                    screen.blit(text, (c * cell_size + cell_size//2 - 5, r * cell_size + cell_size//2 - 8))

                pygame.draw.rect(screen, BLACK, rect, 1)

        agent_r, agent_c = agent_pos
        pygame.draw.circle(screen, BLUE,
                          (agent_c * cell_size + cell_size//2,
                           agent_r * cell_size + cell_size//2),
                          cell_size//3)

        if has_q_table:
            best_action = np.argmax(agent.Q[state])
            arrow_center = (agent_c * cell_size + cell_size // 2, agent_r * cell_size + cell_size // 2)

            if best_action == 0:  # 上
                end = (arrow_center[0], arrow_center[1] - cell_size//2)
            elif best_action == 1:  # 下
                end = (arrow_center[0], arrow_center[1] + cell_size//2)
            elif best_action == 2:  # 左
                end = (arrow_center[0] - cell_size//2, arrow_center[1])
            else:  # 右
                end = (arrow_center[0] + cell_size//2, arrow_center[1])
            pygame.draw.line(screen, YELLOW, arrow_center, end, 3)

        info_y = rows * cell_size + 10
        info_lines = [
            f"Step: {step_count}",
            f"Total Reward: {total_reward:.2f}",
            f"State: {state} (r={agent_r}, c={agent_c})",
        ]
        if has_q_table:
            q_values = agent.Q[state]
            info_lines.extend([
                f"Q(s,up)={q_values[0]:.2f}  Q(s,down)={q_values[1]:.2f}",
                f"Q(s,left)={q_values[2]:.2f}  Q(s,right)={q_values[3]:.2f}",
                f"Best Action: {['up', 'down', 'left', 'right'][np.argmax(q_values)]}"
            ])
        else:
            info_lines.append("(Random Agent - No Q-table)")

        for i, line in enumerate(info_lines):
            text_surface = font.render(line, True, BLACK)
            screen.blit(text_surface, (10, info_y + i * 25))

        pygame.display.flip()

    state = env.reset()
    step_count = 0
    total_reward = 0
    done = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                state = env.reset()
                step_count = 0
                total_reward = 0
                done = False

        if not done:
            action = agent.choose_action(state, training=False)
            next_state, reward, done = env.step(state, action)
            state = next_state
            total_reward += reward
            step_count += 1

            if done:
                print(f"到达终点！步数: {step_count}, 总奖励: {total_reward:.2f}")
                pygame.time.wait(2000)
                state = env.reset()
                step_count = 0
                total_reward = 0
                done = False

        agent_pos = env.state_to_pos(state)
        draw_maze(agent_pos, state, step_count, total_reward)
        clock.tick(fps)

    pygame.quit()
    sys.exit()


# ==================== 多地图对比函数 ====================
def run_multi_maze_comparison(episodes_per_maze=800):
    """对每个地图分别训练，收集评估结果并绘制对比图表"""
    results = {}

    for maze_key, maze_data in MAZES.items():
        print(f"\n========== 开始训练地图: {maze_data['name']} ==========")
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

        # 训练前评估（随机）
        pre_reward, pre_steps, pre_success = evaluate(agent, env, n_episodes=50)
        print(f"训练前: 平均奖励={pre_reward:.2f}, 平均步数={pre_steps:.1f}, 成功率={pre_success:.1f}%")

        # 训练
        reward_hist, step_hist = train(env, agent, episodes=episodes_per_maze,
                                        render_interval=100, save_best=True, tag=maze_key)

        # 训练后评估
        post_reward, post_steps, post_success = evaluate(agent, env, n_episodes=50)
        print(f"训练后: 平均奖励={post_reward:.2f}, 平均步数={post_steps:.1f}, 成功率={post_success:.1f}%")

        results[maze_key] = {
            "name": maze_data["name"],
            "pre_reward": pre_reward,
            "pre_steps": pre_steps,
            "pre_success": pre_success,
            "post_reward": post_reward,
            "post_steps": post_steps,
            "post_success": post_success,
            "reward_hist": reward_hist,
            "step_hist": step_hist
        }

    # 绘制多地图对比柱状图（成功率）
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [("reward", "Average Reward"), ("steps", "Average Steps"), ("success", "Success Rate (%)")]

    for i, (metric, ylabel) in enumerate(metrics):
        ax = axes[i]
        maze_names = [results[k]["name"] for k in results]
        pre_vals = [results[k][f"pre_{metric}"] for k in results]
        post_vals = [results[k][f"post_{metric}"] for k in results]

        x = np.arange(len(maze_names))
        width = 0.35
        ax.bar(x - width/2, pre_vals, width, label='Before Training')
        ax.bar(x + width/2, post_vals, width, label='After Training')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([f"Maze {i+1}" for i in range(len(maze_names))], rotation=15)
        ax.legend()

    plt.tight_layout()
    plt.savefig('multi_maze_comparison.png')
    plt.show()

    # 绘制每个地图的训练曲线
    fig, axes = plt.subplots(2, len(results), figsize=(5*len(results), 8))
    if len(results) == 1:
        axes = axes.reshape(2, 1)
    for idx, (maze_key, data) in enumerate(results.items()):
        axes[0, idx].plot(data["reward_hist"])
        axes[0, idx].set_title(f"{data['name']} - Reward")
        axes[0, idx].set_xlabel("Episode")
        axes[0, idx].set_ylabel("Total Reward")
        axes[0, idx].grid(True)

        axes[1, idx].plot(data["step_hist"])
        axes[1, idx].set_title(f"{data['name']} - Steps")
        axes[1, idx].set_xlabel("Episode")
        axes[1, idx].set_ylabel("Steps to Goal")
        axes[1, idx].grid(True)

    plt.tight_layout()
    plt.savefig('multi_maze_training_curves.png')
    plt.show()

    return results


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("Q-learning 迷宫求解 - 多地图版本")
    print("=" * 60)
    print("请选择运行模式：")
    print("1 - 训练并演示单个地图")
    print("2 - 批量对比所有地图（自动训练并显示对比图表）")
    print("3 - 仅演示单个地图（加载已保存的Q表）")
    print("4 - 随机演示（无学习，展示训练前的行为）")
    mode = input("请输入 1、2、3 或 4: ").strip()

    if mode == '1':
        # 选择地图
        print("\n可用地图：")
        for i, key in enumerate(MAZES.keys()):
            print(f"{i+1}. {MAZES[key]['name']}")
        choice = input(f"请选择地图编号 (1-{len(MAZES)}): ").strip()
        try:
            idx = int(choice) - 1
            maze_key = list(MAZES.keys())[idx]
            maze_data = MAZES[maze_key]
        except:
            print("无效选择，使用默认地图（简单）")
            maze_key = "simple"
            maze_data = MAZES["simple"]

        # --- 新增：询问是否启用动态环境 ---
        use_dynamic = input("是否启用动态环境？(y/n): ").strip().lower() == 'y'
        change_interval = None
        if use_dynamic:
            change_interval = int(input("每隔多少 episode 改变一次环境？(例如 100): ").strip())
        # --------------------------------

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

        # 训练前评估
        print("\n正在评估训练前的随机策略...")
        pre_reward, pre_steps, pre_success = evaluate(agent, env, n_episodes=100)
        print(f"训练前: 平均奖励 = {pre_reward:.2f}, 平均步数 = {pre_steps:.1f}, 成功率 = {pre_success:.1f}%")

        # 训练
        episodes = 800  # 可调整
        print("\n开始训练...")
        reward_hist, step_hist = train(env, agent, episodes=episodes,
                                        render_interval=100, save_best=True, tag=maze_key,
                                        change_interval=change_interval, boost_epsilon=True)

        # 训练后评估
        print("\n正在评估训练后的策略...")
        post_reward, post_steps, post_success = evaluate(agent, env, n_episodes=100)
        print(f"训练后: 平均奖励 = {post_reward:.2f}, 平均步数 = {post_steps:.1f}, 成功率 = {post_success:.1f}%")

        # 绘制对比柱状图
        categories = ['Avg Reward', 'Avg Steps', 'Success Rate(%)']
        pre_values = [pre_reward, pre_steps, pre_success]
        post_values = [post_reward, post_steps, post_success]

        x = np.arange(len(categories))
        width = 0.35

        plt.figure()
        bars1 = plt.bar(x - width/2, pre_values, width, label='Before Training')
        bars2 = plt.bar(x + width/2, post_values, width, label='After Training')
        plt.ylabel('Value')
        plt.title(f'Performance Comparison - {maze_data["name"]}')
        plt.xticks(x, categories)
        plt.legend()
        for bar in bars1 + bars2:
            height = bar.get_height()
            plt.annotate(f'{height:.1f}',
                         xy=(bar.get_x() + bar.get_width()/2, height),
                         xytext=(0, 3),
                         textcoords="offset points",
                         ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig(f'comparison_{maze_key}.png')
        plt.show()

        # 绘制训练曲线
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(reward_hist)
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Training Reward Curve')
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(step_hist)
        plt.xlabel('Episode')
        plt.ylabel('Steps to Goal')
        plt.title('Training Steps Curve')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'training_curves_{maze_key}.png')
        plt.show()

        # 进入演示模式
        print("\n训练完成，进入演示模式。按空格键重置，关闭窗口退出。")
        visualize(env, agent, cell_size=60, fps=3, q_table_file=f'q_table_best_{maze_key}.pkl')

    elif mode == '2':
        # 批量对比所有地图
        episodes_per_maze = 1000 # 可调整
        run_multi_maze_comparison(episodes_per_maze)

    elif mode == '3':
        # 仅演示单个地图（加载已保存的Q表）
        print("\n可用地图：")
        for i, key in enumerate(MAZES.keys()):
            print(f"{i+1}. {MAZES[key]['name']}")
        choice = input(f"请选择地图编号 (1-{len(MAZES)}): ").strip()
        try:
            idx = int(choice) - 1
            maze_key = list(MAZES.keys())[idx]
            maze_data = MAZES[maze_key]
        except:
            print("无效选择，使用默认地图（简单）")
            maze_key = "simple"
            maze_data = MAZES["simple"]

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
        q_file = f'q_table_best_{maze_key}.pkl'
        if not os.path.exists(q_file):
            print(f"警告：文件 {q_file} 不存在，将使用初始Q表（随机策略）。")
        visualize(env, agent, cell_size=60, fps=3, q_table_file=q_file)

    elif mode == '4':
        # 随机演示模式
        print("\n随机演示模式（无学习）...")
        # 选择地图（你可以让用户选择，或固定使用某个地图）
        print("\n可用地图：")
        for i, key in enumerate(MAZES.keys()):
            print(f"{i + 1}. {MAZES[key]['name']}")
        choice = input(f"请选择地图编号 (1-{len(MAZES)}): ").strip()
        try:
           idx = int(choice) - 1
           maze_key = list(MAZES.keys())[idx]
           maze_data = MAZES[maze_key]
        except:
            print("无效选择，使用默认地图（简单）")
            maze_key = "simple"
            maze_data = MAZES["simple"]

        env = MazeEnv(maze_data["grid"], maze_data["start"], maze_data["goal"])
        random_agent = RandomAgent(env.n_actions)
        # 调用 visualize，传入 random_agent（注意 q_table_file=None）
        visualize(env, random_agent, cell_size=60, fps=3, q_table_file=None)

    else:
        print("输入无效，退出程序。")