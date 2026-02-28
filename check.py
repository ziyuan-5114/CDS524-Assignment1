import pickle

# 加载 .pkl 文件
with open('q_table_best_complex.pkl', 'rb') as f:
    q_table = pickle.load(f)

# 查看 Q 表的信息
print(f"Q 表类型: {type(q_table)}")
print(f"Q 表形状: {q_table.shape}")  # 例如 (25, 4)
print(f"Q 表的数据类型: {q_table.dtype}")

# 查看前几个状态的动作值
print("\n前5个状态的 Q 值：")
for i in range(min(5, q_table.shape[0])):
    print(f"状态 {i}: 上={q_table[i,0]:.2f}, 下={q_table[i,1]:.2f}, 左={q_table[i,2]:.2f}, 右={q_table[i,3]:.2f}")