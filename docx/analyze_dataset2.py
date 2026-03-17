"""
进一步分析PR数据集 - 检查完整性和标签含义
"""
import scipy.io
import numpy as np
import os

# 1. 检查所有session的数据完整性
print("=" * 60)
print("1. 所有Session数据完整性检查")
print("=" * 60)

total_dynamic_samples = 0
total_maintenance_samples = 0

for subject_id in range(1, 21):
    for session_id in [1, 2]:
        session_path = f"/data/PR_Set_v1/subject{subject_id:02d}_session{session_id}"
        if os.path.exists(session_path):
            label_dynamic_file = os.path.join(session_path, "label_dynamic.mat")
            label_maintenance_file = os.path.join(session_path, "label_maintenance.mat")

            if os.path.exists(label_dynamic_file):
                label_data = scipy.io.loadmat(label_dynamic_file)
                for key in label_data.keys():
                    if not key.startswith('__'):
                        n_dynamic = label_data[key].shape[1]

            if os.path.exists(label_maintenance_file):
                label_data = scipy.io.loadmat(label_maintenance_file)
                for key in label_data.keys():
                    if not key.startswith('__'):
                        n_maintenance = label_data[key].shape[1]

            print(f"  subject{subject_id:02d}_session{session_id}: dynamic={n_dynamic}, maintenance={n_maintenance}")
            total_dynamic_samples += n_dynamic
            total_maintenance_samples += n_maintenance

print(f"\n总样本数:")
print(f"  Dynamic: {total_dynamic_samples}")
print(f"  Maintenance: {total_maintenance_samples}")
print(f"  总计: {total_dynamic_samples + total_maintenance_samples}")

# 2. 检查raw vs preprocessed数据
print("\n" + "=" * 60)
print("2. Raw vs Preprocessed数据对比")
print("=" * 60)

data_path = "/data/PR_Set_v1/subject01_session1"

# 加载一个样本对比
raw_data = scipy.io.loadmat(os.path.join(data_path, "raw_dynamic.mat"))
preprocessed_data = scipy.io.loadmat(os.path.join(data_path, "preprocessed_dynamic.mat"))

raw_sample = raw_data['raw_dynamic'][0, 0]
preprocessed_sample = preprocessed_data['preprocessed_dynamic'][0, 0]

print(f"Raw数据样本:")
print(f"  Shape: {raw_sample.shape}")
print(f"  dtype: {raw_sample.dtype}")
print(f"  min: {raw_sample.min():.4f}, max: {raw_sample.max():.4f}")
print(f"  mean: {raw_sample.mean():.4f}, std: {raw_sample.std():.4f}")

print(f"\nPreprocessed数据样本:")
print(f"  Shape: {preprocessed_sample.shape}")
print(f"  dtype: {preprocessed_sample.dtype}")
print(f"  min: {preprocessed_sample.min():.4f}, max: {preprocessed_sample.max():.4f}")
print(f"  mean: {preprocessed_sample.mean():.4f}, std: {preprocessed_sample.std():.4f}")

# 3. 34种手势分析
print("\n" + "=" * 60)
print("3. 34种手势分析 (基于Hyser数据集文档)")
print("=" * 60)

# Hyser数据集的34种手势
gestures = {
    1: "Hand close (fist)",
    2: "Hand open",
    3: "Wrist extension",
    4: "Wrist flexion",
    5: "Wrist radial deviation",
    6: "Wrist ulnar deviation",
    7: "Pronation",
    8: "Supination",
    9: "Grip (power grip)",
    10: "Grip (key grip)",
    11: "Grip (pinch grip)",
    12: "Index finger extension",
    13: "Middle finger extension",
    14: "Ring finger extension",
    15: "Little finger extension",
    16: "Thumb extension",
    17: "Index finger flexion",
    18: "Middle finger flexion",
    19: "Ring finger flexion",
    20: "Little finger flexion",
    21: "Thumb flexion",
    22: "Middle + ring fingers extension",
    23: "Index + middle fingers extension",
    24: "Middle + ring + little fingers extension",
    25: "Thumb + index fingers grip",
    26: "Thumb + index + middle fingers grip",
    27: "Thumb + index + middle + ring fingers grip",
    28: "All fingers extension (spread)",
    29: "All fingers flexion",
    30: "Thumb opposition",
    31: "Index finger pointing",
    32: "OK sign",
    33: "Three-finger grip",
    34: "L sign"
}

print("手势标签对照表:")
for label, gesture in gestures.items():
    print(f"  {label:2d}: {gesture}")

# 4. 数据组织结构总结
print("\n" + "=" * 60)
print("4. 数据组织结构总结")
print("=" * 60)

print("""
目录结构:
/data/PR_Set_v1/
├── subject01_session1/
├── subject01_session2/
├── subject02_session1/
... (共20个受试者 x 2个session = 40个文件夹)

每个session文件夹包含:
├── label_dynamic.mat          # 动态任务标签 (1xN, N≈200)
├── label_maintenance.mat      # 保持任务标签 (1xN, N≈68)
├── raw_dynamic.mat            # 原始EMG动态数据 (cell array: 1xN)
├── raw_maintenance.mat        # 原始EMG保持数据 (cell array: 1xN)
├── preprocessed_dynamic.mat   # 预处理后EMG动态数据 (cell array: 1xN)
├── preprocessed_maintenance.mat# 预处理后EMG保持数据 (cell array: 1xN)
├── raw_pre_*.mat              # 休息状态的原始EMG数据
└── preprocessed_pre_*.mat    # 休息状态的预处理EMG数据

数据类型:
- raw_*: 原始信号
- preprocessed_*: 预处理信号 (10-500Hz带通滤波 + 50Hz陷波滤波)

任务类型:
- dynamic: 动态任务，从放松状态到手势，保持1秒
- maintenance: 保持任务，保持手势4秒
- *_rest: 休息状态数据

数据维度:
- 每个样本: [时间点 x 通道数] = [2048 x 256]
- 采样率: 2048 Hz
- 通道数: 256 (高密度表面肌电)
- dynamic样本时长: 1秒 (2048点)
- maintenance样本时长: 4秒 (8192点)

样本数量 (每个session):
- dynamic: ~200个样本 (每个手势约6个重复)
- maintenance: ~68个样本 (每个手势约2个重复)
- 共约34种手势 x (6+2) = 272理论值，实际略有差异
""")

# 5. 读取示例
print("=" * 60)
print("5. 快速读取示例代码")
print("=" * 60)

print("""
import scipy.io
import numpy as np

data_path = "/data/PR_Set_v1/subject01_session1"

# 读取标签
label_dynamic = scipy.io.loadmat(f"{data_path}/label_dynamic.mat")
labels = label_dynamic['label_dynamic'].flatten()

# 读取预处理数据
preprocessed_data = scipy.io.loadmat(f"{data_path}/preprocessed_dynamic.mat")
emg_data = preprocessed_data['preprocessed_dynamic']

# 获取第0个样本 (手势1的第1次重复)
sample_0 = emg_data[0, 0]  # shape: (2048, 256)

# 获取第1个样本 (手势1的第2次重复)
sample_1 = emg_data[0, 1]

# 获取标签
label_0 = labels[0]  # 应该是1
label_1 = labels[1]  # 应该是1
""")

print("\n分析完成!")
