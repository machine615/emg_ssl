PR数据集分析报告

1. 数据集基本信息

来源: Hyser数据集 (High-density sEMG Recordings)
- 20名受试者 × 2个session（不同日期采集）
- 共40个数据文件夹

总样本数:
- Dynamic（动态任务）: 8,068个样本
- Maintenance（保持任务）: 2,686个样本
- 总计: 10,754个样本

2. 手势标签（34种）

注意：数据集中仅包含数值标签（1-34），手势名称映射需从Hyser数据集原始论文或文档中获取。

标签范围: 1-34

（手势名称待从其他来源确认）

3. 数据结构

每个session文件夹包含:
- label_dynamic.mat          # 动态任务标签 (1×~200)
- label_maintenance.mat      # 保持任务标签 (1×~68)
- raw_dynamic.mat            # 原始EMG动态数据
- raw_maintenance.mat        # 原始EMG保持数据
- preprocessed_dynamic.mat   # 预处理后EMG动态数据
- preprocessed_maintenance.mat# 预处理后EMG保持数据
- *rest.mat                 # 休息状态数据

4. 数据格式

- 存储格式: MATLAB .mat文件 (cell array结构)
- 每个样本: [时间点 × 通道数] = [2048 × 256]
- 采样率: 2048 Hz
- 通道数: 256 (高密度表面肌电HD-sEMG)
- Dynamic样本时长: 1秒 (2048点)
- Maintenance样本时长: 4秒 (8192点)

5. 数据类型

- raw_*: 原始信号
- preprocessed_*: 预处理信号（10-500Hz带通滤波 + 50Hz陷波滤波）

6. 快速读取示例

import scipy.io
import numpy as np

data_path = "/data/PR_Set_v1/subject01_session1"

# 读取标签
label_dynamic = scipy.io.loadmat(f"{data_path}/label_dynamic.mat")
labels = label_dynamic['label_dynamic'].flatten()  # shape: (202,)

# 读取预处理数据
preprocessed_data = scipy.io.loadmat(f"{data_path}/preprocessed_dynamic.mat")
emg_data = preprocessed_data['preprocessed_dynamic']  # shape: (1, 202), 每个元素是 (2048, 256)

# 获取第0个样本
sample_0 = emg_data[0, 0]  # shape: (2048, 256)
label_0 = labels[0]  # 手势标签 (1-34)


总处理session数: 40
保留trial数: 2359
丢弃trial数: 5709
总窗口数: 11795

手势分布汇总:
  0 (腕屈(Wrist flexion)): 240 窗口 (2.0%)
  1 (腕伸(Wrist extension)): 238 窗口 (2.0%)
  2 (腕桡偏(Wrist radial deviation)): 226 窗口 (1.9%)
  3 (腕尺偏(Wrist ulnar deviation)): 239 窗口 (2.0%)
  4 (旋前(Pronation)): 234 窗口 (2.0%)
  5 (旋后(Supination)): 234 窗口 (2.0%)
  6 (握拳(Hand close)): 240 窗口 (2.0%)
  7 (张手(Hand open)): 240 窗口 (2.0%)
  8 (拇食指捏(Thumb-index pinch)): 239 窗口 (2.0%)
  9 (拇中指捏(Thumb-middle pinch)): 229 窗口 (1.9%)