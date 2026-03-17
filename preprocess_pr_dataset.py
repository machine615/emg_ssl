"""
Hyser PR数据集预处理代码
用于10类手势分类任务

功能：
1. 自适应数据结构探查
2. 数据加载与标签筛选（10类手势）
3. 信号滤波（10-500Hz带通 + 陷波滤波）
4. 滑窗裁切
5. Task_ID生成
6. 保存为.npy文件
"""

import os
import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt, filtfilt, iirnotch
import warnings
warnings.filterwarnings('ignore')

# ============== 配置参数 ==============
DATA_ROOT = "/data/PR_Set_v1"
OUTPUT_ROOT = "/home/maxinyi/EMG_ssl/PR_Set_v1_processed"
SAMPLING_RATE = 2048  # Hz

# 手势标签映射：原始标签 -> 新标签(0-9)
GESTURE_MAP = {
    6: 0,   # 腕屈 (Wrist flexion)
    7: 1,   # 腕伸 (Wrist extension)
    8: 2,   # 腕桡偏 (Wrist radial deviation)
    9: 3,   # 腕尺偏 (Wrist ulnar deviation)
    10: 4,  # 旋前 (Pronation)
    11: 5,  # 旋后 (Supination)
    30: 6,  # 握拳 (Hand close/Fist)
    31: 7,  # 张手 (Hand open)
    32: 8,  # 拇食指捏 (Thumb-index pinch grip)
    34: 9,  # 拇中指捏 (Thumb-middle pinch grip)
}

# 滑窗参数
WINDOW_SIZE = 512      # 窗口大小（点）= 250ms
WINDOW_STEP = 256      # 步长（点）= 125ms, 50%重叠
DISCARD_FIRST = 512     # 删除前512点（0.25秒）

# 手势名称（用于日志）
GESTURE_NAMES = {
    0: "腕屈(Wrist flexion)",
    1: "腕伸(Wrist extension)",
    2: "腕桡偏(Wrist radial deviation)",
    3: "腕尺偏(Wrist ulnar deviation)",
    4: "旋前(Pronation)",
    5: "旋后(Supination)",
    6: "握拳(Hand close)",
    7: "张手(Hand open)",
    8: "拇食指捏(Thumb-index pinch)",
    9: "拇中指捏(Thumb-middle pinch)",
}


# ============== 自适应数据结构探查 ==============
def probe_data_structure(data_root):
    """
    探查数据集结构，检查.mat文件的数据格式
    """
    print("=" * 70)
    print("自适应数据结构探查")
    print("=" * 70)

    # 找到第一个session
    session_dirs = sorted([d for d in os.listdir(data_root)
                          if d.startswith('subject') and '_session' in d])

    if not session_dirs:
        raise FileNotFoundError(f"未找到任何session目录: {data_root}")

    first_session = session_dirs[0]
    session_path = os.path.join(data_root, first_session)

    print(f"\n探查目录: {first_session}")

    # 检查所有.mat文件
    mat_files = [f for f in os.listdir(session_path) if f.endswith('.mat')]

    for mat_file in mat_files:
        filepath = os.path.join(session_path, mat_file)
        print(f"\n文件: {mat_file}")

        try:
            data = scipy.io.loadmat(filepath)

            for key in data.keys():
                if key.startswith('__'):
                    continue

                arr = data[key]
                print(f"  Key: '{key}'")
                print(f"    dtype: {arr.dtype}")
                print(f"    shape: {arr.shape}")
                print(f"    ndim: {arr.ndim}")

                # 如果是object数组（cell array）
                if arr.dtype == np.object_:
                    print(f"    -> Cell array结构")
                    if arr.size > 0:
                        first_elem = arr.flatten()[0]
                        print(f"    第一个元素shape: {first_elem.shape}")
                        print(f"    第一个元素dtype: {first_elem.dtype}")
                        # 判断通道维度
                        if first_elem.shape[0] == 2048 and first_elem.shape[1] == 256:
                            print(f"    -> 确认为 (time=2048, channels=256) 格式")
                        elif first_elem.shape[0] == 256 and first_elem.shape[1] == 2048:
                            print(f"    -> 确认为 (channels=256, time=2048) 格式")
                else:
                    # 数值数组
                    print(f"    值范围: [{arr.min():.4f}, {arr.max():.4f}]")

        except Exception as e:
            print(f"  读取错误: {e}")

    print("\n" + "=" * 70)
    print("数据结构探查完成")
    print("=" * 70)

    return True


# ============== 滤波函数 ==============
def butter_bandpass_filter(data, lowcut, highcut, fs, order=8):
    """
    Butterworth带通滤波器（双向零相位）
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    # 确保频率在有效范围内
    low = max(0.001, min(low, 0.999))
    high = max(0.001, min(high, 0.999))

    b, a = butter(order, [low, high], btype='band')
    filtered_data = filtfilt(b, a, data, axis=0)
    return filtered_data


def notch_filter(data, freq, fs, quality=30):
    """
    陷波滤波器（双向零相位）
    """
    nyq = 0.5 * fs
    if freq >= nyq:
        return data

    b, a = iirnotch(freq, quality, nyq)
    filtered_data = filtfilt(b, a, data, axis=0)
    return filtered_data


def apply_emg_filter(data, fs=SAMPLING_RATE):
    """
    应用完整的EMG滤波流程
    1. 10-500Hz带通滤波
    2. 50Hz陷波 + 谐波陷波
    """
    # 1. 带通滤波
    data = butter_bandpass_filter(data, 10, 500, fs, order=8)

    # 2. 陷波滤波（50Hz及其谐波）
    notch_freqs = [50, 100, 150, 200, 250, 300, 350, 400]
    for freq in notch_freqs:
        data = notch_filter(data, freq, fs, quality=30)

    return data


# ============== 滑窗裁切 ==============
def sliding_window(signal, window_size, step):
    """
    滑窗裁切

    Args:
        signal: (time, channels) 的2D数组
        window_size: 窗口大小（点数）
        step: 步长（点数）

    Returns:
        windows: (n_windows, channels, window_size) 的3D数组
    """
    n_time = signal.shape[0]
    n_channels = signal.shape[1]

    # 计算能切出的窗口数
    n_windows = (n_time - window_size) // step + 1

    if n_windows <= 0:
        return np.array([])

    windows = np.zeros((n_windows, n_channels, window_size))

    for i in range(n_windows):
        start = i * step
        end = start + window_size
        windows[i] = signal[start:end, :].T  # 转置为 (channels, time)

    return windows


# ============== 数据处理主函数 ==============
def process_session(session_path, session_name):
    """
    处理单个session的数据
    """
    print(f"\n{'='*60}")
    print(f"处理session: {session_name}")
    print(f"{'='*60}")

    # 1. 加载数据
    print("\n[1/6] 加载数据...")

    # 加载EMG数据
    emg_file = os.path.join(session_path, "raw_dynamic.mat")
    emg_data = scipy.io.loadmat(emg_file)

    # 找到EMG数据key
    emg_key = None
    for key in emg_data.keys():
        if not key.startswith('__') and emg_data[key].dtype == np.object_:
            emg_key = key
            break

    if emg_key is None:
        raise ValueError(f"无法找到EMG数据key: {emg_file}")

    raw_signals = emg_data[emg_key]  # Cell array
    print(f"  EMG数据: {emg_key}, shape: {raw_signals.shape}")
    print(f"  样本数: {raw_signals.shape[1]}")

    # 加载标签
    label_file = os.path.join(session_path, "label_dynamic.mat")
    label_data = scipy.io.loadmat(label_file)

    label_key = None
    for key in label_data.keys():
        if not key.startswith('__'):
            label_key = key
            break

    labels = label_data[label_key].flatten()
    print(f"  标签数据: {label_key}, shape: {labels.shape}")

    # 2. 筛选手势标签
    print("\n[2/6] 筛选10类手势...")

    # 解析session编号
    parts = session_name.replace('subject', '').split('_session')
    subj_id = int(parts[0])
    sess_id = int(parts[1])

    # 统计
    kept_count = 0
    discarded_count = 0
    gesture_dist = {i: 0 for i in range(10)}

    all_windows = []
    all_labels = []
    all_task_ids = []

    # 遍历每个trial
    for trial_idx in range(raw_signals.shape[1]):
        raw_signal = raw_signals[0, trial_idx]  # (time, channels)
        original_label = labels[trial_idx]

        # 检查是否在目标手势中
        if original_label not in GESTURE_MAP:
            discarded_count += 1
            continue

        new_label = GESTURE_MAP[original_label]
        kept_count += 1
        gesture_dist[new_label] += 1

        # 3. 滤波
        # print(f"    滤波 trial {trial_idx}...")
        filtered_signal = apply_emg_filter(raw_signal, SAMPLING_RATE)

        # 4. 滑窗裁切（删除前0.25秒）
        # 删除前DISCARD_FIRST点
        trimmed_signal = filtered_signal[DISCARD_FIRST:, :]

        # 滑窗
        windows = sliding_window(trimmed_signal, WINDOW_SIZE, WINDOW_STEP)

        if len(windows) == 0:
            continue

        # 生成Task_ID
        task_id = f"sub{subj_id:02d}_s{sess_id}_trial{trial_idx}"

        # 添加到结果
        all_windows.append(windows)
        all_labels.extend([new_label] * len(windows))
        all_task_ids.extend([task_id] * len(windows))

    print(f"  保留trial数: {kept_count}")
    print(f"  丢弃trial数: {discarded_count}")

    # 5. 合并所有窗口
    print("\n[3/6] 合并数据...")

    if len(all_windows) == 0:
        print(f"  警告: {session_name} 没有有效数据!")
        return None

    X = np.concatenate(all_windows, axis=0)  # (N, 256, 512)
    Y = np.array(all_labels)  # (N,)
    task_ids = np.array(all_task_ids)  # (N,)

    print(f"  X shape: {X.shape}")
    print(f"  Y shape: {Y.shape}")
    print(f"  task_ids shape: {task_ids.shape}")

    # 6. 手势分布统计
    print("\n[4/6] 手势分布:")
    for label in range(10):
        count = np.sum(Y == label)
        name = GESTURE_NAMES.get(label, "Unknown")
        print(f"  {label} ({name}): {count} 样本")

    # 7. 保存
    print("\n[5/6] 保存数据...")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    output_file = os.path.join(OUTPUT_ROOT, f"subject{subj_id:02d}_session{sess_id}.npy")

    output_dict = {
        'X': X,
        'Y': Y,
        'task_ids': task_ids
    }

    np.save(output_file, output_dict, allow_pickle=True)
    print(f"  已保存至: {output_file}")

    print("\n[6/6] 处理完成!")
    print(f"  总窗口数: {len(Y)}")

    return {
        'session': session_name,
        'n_trials_kept': kept_count,
        'n_trials_discarded': discarded_count,
        'n_windows': len(Y),
        'gesture_dist': gesture_dist
    }


def process_all_sessions():
    """
    处理所有session
    """
    print("=" * 70)
    print("Hyser PR数据集预处理")
    print("目标: 10类手势分类")
    print("=" * 70)

    # 1. 先探查数据结构
    probe_data_structure(DATA_ROOT)

    # 2. 获取所有session目录
    session_dirs = sorted([d for d in os.listdir(DATA_ROOT)
                         if d.startswith('subject') and '_session' in d])

    print(f"\n找到 {len(session_dirs)} 个session")

    # 3. 处理每个session
    all_results = []

    for session_name in session_dirs:
        session_path = os.path.join(DATA_ROOT, session_name)

        try:
            result = process_session(session_path, session_name)
            if result:
                all_results.append(result)
        except Exception as e:
            print(f"  处理失败: {e}")
            import traceback
            traceback.print_exc()

    # 汇总统计
    print("\n" + "=" * 70)
    print("处理完成 - 汇总统计")
    print("=" * 70)

    total_trials = sum(r['n_trials_kept'] for r in all_results)
    total_discarded = sum(r['n_trials_discarded'] for r in all_results)
    total_windows = sum(r['n_windows'] for r in all_results)

    print(f"\n总处理session数: {len(all_results)}")
    print(f"保留trial数: {total_trials}")
    print(f"丢弃trial数: {total_discarded}")
    print(f"总窗口数: {total_windows}")

    # 手势分布汇总
    print("\n手势分布汇总:")
    total_gesture_dist = {i: 0 for i in range(10)}
    for r in all_results:
        for label, count in r['gesture_dist'].items():
            total_gesture_dist[label] += count

    for label in range(10):
        count = total_gesture_dist[label]
        name = GESTURE_NAMES.get(label, "Unknown")
        print(f"  {label} ({name}): {count} 窗口 ({count/total_windows*100:.1f}%)")

    print(f"\n输出目录: {OUTPUT_ROOT}")
    print("=" * 70)


if __name__ == "__main__":
    process_all_sessions()
