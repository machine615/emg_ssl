"""
分析PR数据集的结构和内容
"""
import scipy.io
import numpy as np
import os

# 数据路径
data_path = "/data/PR_Set_v1/subject01_session1"

# 1. 读取标签文件
print("=" * 60)
print("1. 标签文件分析")
print("=" * 60)

# 读取dynamic标签
label_dynamic = scipy.io.loadmat(os.path.join(data_path, "label_dynamic.mat"))
print("\nlabel_dynamic.mat 内容:")
for key in label_dynamic.keys():
    if not key.startswith('__'):
        data = label_dynamic[key]
        print(f"  Key: {key}, Type: {type(data)}")
        if data.ndim == 2:
            print(f"  Shape: {data.shape}")
            print(f"  Values (first 20): {data.flatten()[:20]}")

# 读取maintenance标签
label_maintenance = scipy.io.loadmat(os.path.join(data_path, "label_maintenance.mat"))
print("\nlabel_maintenance.mat 内容:")
for key in label_maintenance.keys():
    if not key.startswith('__'):
        data = label_maintenance[key]
        print(f"  Key: {key}, Type: {type(data)}")
        if data.ndim == 2:
            print(f"  Shape: {data.shape}")
            print(f"  Values (first 20): {data.flatten()[:20]}")

# 2. 读取EMG数据文件
print("\n" + "=" * 60)
print("2. EMG数据文件分析")
print("=" * 60)

# 读取预处理后的dynamic数据
preprocessed_dynamic = scipy.io.loadmat(os.path.join(data_path, "preprocessed_dynamic.mat"))
print("\npreprocessed_dynamic.mat 内容:")
for key in preprocessed_dynamic.keys():
    if not key.startswith('__'):
        data = preprocessed_dynamic[key]
        print(f"  Key: {key}")
        print(f"    Type: {type(data)}, ndim: {data.ndim}")
        if hasattr(data, 'shape'):
            print(f"    Shape: {data.shape}")
        if data.dtype == np.object_:
            print(f"    这是对象数组，可能包含嵌套数据")
            # 检查是否是元胞数组
            try:
                print(f"    第一个元素类型: {type(data[0,0])}")
                if hasattr(data[0,0], 'shape'):
                    print(f"    第一个元素shape: {data[0,0].shape}")
            except:
                pass

# 3. 检查数据结构
print("\n" + "=" * 60)
print("3. 详细数据结构检查")
print("=" * 60)

# 查看preprocessed_dynamic的详细结构
data = preprocessed_dynamic['preprocessed_dynamic']
print(f"\npreprocessed_dynamic['preprocessed_dynamic']:")
print(f"  dtype: {data.dtype}")
print(f"  shape: {data.shape}")

# 如果是元胞数组
if data.dtype == np.object_:
    print(f"  这是一个元胞数组 (cell array)")
    print(f"  第一个元素: {data[0,0]}")
    if hasattr(data[0,0], 'shape'):
        print(f"  第一个元素shape: {data[0,0].shape}")
else:
    print(f"  数值范围: min={data.min():.4f}, max={data.max():.4f}")

# 4. 查看所有受试者数据
print("\n" + "=" * 60)
print("4. 检查多个受试者的数据一致性")
print("=" * 60)

for subject_id in ['01', '02']:
    for session_id in ['1', '2']:
        session_path = f"/data/PR_Set_v1/subject{subject_id}_session{session_id}"
        if os.path.exists(session_path):
            label_file = os.path.join(session_path, "label_dynamic.mat")
            label_data = scipy.io.loadmat(label_file)
            for key in label_data.keys():
                if not key.startswith('__'):
                    n_samples = label_data[key].shape[1]
                    print(f"  subject{subject_id}_session{session_id}: {n_samples} samples")

# 5. 标签分析
print("\n" + "=" * 60)
print("5. 标签详细分析")
print("=" * 60)

# 获取所有标签
dynamic_labels = label_dynamic['label_dynamic'].flatten()
maintenance_labels = label_maintenance['label_maintenance'].flatten()

print(f"\ndynamic标签:")
print(f"  总样本数: {len(dynamic_labels)}")
print(f"  唯一标签值: {np.unique(dynamic_labels)}")
print(f"  每个标签的数量:")
for label in np.unique(dynamic_labels):
    count = np.sum(dynamic_labels == label)
    print(f"    标签 {label}: {count} 个样本")

print(f"\nmaintenance标签:")
print(f"  总样本数: {len(maintenance_labels)}")
print(f"  唯一标签值: {np.unique(maintenance_labels)}")
print(f"  每个标签的数量:")
for label in np.unique(maintenance_labels):
    count = np.sum(maintenance_labels == label)
    print(f"    标签 {label}: {count} 个样本")

# 6. 数据维度分析
print("\n" + "=" * 60)
print("6. EMG数据维度分析")
print("=" * 60)

# 假设数据结构是 [n_samples, n_channels, n_timesteps] 或类似的
# 检查preprocessed_dynamic的实际结构
data = preprocessed_dynamic['preprocessed_dynamic']

if data.dtype == np.object_:
    # 元胞数组，每个元素可能是一个样本
    print(f"\n元胞数组结构分析:")
    n_samples = data.shape[1] if data.ndim > 1 else len(data.flatten())
    print(f"  样本数: {n_samples}")

    # 检查第一个样本
    first_sample = data[0, 0]
    print(f"  第一个样本类型: {type(first_sample)}")
    if hasattr(first_sample, 'shape'):
        print(f"  第一个样本shape: {first_sample.shape}")
        if first_sample.ndim == 2:
            print(f"    -> [时间点 x 通道数] = [{first_sample.shape[0]} x {first_sample.shape[1]}]")

# 7. 计算数据时长
print("\n" + "=" * 60)
print("7. 数据时长分析")
print("=" * 60)

sampling_rate = 2048  # Hz

# dynamic: 每个手势持续1秒
# maintenance: 每个手势持续4秒
# 每个样本应该有 2048 (1秒) 或 8192 (4秒) 个时间点

data = preprocessed_dynamic['preprocessed_dynamic']
if data.dtype == np.object_:
    first_sample = data[0, 0]
    if hasattr(first_sample, 'shape') and first_sample.ndim == 2:
        n_timesteps = first_sample.shape[0]
        n_channels = first_sample.shape[1]
        duration = n_timesteps / sampling_rate
        print(f"  每个样本: {n_timesteps} 时间点 x {n_channels} 通道")
        print(f"  时长: {duration:.2f} 秒")

# 8. 文件大小分析
print("\n" + "=" * 60)
print("8. 文件大小与数据量关系")
print("=" * 60)

files = os.listdir(data_path)
total_size = 0
for f in sorted(files):
    if f.endswith('.mat'):
        fpath = os.path.join(data_path, f)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        total_size += size_mb
        print(f"  {f}: {size_mb:.2f} MB")

print(f"\n总大小: {total_size:.2f} MB")

print("\n分析完成！")
