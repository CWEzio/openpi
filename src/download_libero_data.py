from datasets import load_dataset
import os

# 临时设置环境变量，确保支持 RLDS 格式
os.environ["HF_DATASETS_ALLOW_UNSUPPORTED_FORMATS"] = "1"

# 加载时指定数据文件路径（从数据集页面的 Files and versions 复制）
ds = load_dataset(
    "openvla/modified_libero_rlds",
    data_files={
        "train": "**/*.tfrecord"  # 匹配所有 RLDS 的 tfrecord 文件
    }
)