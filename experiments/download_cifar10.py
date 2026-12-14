"""首次准备 CIFAR-10；使用固定镜像，保留 torchvision 原始MD5校验。"""
from fl_platform.project_paths import RAW_DATA_DIR
from torchvision.datasets import CIFAR10

# MIT Open Learning维护的原始归档镜像，固定版本；不是新生成的数据。
# 来源：https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python
CIFAR10.url = (
    'https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/'
    'resolve/a48007227f9e2cd0af96175f4afb5ac4965e261b/cifar-10-python.tar.gz'
)

if __name__ == '__main__':
    print('Preparing CIFAR-10 under data/raw/ (first download is about 170 MB).', flush=True)
    dataset = CIFAR10(root=RAW_DATA_DIR, train=True, download=True)
    print(f'Ready: {len(dataset)} training images, {len(dataset.classes)} classes.', flush=True)
