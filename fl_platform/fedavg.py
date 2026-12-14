"""最简同步FedAvg：本地训练、参数增量和样本量加权聚合。"""
import time

import torch
from torch import nn

from fl_platform.small_cnn import SmallCNN
from torchvision.models import resnet18
from fl_platform.training_evaluation import train_one_epoch


def train_client(global_state, loader, device, round_id, client_id,
                 learning_rate=0.01, local_epochs=1, momentum=0.9):
    """每次从本轮同一快照开始；优化器也在每轮重建。"""
    started = time.perf_counter()
    if 'fc.weight' in global_state:
        num_classes = int(global_state['fc.weight'].shape[0])
        model = resnet18(num_classes=num_classes, weights=None).to(device)
    else:
        num_classes = int(global_state['classifier.3.weight'].shape[0])
        model = SmallCNN(num_classes=num_classes).to(device)
    model.load_state_dict(global_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    loss_sum, accuracy_sum = 0.0, 0.0
    for _ in range(local_epochs):
        loss, accuracy = train_one_epoch(model, loader, optimizer, nn.CrossEntropyLoss(), device)
        loss_sum += loss
        accuracy_sum += accuracy
    # 先转为CPU张量，上传与保存不持有GPU计算图。
    delta = {name: value.detach().cpu() - global_state[name]
             for name, value in model.state_dict().items()}
    update_norm = sum(value.square().sum().item() for value in delta.values()) ** 0.5
    return {
        'round_id': round_id, 'client_id': client_id,
        'global_model_version': round_id - 1,
        'delta_model': delta,
        'n_samples': len(loader.dataset),  # 数据量，不乘以本地epoch数。
        'participated': True,
        'local_train_loss': loss_sum / local_epochs,
        'local_train_accuracy': accuracy_sum / local_epochs,
        'update_norm': update_norm,
        'local_seconds': time.perf_counter() - started,
    }


def aggregate_updates(global_state, updates):
    """权重=客户端样本量/本轮总样本量；当前SmallCNN的状态均为浮点参数。"""
    versions = {packet['global_model_version'] for packet in updates}
    if len(versions) != 1:
        raise ValueError('同一轮上传更新必须基于相同的全局模型版本。')
    total_samples = sum(packet['n_samples'] for packet in updates)
    weights = {packet['client_id']: packet['n_samples'] / total_samples for packet in updates}
    mean_delta = {name: torch.zeros_like(value) for name, value in global_state.items()}
    first_packet = updates[0]
    for packet in updates:
        weight = weights[packet['client_id']]
        for name in mean_delta:
            if mean_delta[name].dtype.is_floating_point:
                mean_delta[name].add_(packet['delta_model'][name], alpha=weight)
            elif packet is first_packet:
                # Integer buffers (e.g., BatchNorm num_batches_tracked) are
                # counters, not parameters; all clients increment them equally.
                mean_delta[name].copy_(packet['delta_model'][name])
    # 服务器步长固定为1；客户端学习率只影响本地训练。
    new_state = {name: global_state[name] + mean_delta[name] for name in global_state}
    return new_state, weights
