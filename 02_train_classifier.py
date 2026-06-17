"""
ResNet-18分类器训练脚本 - CIFAR-10
运行方式：python 02_train_classifier.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import time
import os

from models import LightweightResNeXtClassifier


# 训练配置 - 速度优化版
CONFIG = {
    'batch_size': 64,          # 增大batch size
    'num_workers': 0,
    'epochs': 5,               # 减少epoch
    'learning_rate': 1e-3,     # 提高学习率
    'weight_decay': 1e-4,
    'num_classes': 10,
    'use_subset': True,        # 使用子集加速
    'subset_size': 10000,      # 只用10000张训练
}


def get_cifar_loaders(batch_size=64, num_workers=0, use_subset=True, subset_size=10000):
    """获取CIFAR-10数据加载器（加速版）"""

    # 图像尺寸改为128x128（比224x224小，速度更快）
    transform_train = transforms.Compose([
        transforms.Resize((128, 128)),  # 更小的尺寸
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    transform_test = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    # 下载CIFAR-10
    full_train = datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )

    # 使用子集加速训练
    if use_subset:
        indices = list(range(min(subset_size, len(full_train))))
        train_dataset = Subset(full_train, indices)
        print(f"  ⚡ 使用训练子集: {len(train_dataset)} 张 (原50000张)")
    else:
        train_dataset = full_train

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"✓ CIFAR-10数据集加载完成")
    print(f"  训练集: {len(train_dataset)} 张")
    print(f"  测试集: {len(test_dataset)} 张")
    print(f"  Batch Size: {batch_size}")
    print(f"  每epoch批次数: {len(train_loader)}")

    return train_loader, test_loader


class ClassifierTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cpu')
        print(f"使用设备: {self.device}")

        # 创建数据加载器
        print("\n加载CIFAR-10数据...")
        self.train_loader, self.test_loader = get_cifar_loaders(
            batch_size=config['batch_size'],
            num_workers=config['num_workers'],
            use_subset=config['use_subset'],
            subset_size=config['subset_size']
        )

        # 创建模型
        print("\n创建模型...")
        self.model = LightweightResNeXtClassifier(
            num_classes=config['num_classes'],
            freeze_layers=False
        ).to(self.device)

        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate']
        )

        # 创建checkpoint目录
        os.makedirs('./checkpoints', exist_ok=True)

        # 打印模型信息
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  总参数量: {total_params:,}")

    def train_one_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        start_time = time.time()

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config["epochs"]}')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 显示预估剩余时间
            avg_time = (time.time() - start_time) / (pbar.n + 1)
            remaining = avg_time * (len(self.train_loader) - pbar.n - 1)

            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{100.*correct/total:.1f}%',
                'ETA': f'{remaining:.0f}s'
            })

        epoch_time = time.time() - start_time
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy, epoch_time

    def validate(self):
        """测试"""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        accuracy = 100. * correct / total
        return accuracy

    def train(self):
        """完整训练流程"""
        print(f"\n{'='*50}")
        print("开始训练 (ResNet-18 + CIFAR-10)")
        print(f"总epochs: {self.config['epochs']}")
        print(f"总batch数: {len(self.train_loader)}")
        print(f"{'='*50}\n")

        best_acc = 0

        for epoch in range(self.config['epochs']):
            train_loss, train_acc, epoch_time = self.train_one_epoch(epoch)
            test_acc = self.validate()

            print(f"\nEpoch {epoch+1} 总结:")
            print(f"  训练 Acc: {train_acc:.2f}% | Loss: {train_loss:.4f}")
            print(f"  测试 Acc: {test_acc:.2f}%")
            print(f"  耗时: {epoch_time:.1f}秒 ({epoch_time/60:.1f}分钟)")

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(self.model.state_dict(), './checkpoints/best_classifier.pth')
                print(f"  ✓ 保存最佳模型 (acc={best_acc:.2f}%)")
            print()

        print(f"{'='*50}")
        print(f"训练完成！最佳测试准确率: {best_acc:.2f}%")
        print(f"{'='*50}")

        return best_acc


if __name__ == "__main__":
    trainer = ClassifierTrainer(CONFIG)
    trainer.train()