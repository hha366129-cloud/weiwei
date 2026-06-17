"""
DeepLabV3分割器训练脚本 - 简化版（人造数据集）
使用简单形状数据集，快速演示分割能力
运行方式：python 03_train_segmentor_simple.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import time
import os
import numpy as np
from PIL import Image, ImageDraw

from models import LightweightDeepLabV3


# ============================================================
# 生成简单形状数据集（圆形/方形/三角形分割）
# ============================================================
class SimpleShapeDataset(Dataset):
    """生成简单几何图形数据集，用于快速演示分割"""

    def __init__(self, num_samples=1000, image_size=128, train=True):
        self.num_samples = num_samples
        self.image_size = image_size
        self.train = train

        # 图像变换
        self.img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return self.num_samples

    def generate_mask(self, size, shape_type):
        """生成形状的mask（2通道：背景+前景）"""
        # 创建2通道mask: [background, foreground]
        mask = np.zeros((2, size, size), dtype=np.float32)

        # 前景通道
        foreground = Image.new('L', (size, size), 0)
        draw = ImageDraw.Draw(foreground)

        center_x = size // 2
        center_y = size // 2
        radius = size // 3

        if shape_type == 0:  # 圆形
            draw.ellipse([center_x - radius, center_y - radius,
                         center_x + radius, center_y + radius], fill=255)
        elif shape_type == 1:  # 正方形
            draw.rectangle([center_x - radius, center_y - radius,
                           center_x + radius, center_y + radius], fill=255)
        elif shape_type == 2:  # 三角形
            points = [(center_x, center_y - radius),
                     (center_x - radius, center_y + radius),
                     (center_x + radius, center_y + radius)]
            draw.polygon(points, fill=255)

        # 转换前景mask
        fg_mask = np.array(foreground) / 255.0

        # 背景 = 1 - 前景
        bg_mask = 1.0 - fg_mask

        mask[0] = bg_mask  # 背景通道
        mask[1] = fg_mask  # 前景通道

        return torch.from_numpy(mask)

    def __getitem__(self, idx):
        # 随机选择形状类型
        shape_type = idx % 3  # 0:圆, 1:方, 2:三角
        if self.train:
            shape_type = np.random.randint(0, 3)

        # 生成图像（在形状上添加颜色和噪声）
        img = Image.new('RGB', (self.image_size, self.image_size),
                       (np.random.randint(0, 100),
                        np.random.randint(0, 100),
                        np.random.randint(0, 100)))

        # 绘制形状
        draw = ImageDraw.Draw(img)
        center_x = self.image_size // 2
        center_y = self.image_size // 2
        radius = self.image_size // 3

        if shape_type == 0:  # 圆形
            draw.ellipse([center_x - radius, center_y - radius,
                         center_x + radius, center_y + radius],
                        fill=(np.random.randint(100, 255),
                              np.random.randint(100, 255),
                              np.random.randint(100, 255)))
        elif shape_type == 1:  # 正方形
            draw.rectangle([center_x - radius, center_y - radius,
                           center_x + radius, center_y + radius],
                          fill=(np.random.randint(100, 255),
                                np.random.randint(100, 255),
                                np.random.randint(100, 255)))
        else:  # 三角形
            points = [(center_x, center_y - radius),
                     (center_x - radius, center_y + radius),
                     (center_x + radius, center_y + radius)]
            draw.polygon(points, fill=(np.random.randint(100, 255),
                                      np.random.randint(100, 255),
                                      np.random.randint(100, 255)))

        # 生成mask（2通道）
        mask = self.generate_mask(self.image_size, shape_type)

        # 转换图像
        img = self.img_transform(img)

        return img, mask


def get_simple_loaders(batch_size=16, image_size=128):
    """获取简单形状数据集加载器"""

    train_dataset = SimpleShapeDataset(num_samples=2000, image_size=image_size, train=True)
    val_dataset = SimpleShapeDataset(num_samples=500, image_size=image_size, train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"✓ 简单形状数据集加载完成")
    print(f"  训练集: {len(train_dataset)} 张")
    print(f"  验证集: {len(val_dataset)} 张")
    print(f"  输出通道: 2 (背景 + 前景)")
    print(f"  形状类型: 圆形、方形、三角形")

    return train_loader, val_loader


# ============================================================
# 评估指标
# ============================================================
def compute_iou(pred, target):
    """
    计算IoU
    pred: [B, 2, H, W] 模型输出（logits）
    target: [B, 2, H, W] 目标mask
    """
    # 获取预测类别（取概率最大的通道）
    pred_class = torch.argmax(pred, dim=1)  # [B, H, W]
    target_class = torch.argmax(target, dim=1)  # [B, H, W]

    # 只计算前景类别的IoU
    pred_fg = (pred_class == 1)
    target_fg = (target_class == 1)

    intersection = (pred_fg & target_fg).sum().float()
    union = (pred_fg | target_fg).sum().float()

    if union == 0:
        return 1.0
    return intersection / union


# ============================================================
# 训练配置
# ============================================================
CONFIG = {
    'batch_size': 16,
    'num_workers': 0,
    'epochs': 10,
    'learning_rate': 1e-3,
    'image_size': 128,
    'num_classes': 2,  # 前景和背景
}


# ============================================================
# 训练器
# ============================================================
class SimpleSegmentorTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cpu')
        print(f"\n使用设备: {self.device}")

        # 创建数据加载器
        print("\n加载数据集...")
        self.train_loader, self.val_loader = get_simple_loaders(
            batch_size=config['batch_size'],
            image_size=config['image_size']
        )

        # 创建模型
        print("\n创建模型...")
        self.model = LightweightDeepLabV3(
            num_classes=config['num_classes']
        ).to(self.device)

        # 损失函数和优化器（使用CrossEntropyLoss）
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate']
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.5)

        # 创建checkpoint目录
        os.makedirs('./checkpoints', exist_ok=True)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  总参数量: {total_params:,}")

    def train_one_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        start_time = time.time()

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config["epochs"]}')
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

            pbar.set_postfix({'loss': f'{loss.item():.3f}'})

        epoch_time = time.time() - start_time
        avg_loss = total_loss / len(self.train_loader)

        return avg_loss, epoch_time

    def validate(self):
        """验证"""
        self.model.eval()
        total_iou = 0

        with torch.no_grad():
            for images, masks in tqdm(self.val_loader, desc='验证中'):
                images = images.to(self.device)
                masks = masks.to(self.device)

                outputs = self.model(images)
                iou = compute_iou(outputs, masks)
                total_iou += iou

        avg_iou = total_iou / len(self.val_loader)
        return avg_iou

    def train(self):
        """完整训练流程"""
        print(f"\n{'='*50}")
        print("开始训练分割器（简单形状数据集）")
        print(f"{'='*50}")

        best_iou = 0

        for epoch in range(self.config['epochs']):
            train_loss, epoch_time = self.train_one_epoch(epoch)
            val_iou = self.validate()

            # 调整学习率
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']

            print(f"\nEpoch {epoch+1} 总结:")
            print(f"  训练 Loss: {train_loss:.4f}")
            print(f"  验证 IoU: {val_iou:.4f} ({val_iou*100:.2f}%)")
            print(f"  学习率: {current_lr:.6f}")
            print(f"  耗时: {epoch_time:.1f}秒")

            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(self.model.state_dict(), './checkpoints/best_segmentor_simple.pth')
                print(f"  ✓ 保存最佳模型 (IoU={best_iou:.4f})")

        print(f"\n{'='*50}")
        print(f"训练完成！最佳IoU: {best_iou:.4f} ({best_iou*100:.2f}%)")
        print(f"模型保存位置: ./checkpoints/best_segmentor_simple.pth")
        print(f"{'='*50}")

        return best_iou


if __name__ == "__main__":
    print("\n" + "="*60)
    print("DeepLabV3 简单形状分割训练")
    print("="*60)

    trainer = SimpleSegmentorTrainer(CONFIG)
    trainer.train()