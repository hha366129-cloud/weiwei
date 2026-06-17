"""
数据集下载脚本
运行后会自动下载PASCAL VOC 2012数据集到 ./data 目录
"""
import os
import torchvision
from torchvision import datasets, transforms


def download_dataset():
    print("=" * 50)
    print("开始下载PASCAL VOC 2012数据集")
    print("=" * 50)
    print("注意：首次下载需要约2GB空间，请耐心等待...")
    print()

    # 定义临时transform（只是为了让下载能进行）
    temp_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # 下载训练集
    print("[1/2] 下载训练集...")
    train_dataset = datasets.VOCSegmentation(
        root='./data',
        year='2012',
        image_set='train',
        download=True,
        transform=temp_transform,
        target_transform=temp_transform
    )
    print(f"    ✓ 训练集下载完成，共 {len(train_dataset)} 张图片")

    # 下载验证集
    print("[2/2] 下载验证集...")
    val_dataset = datasets.VOCSegmentation(
        root='./data',
        year='2012',
        image_set='val',
        download=True,
        transform=temp_transform,
        target_transform=temp_transform
    )
    print(f"    ✓ 验证集下载完成，共 {len(val_dataset)} 张图片")

    print()
    print("=" * 50)
    print("✓ 数据集下载完成！")
    print(f"  保存位置: ./data/VOCdevkit/VOC2012")
    print("=" * 50)


if __name__ == "__main__":
    download_dataset()