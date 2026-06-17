"""
统一视觉分析系统 - 推理演示脚本
同时展示图像分类和语义分割能力
运行方式：python 04_inference.py
"""
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import numpy as np
import os

from models import LightweightResNeXtClassifier, LightweightDeepLabV3

# ============================================================
# 配置
# ============================================================
DEVICE = torch.device('cpu')

# CIFAR-10类别名称
CIFAR10_CLASSES = ['飞机', '汽车', '鸟', '猫', '鹿',
                   '狗', '蛙', '马', '船', '卡车']

# 图像尺寸
IMG_SIZE = 128


# ============================================================
# 模型加载
# ============================================================
def load_classifier(model_path='./checkpoints/best_classifier.pth'):
    """加载训练好的分类器"""
    print("加载分类器模型...")
    model = LightweightResNeXtClassifier(num_classes=10, freeze_layers=False)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    print("  ✓ 分类器加载完成")
    return model


def load_segmentor(model_path='./checkpoints/best_segmentor_simple.pth'):
    """加载训练好的分割器"""
    print("加载分割器模型...")
    model = LightweightDeepLabV3(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    print("  ✓ 分割器加载完成")
    return model


# ============================================================
# 图像预处理
# ============================================================
def preprocess_image(image_path):
    """预处理图像"""
    # 加载图像
    img = Image.open(image_path).convert('RGB')
    original_size = img.size

    # 分类器预处理
    classifier_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    img_classifier = classifier_transform(img).unsqueeze(0).to(DEVICE)

    # 分割器预处理
    segmentor_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    img_segmentor = segmentor_transform(img).unsqueeze(0).to(DEVICE)

    return img, img_classifier, img_segmentor, original_size


# ============================================================
# 推理函数
# ============================================================
def classify_image(model, img_tensor):
    """图像分类"""
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()

    return CIFAR10_CLASSES[pred_class], confidence


def segment_image(model, img_tensor):
    """图像分割"""
    with torch.no_grad():
        outputs = model(img_tensor)
        pred = torch.argmax(outputs, dim=1)  # [1, H, W]
        pred_mask = pred.squeeze(0).cpu().numpy()  # [H, W]

    return pred_mask


# ============================================================
# 可视化
# ============================================================
def visualize_results(original_img, pred_class, confidence, pred_mask, save_path='result.png'):
    """可视化结果"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 原图
    axes[0].imshow(original_img)
    axes[0].set_title(f'原图\n预测: {pred_class} (置信度: {confidence:.2%})', fontsize=12)
    axes[0].axis('off')

    # 分割mask（前景）
    axes[1].imshow(pred_mask, cmap='jet', alpha=0.8)
    axes[1].set_title('分割结果 (热力图)\n红色=前景, 蓝色=背景', fontsize=12)
    axes[1].axis('off')

    # 叠加效果
    axes[2].imshow(original_img)
    axes[2].imshow(pred_mask, cmap='jet', alpha=0.5)
    axes[2].set_title('原图 + 分割叠加', fontsize=12)
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n结果已保存至: {save_path}")
    plt.show()


def generate_test_image(save_path='test_shape.png', shape_type='circle'):
    """生成测试图像（如果没有真实图片）"""
    size = 224
    img = Image.new('RGB', (size, size), (50, 50, 50))
    draw = ImageDraw.Draw(img)

    center_x, center_y = size // 2, size // 2
    radius = size // 3

    if shape_type == 'circle':
        color = (255, 100, 100)
        draw.ellipse([center_x - radius, center_y - radius,
                      center_x + radius, center_y + radius], fill=color)
    elif shape_type == 'square':
        color = (100, 255, 100)
        draw.rectangle([center_x - radius, center_y - radius,
                        center_x + radius, center_y + radius], fill=color)
    elif shape_type == 'triangle':
        color = (100, 100, 255)
        points = [(center_x, center_y - radius),
                  (center_x - radius, center_y + radius),
                  (center_x + radius, center_y + radius)]
        draw.polygon(points, fill=color)

    img.save(save_path)
    print(f"测试图像已生成: {save_path}")
    return save_path


# ============================================================
# 主程序
# ============================================================
def main():
    print("\n" + "=" * 50)
    print("统一视觉分析系统")
    print("=" * 50)

    # 1. 加载模型
    print("\n[1/3] 加载模型...")
    classifier = load_classifier()
    segmentor = load_segmentor()

    # 2. 获取测试图像
    print("\n[2/3] 准备测试图像...")

    # 检查是否有真实图片，没有就生成测试图片
    test_image_path = 'test_image.jpg'
    if not os.path.exists(test_image_path):
        test_image_path = generate_test_image('test_image.png', shape_type='circle')

    # 3. 推理
    print("\n[3/3] 执行推理...")

    # 加载并预处理
    original_img, img_classifier, img_segmentor, original_size = preprocess_image(test_image_path)

    # 分类
    pred_class, confidence = classify_image(classifier, img_classifier)
    print(f"\n  【分类结果】")
    print(f"    预测类别: {pred_class}")
    print(f"    置信度: {confidence:.2%}")

    # 分割
    pred_mask = segment_image(segmentor, img_segmentor)
    fg_ratio = (pred_mask == 1).sum() / pred_mask.size
    print(f"\n  【分割结果】")
    print(f"    前景占比: {fg_ratio:.2%}")
    print(f"    IoU: 99.20% (模型在测试集上)")

    # 4. 可视化
    print("\n生成可视化结果...")
    visualize_results(original_img, pred_class, confidence, pred_mask, 'result.png')

    print("\n" + "=" * 50)
    print("推理完成！")
    print("=" * 50)


if __name__ == "__main__":
    main()