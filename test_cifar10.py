"""
CIFAR-10训练集测试脚本 - 验证模型在真实标签图片上的效果
运行方式：python test_cifar10.py
"""
import torch
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import os

# 添加父目录到路径（导入模型）
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import LightweightResNeXtClassifier

# ============================================================
# 配置
# ============================================================
DEVICE = torch.device('cpu')
IMG_SIZE = 128

# CIFAR-10类别名称（与标签对应）
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# 类别中英文映射
CLASS_NAMES_CN = {
    'airplane': '飞机', 'automobile': '汽车', 'bird': '鸟',
    'cat': '猫', 'deer': '鹿', 'dog': '狗', 'frog': '蛙',
    'horse': '马', 'ship': '船', 'truck': '卡车'
}

# ============================================================
# 加载模型
# ============================================================
print("加载模型中...")
model = LightweightResNeXtClassifier(num_classes=10, freeze_layers=False)
model.load_state_dict(torch.load('./checkpoints/best_classifier.pth', map_location=DEVICE))
model.to(DEVICE)
model.eval()
print("✓ 模型加载完成\n")

# 预处理
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])


# ============================================================
# 测试函数
# ============================================================
def predict(image_path):
    """预测单张图片"""
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item()

    pred_class = CIFAR10_CLASSES[pred_idx]
    return pred_class, confidence


def test_folder(image_folder, labels_df, num_images=100):
    """测试文件夹中的图片"""
    correct = 0
    total = 0
    results = []

    # 创建 id -> label 的映射
    label_map = dict(zip(labels_df['id'], labels_df['label']))

    # 遍历图片
    for i in range(1, num_images + 1):
        img_path = os.path.join(image_folder, f"{i}.png")
        if not os.path.exists(img_path):
            continue

        # 获取真实标签
        true_label = label_map.get(i)
        if true_label is None:
            continue

        # 预测
        pred_label, confidence = predict(img_path)

        # 判断是否正确
        is_correct = (pred_label == true_label)
        if is_correct:
            correct += 1
        total += 1

        # 记录结果
        results.append({
            'id': i,
            '真实标签': true_label,
            '预测标签': pred_label,
            '置信度': confidence,
            '正确': '✓' if is_correct else '✗'
        })

        # 打印前20个结果
        if i <= 20:
            cn_true = CLASS_NAMES_CN[true_label]
            cn_pred = CLASS_NAMES_CN[pred_label]
            status = '✓' if is_correct else '✗'
            print(f"图片 {i:3d} | 真实: {cn_true:4} | 预测: {cn_pred:4} | 置信度: {confidence:.2%} | {status}")

    # 打印统计
    print(f"\n{'=' * 50}")
    print(f"测试完成！")
    print(f"总测试数: {total}")
    print(f"正确数: {correct}")
    print(f"准确率: {correct / total:.2%}")
    print(f"{'=' * 50}")

    return results


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    # 配置路径
    image_folder = r"D:\py\DSX\sdxx\deepvision_project\cifar-10\train"  # 你的训练集图片文件夹
    csv_path = r"D:\py\DSX\sdxx\deepvision_project\cifar-10\trainLabels.csv"

    # 检查路径是否存在
    if not os.path.exists(image_folder):
        print(f"❌ 图片文件夹不存在: {image_folder}")
        print("请修改 image_folder 变量为正确的路径")
        sys.exit(1)

    if not os.path.exists(csv_path):
        print(f"❌ 标签文件不存在: {csv_path}")
        sys.exit(1)

    # 读取标签
    print("读取标签文件...")
    labels_df = pd.read_csv(csv_path)
    print(f"✓ 共 {len(labels_df)} 个标签\n")

    # 开始测试（测试前100张，可修改）
    print("开始测试前100张图片...\n")
    results = test_folder(image_folder, labels_df, num_images=100)