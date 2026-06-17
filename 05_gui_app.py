"""
智能视觉分析系统 - 图形界面版
运行方式：python 05_gui_app.py
"""
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw
import torch
import torchvision.transforms as transforms
import os
import sys

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

from models import LightweightResNeXtClassifier, LightweightDeepLabV3

# ============================================================
# 全局配置
# ============================================================
DEVICE = torch.device('cpu')
IMG_SIZE = 128

# CIFAR-10类别名称（中文）
CIFAR10_CLASSES = ['飞机', '汽车', '鸟', '猫', '鹿',
                   '狗', '蛙', '马', '船', '卡车']


# ============================================================
# 模型加载
# ============================================================
class ModelManager:
    def __init__(self):
        self.classifier = None
        self.segmentor = None
        self.load_models()

    def load_models(self):
        """加载模型"""
        try:
            # 加载分类器
            self.classifier = LightweightResNeXtClassifier(num_classes=10, freeze_layers=False)
            self.classifier.load_state_dict(torch.load('./checkpoints/best_classifier.pth', map_location=DEVICE))
            self.classifier.to(DEVICE)
            self.classifier.eval()

            # 加载分割器
            self.segmentor = LightweightDeepLabV3(num_classes=2)
            self.segmentor.load_state_dict(torch.load('./checkpoints/best_segmentor_simple.pth', map_location=DEVICE))
            self.segmentor.to(DEVICE)
            self.segmentor.eval()

            return True
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False

    def classify(self, image):
        """分类"""
        # 预处理
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = self.classifier(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_class].item()

        return CIFAR10_CLASSES[pred_class], confidence

    def segment(self, image):
        """分割"""
        # 预处理
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = self.segmentor(img_tensor)
            pred = torch.argmax(outputs, dim=1)
            pred_mask = pred.squeeze(0).cpu().numpy()

        return pred_mask


# ============================================================
# 图形界面
# ============================================================
class VisionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("智能视觉分析系统")
        self.root.geometry("1000x700")
        self.root.configure(bg='#f0f0f0')

        # 加载模型
        self.model_manager = ModelManager()
        if not self.model_manager.load_models():
            messagebox.showerror("错误", "模型加载失败，请先训练模型！")
            root.destroy()
            return

        self.current_image = None
        self.current_mask = None

        self.setup_ui()

    def setup_ui(self):
        """设置界面"""
        # 标题
        title = tk.Label(self.root, text="智能视觉分析系统",
                         font=('微软雅黑', 20, 'bold'), bg='#f0f0f0', fg='#333')
        title.pack(pady=10)

        # 副标题
        subtitle = tk.Label(self.root, text="图像分类 + 语义分割",
                            font=('微软雅黑', 12), bg='#f0f0f0', fg='#666')
        subtitle.pack()

        # 主框架
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # 左侧：图片显示区
        left_frame = tk.LabelFrame(main_frame, text="图片预览",
                                   font=('微软雅黑', 12), bg='#f0f0f0', padx=10, pady=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.image_label = tk.Label(left_frame, text="暂无图片\n\n点击下方按钮选择图片",
                                    font=('微软雅黑', 14), bg='#e0e0e0', width=30, height=15,
                                    relief=tk.RAISED)
        self.image_label.pack(fill=tk.BOTH, expand=True)

        # 右侧：结果显示区
        right_frame = tk.LabelFrame(main_frame, text="分析结果",
                                    font=('微软雅黑', 12), bg='#f0f0f0', padx=10, pady=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 分类结果
        class_frame = tk.Frame(right_frame, bg='#f0f0f0')
        class_frame.pack(fill=tk.X, pady=10)

        class_title = tk.Label(class_frame, text="【图像分类】",
                               font=('微软雅黑', 14, 'bold'), bg='#f0f0f0')
        class_title.pack(anchor='w')

        self.class_result_label = tk.Label(class_frame, text="等待检测...",
                                           font=('微软雅黑', 24, 'bold'), bg='#f0f0f0', fg='#2196F3')
        self.class_result_label.pack(fill=tk.X, pady=5)

        self.confidence_label = tk.Label(class_frame, text="",
                                         font=('微软雅黑', 12), bg='#f0f0f0', fg='#666')
        self.confidence_label.pack(fill=tk.X)

        # 分割结果
        seg_frame = tk.Frame(right_frame, bg='#f0f0f0')
        seg_frame.pack(fill=tk.X, pady=20)

        seg_title = tk.Label(seg_frame, text="【语义分割】",
                             font=('微软雅黑', 14, 'bold'), bg='#f0f0f0')
        seg_title.pack(anchor='w')

        self.seg_result_label = tk.Label(seg_frame, text="等待检测...",
                                         font=('微软雅黑', 14), bg='#f0f0f0', fg='#666')
        self.seg_result_label.pack(fill=tk.X, pady=5)

        # 分割预览图
        self.seg_image_label = tk.Label(right_frame, text="分割结果预览",
                                        font=('微软雅黑', 10), bg='#e0e0e0', width=30, height=8,
                                        relief=tk.RAISED)
        self.seg_image_label.pack(fill=tk.BOTH, expand=True, pady=10)

        # 按钮区域
        btn_frame = tk.Frame(self.root, bg='#f0f0f0')
        btn_frame.pack(pady=20)

        self.select_btn = tk.Button(btn_frame, text="📁 选择图片",
                                    font=('微软雅黑', 12), bg='#4CAF50', fg='white',
                                    padx=20, pady=8, command=self.select_image)
        self.select_btn.pack(side=tk.LEFT, padx=10)

        self.analyze_btn = tk.Button(btn_frame, text="🔍 开始分析",
                                     font=('微软雅黑', 12), bg='#2196F3', fg='white',
                                     padx=20, pady=8, command=self.analyze, state=tk.DISABLED)
        self.analyze_btn.pack(side=tk.LEFT, padx=10)

        # 状态栏
        self.status_label = tk.Label(self.root, text="就绪 | 已加载分类器和分割器模型",
                                     font=('微软雅黑', 9), bg='#f0f0f0', fg='#999')
        self.status_label.pack(side=tk.BOTTOM, pady=5)

    def select_image(self):
        """选择图片"""
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                # 打开图片
                self.current_image = Image.open(file_path).convert('RGB')

                # 显示缩略图
                display_img = self.current_image.copy()
                display_img.thumbnail((350, 350))
                photo = ImageTk.PhotoImage(display_img)
                self.image_label.configure(image=photo, text='')
                self.image_label.image = photo

                self.status_label.config(text=f"已加载: {os.path.basename(file_path)}")
                self.analyze_btn.config(state=tk.NORMAL)

            except Exception as e:
                messagebox.showerror("错误", f"无法加载图片: {e}")

    def analyze(self):
        """分析图片"""
        if self.current_image is None:
            messagebox.showwarning("警告", "请先选择图片")
            return

        self.status_label.config(text="分析中...")
        self.analyze_btn.config(state=tk.DISABLED)
        self.root.update()

        try:
            # 分类
            pred_class, confidence = self.model_manager.classify(self.current_image)

            # 分割
            mask = self.model_manager.segment(self.current_image)
            self.current_mask = mask

            # 更新分类结果显示
            self.class_result_label.config(text=pred_class)
            self.confidence_label.config(text=f"置信度: {confidence:.2%}")

            # 根据置信度设置颜色
            if confidence > 0.7:
                self.class_result_label.config(fg='#4CAF50')
            elif confidence > 0.5:
                self.class_result_label.config(fg='#FF9800')
            else:
                self.class_result_label.config(fg='#F44336')

            # 更新分割结果显示
            fg_ratio = (mask == 1).sum() / mask.size
            self.seg_result_label.config(text=f"前景占比: {fg_ratio:.2%}")

            # 显示分割结果图
            self.show_segmentation_result(mask)

            self.status_label.config(text=f"分析完成 | 预测: {pred_class} (置信度: {confidence:.2%})")

        except Exception as e:
            messagebox.showerror("错误", f"分析失败: {e}")
            self.status_label.config(text="分析失败")

        self.analyze_btn.config(state=tk.NORMAL)

    def show_segmentation_result(self, mask):
        """显示分割结果"""
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')  # 不显示窗口

        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(mask, cmap='jet', vmin=0, vmax=1)
        ax.set_title('分割热力图', fontsize=10)
        ax.axis('off')

        # 保存临时图片
        temp_path = 'temp_seg_result.png'
        plt.savefig(temp_path, dpi=80, bbox_inches='tight')
        plt.close()

        # 显示在界面上
        seg_img = Image.open(temp_path)
        seg_img.thumbnail((250, 250))
        photo = ImageTk.PhotoImage(seg_img)
        self.seg_image_label.configure(image=photo, text='')
        self.seg_image_label.image = photo

        # 删除临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)

    def on_closing(self):
        """关闭窗口"""
        self.root.destroy()


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = VisionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()