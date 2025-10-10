import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
import sys
import os

# 添加U-Net v2路径
sys.path.append('./U-Net_v2-master')
sys.path.append('./U-Net_v2-master/unet_v2')


class HybridSegmentation:
    def __init__(self, yolo_weights_path, confidence_threshold=0.7,
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        初始化混合分割模型
        :param yolo_weights_path: YOLOv8分割模型权重路径
        :param confidence_threshold: 置信度阈值，低于此值触发U-Net v2
        :param device: 运行设备
        """
        self.device = device
        self.conf_thresh = confidence_threshold

        # 加载YOLOv8分割模型
        self.yolo_model = YOLO(yolo_weights_path)
        print(f"YOLOv8模型加载完成，使用设备: {device}")

        # 加载U-Net v2模型
        self.unet_model = self.load_unet_v2_model()
        print("混合分割模型初始化完成！")

    def load_unet_v2_model(self):
        """加载U-Net v2模型"""
        try:
            # 从确切路径导入UNet v2
            from UNet_v2 import UNetV2

            # 初始化模型 - 根据README中的示例
            model = UNetV2(
                n_classes=21,  # PASCAL VOC 20类 + 背景
                deep_supervision=False,  # 测试时关闭深度监督
                pretrained_path=None  # 暂时不使用预训练权重
            )

            # 查找预训练权重
            weights_path = self.find_unet_weights()
            if weights_path and os.path.exists(weights_path):
                print(f"加载U-Net v2权重: {weights_path}")
                checkpoint = torch.load(weights_path, map_location='cpu')

                # 处理不同的权重格式
                if 'model' in checkpoint:
                    model.load_state_dict(checkpoint['model'])
                elif 'state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['state_dict'])
                else:
                    model.load_state_dict(checkpoint)
            else:
                print("未找到U-Net v2预训练权重，使用随机初始化")

            model = model.to(self.device)
            model.eval()
            print("U-Net v2模型加载成功")
            return model

        except Exception as e:
            print(f"加载U-Net v2模型失败: {e}")
            print("将继续使用纯YOLOv8模式")
            return None

    def find_unet_weights(self):
        """查找U-Net v2权重文件"""
        possible_paths = [
            './U-Net_v2-master/weights/best_model.pth',
            './U-Net_v2-master/unet_v2/weights.pth',
            './U-Net_v2-master/pretrained_weights.pth',
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None

    def preprocess_for_unet(self, crop):
        """预处理图像供U-Net v2使用"""
        # U-Net v2通常使用256x256输入
        input_size = (256, 256)
        crop_resized = cv2.resize(crop, input_size)

        # 转换为Tensor并归一化 [0, 1]
        crop_tensor = torch.from_numpy(crop_resized).permute(2, 0, 1).float() / 255.0

        # ImageNet标准化
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        crop_tensor = (crop_tensor - mean) / std

        return crop_tensor.unsqueeze(0).to(self.device)  # 添加batch维度并送到设备

    def process_with_unet(self, crop, original_size):
        """使用U-Net v2处理裁剪区域"""
        try:
            unet_input = self.preprocess_for_unet(crop)

            with torch.no_grad():
                unet_output = self.unet_model(unet_input)
                # 获取预测结果
                unet_pred = torch.argmax(unet_output, dim=1).squeeze().cpu().numpy().astype(np.uint8)

            # 将结果缩回原始尺寸
            unet_pred_resized = cv2.resize(unet_pred, original_size, interpolation=cv2.INTER_NEAREST)
            return unet_pred_resized

        except Exception as e:
            print(f"U-Net v2处理失败: {e}")
            return None

    def predict(self, image_path, output_path=None):
        """执行自适应分割预测"""
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        H, W = image.shape[:2]

        # YOLOv8预测
        print("进行YOLOv8初始预测...")
        yolo_results = self.yolo_model(image_rgb)

        # 初始化最终掩码
        final_mask = np.zeros((H, W), dtype=np.uint8)
        used_unet_count = 0
        total_instances = 0

        if yolo_results[0].masks is not None:
            masks = yolo_results[0].masks.data.cpu().numpy()
            boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
            confidences = yolo_results[0].boxes.conf.cpu().numpy()
            class_ids = yolo_results[0].boxes.cls.cpu().numpy().astype(int)

            total_instances = len(confidences)

            for i, (mask, box, conf, cls_id) in enumerate(zip(masks, boxes, confidences, class_ids)):
                if conf >= self.conf_thresh or self.unet_model is None:
                    # 高置信度或U-Net不可用：使用YOLO结果
                    binary_mask = (mask > 0.5).astype(np.uint8)
                    final_mask = np.where(binary_mask, cls_id + 1, final_mask)
                else:
                    # 低置信度：使用U-Net v2精细分割
                    used_unet_count += 1
                    print(
                        f"实例 {i + 1}/{total_instances}: 置信度 {conf:.3f} < {self.conf_thresh}, 使用U-Net v2精细分割")

                    x1, y1, x2, y2 = map(int, box)
                    # 扩展边界框提供更多上下文
                    padding = 25
                    x1_pad = max(0, x1 - padding)
                    y1_pad = max(0, y1 - padding)
                    x2_pad = min(W, x2 + padding)
                    y2_pad = min(H, y2 + padding)

                    crop = image_rgb[y1_pad:y2_pad, x1_pad:x2_pad]
                    if crop.size == 0:
                        continue

                    crop_h, crop_w = crop.shape[:2]
                    unet_result = self.process_with_unet(crop, (crop_w, crop_h))

                    if unet_result is not None:
                        # 使用U-Net v2的结果
                        # 假设U-Net v2输出的类别ID与YOLO一致
                        final_mask_crop = final_mask[y1_pad:y2_pad, x1_pad:x2_pad]
                        final_mask_crop = np.where(unet_result == (cls_id + 1), cls_id + 1, final_mask_crop)
                        final_mask[y1_pad:y2_pad, x1_pad:x2_pad] = final_mask_crop
                    else:
                        # U-Net处理失败，回退到YOLO结果
                        binary_mask = (mask > 0.5).astype(np.uint8)
                        final_mask = np.where(binary_mask, cls_id + 1, final_mask)

        print(f"处理完成: 共{total_instances}个实例，其中{used_unet_count}个使用了U-Net v2精细分割")

        # 保存结果
        if output_path:
            self.visualize_result(image, final_mask, output_path)

        return final_mask

    def visualize_result(self, image, mask, output_path):
        """可视化并保存结果"""
        # 创建颜色映射 (VOC 21类)
        np.random.seed(42)
        colors = np.random.randint(50, 255, size=(21, 3), dtype=np.uint8)
        colors[0] = [0, 0, 0]  # 背景黑色

        # 创建彩色掩码
        colored_mask = colors[mask]

        # 创建叠加效果
        overlay = cv2.addWeighted(image, 0.6, colored_mask, 0.4, 0)

        # 添加图例
        legend_height = 100
        legend = np.zeros((legend_height, image.shape[1], 3), dtype=np.uint8)
        class_names = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                       'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
                       'horse', 'motorbike', 'person', 'pottedplant', 'sheep',
                       'sofa', 'train', 'tvmonitor']

        # 简化图例，只显示前几个类别
        for i in range(min(5, len(colors))):
            cv2.rectangle(legend, (i * 120, 20), (i * 120 + 100, 60), colors[i].tolist(), -1)
            cv2.putText(legend, class_names[i], (i * 120, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # 合并图像和图例
        result = np.vstack([overlay, legend])
        cv2.imwrite(output_path, result)
        print(f"结果保存至: {output_path}")