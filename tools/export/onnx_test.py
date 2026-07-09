import cv2
import numpy as np
import onnxruntime as ort
import argparse

CLASSES_7 = [
     "Ripe", "Ripe7", "Ripe4", "Ripe2", "Unripe", "Disease", "Flower"
]


class YOLOSeg:
    def __init__(self, model_path, conf_threshold=0.3, iou_threshold=0.5):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.session = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.get_model_details()
        self.colors = np.random.randint(0, 255, size=(len(CLASSES_7), 3), dtype=np.uint8)

    def get_model_details(self):
        model_inputs = self.session.get_inputs()
        self.input_names = [model_inputs[i].name for i in range(len(model_inputs))]
        self.input_shape = model_inputs[0].shape
        self.input_height = self.input_shape[2]
        self.input_width = self.input_shape[3]

        model_outputs = self.session.get_outputs()
        self.output_names = [model_outputs[i].name for i in range(len(model_outputs))]

        mask_output_shape = model_outputs[1].shape
        self.mask_channels = mask_output_shape[1]
        self.mask_height = mask_output_shape[2]
        self.mask_width = mask_output_shape[3]

        print(f"模型输入尺寸: ({self.input_height}, {self.input_width})")
        print(f"检测到的原型掩码尺寸: ({self.mask_height}, {self.mask_width})")

    def preprocess(self, image):
        self.img_height, self.img_width = image.shape[:2]
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        scale = min(self.input_width / self.img_width, self.input_height / self.img_height)
        resized_width = int(self.img_width * scale)
        resized_height = int(self.img_height * scale)
        resized_img = cv2.resize(img, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        new_img = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        top_pad = (self.input_height - resized_height) // 2
        left_pad = (self.input_width - resized_width) // 2
        new_img[top_pad:top_pad + resized_height, left_pad:left_pad + resized_width, :] = resized_img
        input_tensor = new_img.astype(np.float32) / 255.0
        input_tensor = np.transpose(input_tensor, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)
        return input_tensor

    def postprocess(self, outputs, scale, pad_x, pad_y):
        predictions = np.squeeze(outputs[0]).T

        scores_data = predictions[:, 4:4 + len(CLASSES_7)]
        max_scores = np.max(scores_data, axis=1)
        mask = max_scores > self.conf_threshold

        boxes_data = predictions[mask, :4]
        scores = max_scores[mask]
        class_ids = np.argmax(scores_data[mask], axis=1)
        mask_coeffs = predictions[mask, 4 + len(CLASSES_7):]

        if len(boxes_data) == 0:
            return [], [], [], []

        half_w = boxes_data[:, 2] / 2
        half_h = boxes_data[:, 3] / 2
        nms_boxes = np.column_stack([
            boxes_data[:, 0] - half_w,
            boxes_data[:, 1] - half_h,
            boxes_data[:, 2],
            boxes_data[:, 3]
        ])

        indices = cv2.dnn.NMSBoxes(nms_boxes.tolist(), scores.tolist(), self.conf_threshold, self.iou_threshold)

        if len(indices) == 0:
            return [], [], [], []

        indices = indices.flatten()

        final_boxes_xywh = boxes_data[indices]
        final_scores = scores[indices]
        final_class_ids = class_ids[indices]
        final_mask_coeffs = mask_coeffs[indices]

        final_boxes = self.xywh2xyxy(final_boxes_xywh)

        proto_masks = np.squeeze(outputs[1])
        final_masks = self.process_masks(final_mask_coeffs, proto_masks, final_boxes, scale, pad_x, pad_y)

        return final_boxes, final_scores, final_class_ids, final_masks

    def process_masks(self, mask_coeffs, proto_masks, boxes, scale, pad_x, pad_y):
        final_masks = []
        low_res_masks = (mask_coeffs @ proto_masks.reshape(self.mask_channels, -1)).reshape(-1, self.mask_height,
                                                                                            self.mask_width)
        masks = 1 / (1 + np.exp(-low_res_masks))

        gain = min(self.mask_width / self.img_width, self.mask_height / self.img_height)
        pad_mask_x = (self.mask_width - self.img_width * gain) / 2
        pad_mask_y = (self.mask_height - self.img_height * gain) / 2

        top, left = int(pad_mask_y), int(pad_mask_x)
        bottom, right = int(self.mask_height - pad_mask_y), int(self.mask_width - pad_mask_x)

        for i in range(len(masks)):
            cropped_mask = masks[i, top:bottom, left:right]
            mask_resized = cv2.resize(cropped_mask, (self.img_width, self.img_height), interpolation=cv2.INTER_LINEAR)
            binary_mask = (mask_resized > 0.5)
            final_masks.append(binary_mask)

        return final_masks

    def xywh2xyxy(self, x):
        y = np.copy(x)
        y[:, 0] = x[:, 0] - x[:, 2] / 2
        y[:, 1] = x[:, 1] - x[:, 3] / 2
        y[:, 2] = x[:, 0] + x[:, 2] / 2
        y[:, 3] = x[:, 1] + x[:, 3] / 2
        return y

    def draw_detections(self, image, boxes, scores, class_ids, masks):
        overlay = image.copy()
        alpha = 0.4

        for i in range(len(boxes)):
            box = boxes[i].astype(int)
            score = scores[i]
            class_id = class_ids[i]
            mask = masks[i]

            color = self.colors[class_id].tolist()

            overlay[mask] = color
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color, 2)

            label = f"{CLASSES_7[class_id]}: {score:.2f}"
            (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (box[0], box[1] - label_height - 5), (box[0] + label_width, box[1]), color, -1)
            cv2.putText(image, label, (box[0], box[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        final_image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        return final_image

    def detect(self, image_path):
        original_image = cv2.imread(image_path)
        if original_image is None:
            print(f"Error: 无法读取图片 {image_path}")
            return None

        input_tensor = self.preprocess(original_image)
        outputs = self.session.run(self.output_names, {self.input_names[0]: input_tensor})

        scale = min(self.input_width / self.img_width, self.input_height / self.img_height)
        pad_x = (self.input_width - self.img_width * scale) // 2
        pad_y = (self.input_height - self.img_height * scale) // 2

        boxes, scores, class_ids, masks = self.postprocess(outputs, scale, pad_x, pad_y)

        if len(boxes) > 0:
            boxes -= np.array([pad_x, pad_y, pad_x, pad_y])
            boxes /= scale

        result_image = self.draw_detections(original_image, boxes, scores, class_ids, masks)
        return result_image


if __name__ == '__main__':
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="YOLOv8-seg ONNX Inference")
    parser.add_argument('--model', type=str, default="/home/huanghanyang/Project/ultralytics/runs/segment/train9/weights/strawberry_7cls_320_256.onnx", help="Path to the ONNX model file.")
    parser.add_argument('--image', type=str, default="/home/huanghanyang/Datasets/stawberry/stawberry_7cls_datasets_v2/test/images/1cfc45c0-2021-12-13-092752.jpg", help="Path to the input image file.")
    parser.add_argument('--conf', type=float, default=0.3, help="Confidence threshold.")
    parser.add_argument('--iou', type=float, default=0.5, help="IoU threshold for NMS.")

    args = parser.parse_args()

    # 初始化模型
    yolo_seg = YOLOSeg(args.model, conf_threshold=args.conf, iou_threshold=args.iou)

    # 执行分割
    result_img = yolo_seg.detect(args.image)

    if result_img is not None:
        # 保存结果图片
        output_path = "result_segmentation.jpg"
        cv2.imwrite(output_path, result_img)
        print(f"结果已保存到: {output_path}")

        # 显示结果
        cv2.imshow("YOLOv8 Segmentation Result", result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()