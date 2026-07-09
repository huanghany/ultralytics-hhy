import cv2
import numpy as np
import onnxruntime as ort
import time
from pathlib import Path


def preprocess_image(img_path, img_size):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # cv2.resize (width, height)
    h, w = img_size
    img_resized = cv2.resize(img_rgb, (w, h))

    img_norm = img_resized.astype(np.float32) / 255.0
    img_transposed = np.transpose(img_norm, (2, 0, 1))
    img_input = np.expand_dims(img_transposed, axis=0)

    return img_input, img


def xywh2xyxy(x):
    y = np.zeros_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def postprocess_detect(pred, orig_img, model_input_shape, conf_thres=0.25):
    pred = pred[0].T  # (N, 4+nc)
    boxes = pred[:, :4]
    scores = pred[:, 4:5]
    cls_scores = pred[:, 5:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = scores[:, 0] * np.max(cls_scores, axis=1)

    keep = confs > conf_thres
    boxes = boxes[keep]
    confs = confs[keep]
    cls_ids = cls_ids[keep]

    # 坐标变换
    boxes_xyxy = xywh2xyxy(boxes)
    img_h, img_w = orig_img.shape[:2]
    scale_h = img_h / model_input_shape[0]
    scale_w = img_w / model_input_shape[1]
    boxes_xyxy[:, [0, 2]] *= scale_w
    boxes_xyxy[:, [1, 3]] *= scale_h

    return boxes_xyxy, confs, cls_ids


def postprocess_segment(pred, proto, orig_img, model_input_shape, conf_thres=0.25):
    pred = pred[0].T
    nm = proto.shape[1]
    boxes = pred[:, :4]
    scores = pred[:, 4:5]
    cls_scores = pred[:, 5:-nm]
    mask_coeffs = pred[:, -nm:]

    cls_ids = np.argmax(cls_scores, axis=1)
    confs = scores[:, 0] * np.max(cls_scores, axis=1)
    keep = confs > conf_thres
    boxes = boxes[keep]
    confs = confs[keep]
    cls_ids = cls_ids[keep]
    mask_coeffs = mask_coeffs[keep]

    boxes_xyxy = xywh2xyxy(boxes)
    img_h, img_w = orig_img.shape[:2]
    scale_h = img_h / model_input_shape[0]
    scale_w = img_w / model_input_shape[1]
    boxes_xyxy[:, [0, 2]] *= scale_w
    boxes_xyxy[:, [1, 3]] *= scale_h

    # 生成掩码
    masks = np.matmul(mask_coeffs, proto[0].reshape(nm, -1))
    masks = masks.reshape(-1, proto.shape[2], proto.shape[3])
    masks = (masks > 0).astype(np.uint8)

    final_masks = []
    for m in masks:
        m_resized = cv2.resize(m, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        final_masks.append(m_resized)

    return boxes_xyxy, confs, cls_ids, final_masks

def visualize_results(img, boxes, confs, cls_ids, class_names, masks=None):
    img_result = img.copy()
    rng = np.random.default_rng(42)  # 固定颜色

    for i, (box, conf, cls_id) in enumerate(zip(boxes, confs, cls_ids)):
        color = tuple(rng.integers(0, 255, size=3).tolist())
        x1, y1, x2, y2 = box.astype(int)

        if masks is not None:
            mask = masks[i]
            img_result[mask == 1] = img_result[mask == 1] * 0.5 + np.array(color) * 0.5

        cv2.rectangle(img_result, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names[cls_id]} {conf:.2f}"
        cv2.putText(img_result, label, (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return img_result

def run_inference(onnx_path, image_path, runs=50, warmup=10, conf_thres=0.25):
    session = ort.InferenceSession(
        onnx_path,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )

    input_name = session.get_inputs()[0].name
    _, _, in_h, in_w = session.get_inputs()[0].shape
    model_input_shape = (in_h, in_w)

    output_names = [o.name for o in session.get_outputs()]

    # 读图
    img_input, orig_img = preprocess_image(image_path, model_input_shape)

    # 预热
    for _ in range(warmup):
        _ = session.run(output_names, {input_name: img_input})

    # 计时
    t0 = time.perf_counter()
    for _ in range(runs):
        outputs = session.run(output_names, {input_name: img_input})
    t1 = time.perf_counter()
    avg_time = (t1 - t0) / runs * 1000
    print(f"✅ 平均推理耗时: {avg_time:.2f} ms")

    # 判断模型类型
    if len(outputs) == 1:
        num_classes = outputs[0].shape[1] - 4
        boxes, confs, cls_ids = postprocess_detect(outputs[0], orig_img, model_input_shape, conf_thres)
        img_result = visualize_results(orig_img, boxes, confs, cls_ids,
                                       class_names=[str(i) for i in range(num_classes)])

    elif len(outputs) >= 2 and outputs[1].ndim == 4:
        print(" 分割模型")
        num_classes = outputs[0].shape[1] - 4 - outputs[1].shape[1]
        boxes, confs, cls_ids, masks = postprocess_segment(outputs[0], outputs[1], orig_img, model_input_shape,
                                                           conf_thres)
        print(f"检测到 {len(boxes)} 个目标")
        img_result = visualize_results(orig_img, boxes, confs, cls_ids,
                                       class_names=[str(i) for i in range(num_classes)],
                                       masks=masks)
    else:
        raise RuntimeError(" 无法识别的模型输出格式")

    out_path = Path("result.jpg")
    cv2.imwrite(str(out_path), img_result)
    print(f" 结果已保存到 {out_path}")



if __name__ == "__main__":
    model_path = r"/home/huanghanyang/Project/ultralytics/runs/segment/train9/weights/strawberry_7cls_320_256.onnx"
    image_path = r"/home/huanghanyang/Datasets/stawberry/stawberry_7cls_datasets_v2/train/images/0c972662-strawberryVideo_20220531_4_1150_58th.jpg"

    run_inference(model_path, image_path, runs=50, warmup=10, conf_thres=0.01)