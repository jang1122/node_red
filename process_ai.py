import os
import sys
import cv2
import numpy as np
import math
from ultralytics import YOLO

def main():
    save_dir = r"C:\Users\USER\Desktop\node_red\data"
    model_path = r"C:\Users\USER\Desktop\node_red\yolo26\best.pt"
    
    color_path = os.path.join(save_dir, "current_color.jpg")
    depth_path = os.path.join(save_dir, "current_depth.npy")

    if not os.path.exists(color_path) or not os.path.exists(depth_path):
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(1)

    c_image = cv2.imread(color_path)
    d_image = np.load(depth_path)
    
    img_height, img_width = d_image.shape[:2]
    
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(1)

    results = model(c_image, verbose=False, conf=0.15)
    
    if not results:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(0)
        
    # คัดแยกอ็อบเจกต์ที่เจอทั้งหมดเก็บลง list ตัวแปรกลาง
    detected_boxes = []
    is_obb = False
    
    if hasattr(results[0], 'obb') and results[0].obb is not None and len(results[0].obb) > 0:
        detected_boxes = results[0].obb
        is_obb = True
    elif results[0].boxes is not None and len(results[0].boxes) > 0:
        detected_boxes = results[0].boxes
        is_obb = False
    else:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(0)

    # 🛠️ ลอจิกใหม่: วนลูปหาค่าพิกัดศูนย์กลางและความสูงของกล่องทุกชิ้นที่เจอ
    valid_candidates = []
    
    for i, box in enumerate(detected_boxes):
        if is_obb:
            xywhr = box.xywhr[0].cpu().numpy()
            p_x = int(xywhr[0])
            p_y = int(xywhr[1])
        else:
            xyxy = box.xyxy[0].cpu().numpy()
            x_min, y_min, x_max, y_max = map(int, xyxy)
            p_x = int((x_min + x_max) / 2)
            p_y = int((y_min + y_max) / 2)

        p_x = max(0, min(p_x, img_width - 1))
        p_y = max(0, min(p_y, img_height - 1))

        # คำนวณหาค่าความสูง (Z) แบบ Median ป้องกันแสงสะท้อนของแต่ละกล่อง
        roi_size = 2
        y_start = max(0, p_y - roi_size)
        y_end = min(img_height, p_y + roi_size + 1)
        x_start = max(0, p_x - roi_size)
        x_end = min(img_width, p_x + roi_size + 1)
        
        center_roi = d_image[y_start:y_end, x_start:x_end]
        valid_pixels = center_roi[center_roi > 100]
        
        if len(valid_pixels) > 0:
            current_z = int(np.median(valid_pixels)) - 165
        else:
            current_z = int(d_image[p_y, p_x]) - 165

        # เก็บเฉพาะกล่องที่อ่านค่าความลึกได้เสถียร (มากกว่า 0)
        if current_z > 0:
            valid_candidates.append({
                'pixel_x': p_x,
                'pixel_y': p_y,
                'z_value': current_z
            })

    # หากไม่มีกล่องใบไหนอ่านค่า Z ได้เลย ให้ส่งค่า 0 ออกไปเพื่อเซฟระบบ
    if not valid_candidates:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(0)

    # 🛠️ คัดเลือกกล่องที่อยู่สูงที่สุด (ค่า Z น้อยที่สุด คือระยะทางจากเลนส์กล้องสั้นที่สุด)
    # ใช้ฟังก์ชัน min() อิงจากคีย์ 'z_value'
    best_box = min(valid_candidates, key=lambda item: item['z_value'])
    
    # ดึงพิกัดของกล่องที่ชนะการคัดเลือกมาคำนวณ
    pixel_x = best_box['pixel_x']
    pixel_y = best_box['pixel_y']
    box_height = best_box['z_value']

    # 🛠️ คำนวณพิกัดมิลลิเมตรจริงด้วยหลักตรีโกณมิติ (ออฟเซ็ตคงเดิมของคุณ)
    center_img_x = img_width / 2.0
    center_img_y = img_height / 2.0
    
    focal_length_x = img_width / (2.0 * math.tan(math.radians(66.8 / 2.0)))
    focal_length_y = img_height / (2.0 * math.tan(math.radians(55.0 / 2.0)))

    real_y = int(((pixel_x - center_img_x) * box_height) / focal_length_x)
    real_x = int(((center_img_y - pixel_y) * box_height) / focal_length_y) + 200

    # 🚀 ปริ้นท์พิกัดของกล่องใบที่อยู่สูงที่สุดส่งต่อให้ Node-RED และ PLC
    print(f"Result: Box Found, height: {box_height} mm, X: {real_x} mm, Y: {real_y} mm")

if __name__ == "__main__":
    main()