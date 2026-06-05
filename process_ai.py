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

    # ตรวจสอบว่ามีไฟล์ข้อมูลจากกล้องส่งมาครบไหม
    if not os.path.exists(color_path) or not os.path.exists(depth_path):
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(1)

    c_image = cv2.imread(color_path)
    d_image = np.load(depth_path)
    
    img_height, img_width = d_image.shape[:2]
    
    # โหลดโมเดล YOLO
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(1)

    results = model(c_image, verbose=False, conf=0.15)
    
    if not results:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(0)
        
    detected_boxes = []
    is_obb = False
    
    # ตรวจเช็คประเภทของโครงสร้างโมเดล (OBB หรือ Box ธรรมดา)
    if hasattr(results[0], 'obb') and results[0].obb is not None and len(results[0].obb) > 0:
        detected_boxes = results[0].obb
        is_obb = True
    elif results[0].boxes is not None and len(results[0].boxes) > 0:
        detected_boxes = results[0].boxes
        is_obb = False
    else:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(0)

    valid_candidates = []
    
    # วนลูปหาค่าพิกัดศูนย์กลางและความลึกของกล่องทุกชิ้นที่เจอ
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

        # คำนวณหาค่าความสูง (Z) แบบ Median รอบจุดศูนย์กลางป้องกันแสงสะท้อน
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

        # เก็บเฉพาะกล่องที่อ่านค่าได้เสถียร
        if current_z > 0:
            valid_candidates.append({
                'pixel_x': p_x,
                'pixel_y': p_y,
                'z_value': current_z
            })

    # หากไม่มีชิ้นงานไหนผ่านการคัดเลือก
    if not valid_candidates:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm")
        sys.exit(0)

    # 🛠️ คัดเลือกกล่องที่อยู่สูงที่สุด (ค่า z_value น้อยที่สุด คือระยะห่างจากตัวกล้องสั้นที่สุด)
    best_box = min(valid_candidates, key=lambda item: item['z_value'])
    
    pixel_x = best_box['pixel_x']
    pixel_y = best_box['pixel_y']
    box_height = best_box['z_value']

    # 🛠️ ระบบวาดกรอบแยกสีด้วย OpenCV (ภาพไม่อืดและไม่ขยายขนาดจนสัดส่วนเพี้ยน)
    annotated_frame = c_image.copy()

    for box in detected_boxes:
        if is_obb:
            # รูปแบบเอียง OBB
            xyxyxyxy = box.xyxyxyxy[0].cpu().numpy().astype(np.int32)
            p_center_x = int(box.xywhr[0][0])
            p_center_y = int(box.xywhr[0][1])
            
            # แยกสี: ชิ้นที่เลือกเป็นสีเขียว ชิ้นอื่นเป็นสีน้ำเงิน
            if p_center_x == pixel_x and p_center_y == pixel_y:
                color = (0, 255, 0)      # 🟢 สีเขียว (กล่องที่สูงที่สุด)
                thickness = 3
            else:
                color = (255, 0, 0)      # 🔵 สีน้ำเงิน (กล่องอื่นๆ)
                thickness = 2
                
            cv2.polylines(annotated_frame, [xyxyxyxy], isClosed=True, color=color, thickness=thickness)
        else:
            # รูปแบบกล่องตรงปกติ
            xyxy = box.xyxy[0].cpu().numpy().astype(np.int32)
            x_min, y_min, x_max, y_max = xyxy
            p_center_x = int((x_min + x_max) / 2)
            p_center_y = int((y_min + y_max) / 2)
            
            if p_center_x == pixel_x and p_center_y == pixel_y:
                color = (0, 255, 0)      # 🟢 สีเขียว (กล่องที่สูงที่สุด)
                thickness = 3
            else:
                color = (255, 0, 0)      # 🔵 สีน้ำเงิน (กล่องอื่นๆ)
                thickness = 2
                
            cv2.rectangle(annotated_frame, (x_min, y_min), (x_max, y_max), color, thickness)

    # 🔴 มาร์กจุดศูนย์กลางสีแดงทึบลงบนชิ้นงานที่เลือก
    cv2.circle(annotated_frame, (pixel_x, pixel_y), 6, (0, 0, 255), -1)

    # 🛠️ บันทึกภาพผลลัพธ์ลงโฟลเดอร์เพื่อส่งไปแสดงผลบน HMI
    output_image_path = os.path.join(save_dir, "detected_result.jpg")
    cv2.imwrite(output_image_path, annotated_frame)

    # คำนวณพิกัดมิลลิเมตรจริงด้วยกล้อง
    center_img_x = img_width / 2.0
    center_img_y = img_height / 2.0
    
    focal_length_x = img_width / (2.0 * math.tan(math.radians(66.8 / 2.0)))
    focal_length_y = img_height / (2.0 * math.tan(math.radians(55.0 / 2.0)))

    real_y = int(((pixel_x - center_img_x) * box_height) / focal_length_x)
    real_x = int(((center_img_y - pixel_y) * box_height) / focal_length_y)

    # พ่นข้อความผลลัพธ์ส่งออกไปหา Node-RED และลูปใหญ่ของ PLC
    print(f"Result: Box Found, height: {box_height} mm, X: {real_x} mm, Y: {real_y} mm")

if __name__ == "__main__":
    main()