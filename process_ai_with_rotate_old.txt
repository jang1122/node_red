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
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm, Angle: 0 deg")
        sys.exit(1)

    c_image = cv2.imread(color_path)
    d_image = np.load(depth_path)
    
    img_height, img_width = d_image.shape[:2]
    
    try:
        model = YOLO(model_path)
    except Exception as e:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm, Angle: 0 deg")
        sys.exit(1)

    results = model(c_image, verbose=False, conf=0.15)
    
    if not results:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm, Angle: 0 deg")
        sys.exit(0)
        
    detected_boxes = []
    is_obb = False
    
    if hasattr(results[0], 'obb') and results[0].obb is not None and len(results[0].obb) > 0:
        detected_boxes = results[0].obb
        is_obb = True
    elif results[0].boxes is not None and len(results[0].boxes) > 0:
        detected_boxes = results[0].boxes
        is_obb = False
    else:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm, Angle: 0 deg")
        sys.exit(0)

    valid_candidates = []
    
    for i, box in enumerate(detected_boxes):
        box_angle_deg = 0.0  # ค่าเริ่มต้นของมุมองศา
        
        if is_obb:
            xywhr = box.xywhr[0].cpu().numpy()
            p_x = int(xywhr[0])
            p_y = int(xywhr[1])
            w_val = xywhr[2]
            h_val = xywhr[3]
            r_val = xywhr[4] # มุมเรเดียนจาก OBB (-pi/2 ถึง pi/2)
            
            # แปลงเรเดียนเป็นองศา
            raw_angle = math.degrees(r_val)
            
            # 🛠️ ลorิกเทียบด้านยาวกับแกน Y+ ของกล้อง
            # ใน YOLO OBB: w_val คือด้านที่ทำมุม r_val
            if w_val >= h_val:
                # ถ้า w คือด้านยาว มุมจริงเทียบแนวราบคือ raw_angle
                box_angle_deg = raw_angle
            else:
                # ถ้า h คือด้านยาว ด้านยาวจะตั้งฉากกับมุมเดิม จึงต้องปรับชดเชย 90 องศา
                if raw_angle > 0:
                    box_angle_deg = raw_angle - 90
                else:
                    box_angle_deg = raw_angle + 90
        else:
            # กรณีโมเดลธรรมดา (ไม่ได้ทำ OBB) จะคำนวณทิศทางด้านยาวของกล่องแบบปกติ
            xyxy = box.xyxy[0].cpu().numpy()
            x_min, y_min, x_max, y_max = map(int, xyxy)
            p_x = int((x_min + x_max) / 2)
            p_y = int((y_min + y_max) / 2)
            w_box = x_max - x_min
            h_box = y_max - y_min
            
            # เช็คว่าด้านไหนยาวกว่าเพื่อดูแนวการวางตัวเบื้องต้น (0 หรือ 90 องศา)
            if w_box >= h_box:
                box_angle_deg = 0.0  # วางแนวนอนขนานแนวแกน Y
            else:
                box_angle_deg = 90.0 # วางแนวตั้งขนานแนวแกน X

        p_x = max(0, min(p_x, img_width - 1))
        p_y = max(0, min(p_y, img_height - 1))

        # หาค่าความลึก Median Z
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

        if current_z > 0:
            valid_candidates.append({
                'pixel_x': p_x,
                'pixel_y': p_y,
                'z_value': current_z,
                'angle': box_angle_deg
            })

    if not valid_candidates:
        print("Result: Box Not Found, height: 0 mm, X: 0 mm, Y: 0 mm, Angle: 0 deg")
        sys.exit(0)

    # คัดเลือกกล่องชั้นบนสุด (Z น้อยสุด)
    best_box = min(valid_candidates, key=lambda item: item['z_value'])
    
    pixel_x = best_box['pixel_x']
    pixel_y = best_box['pixel_y']
    box_height = best_box['z_value']
    final_angle = int(round(best_box['angle'])) # ปัดเศษมุมองศาเป็นจำนวนเต็ม

    # 🛠️ แทรกระบบวาดกรอบแยกสีตามลอจิกเดิม (ไม่เปลี่ยนสัดส่วนรูปภาพ)
    annotated_frame = c_image.copy()

    for box in detected_boxes:
        if is_obb:
            xyxyxyxy = box.xyxyxyxy[0].cpu().numpy().astype(np.int32)
            p_center_x = int(box.xywhr[0][0])
            p_center_y = int(box.xywhr[0][1])
            
            if p_center_x == pixel_x and p_center_y == pixel_y:
                color = (0, 255, 0)      # 🟢 สีเขียว (กล่องที่สูงที่สุด)
                thickness = 3
            else:
                color = (255, 0, 0)      # 🔵 สีน้ำเงิน (กล่องอื่นๆ)
                thickness = 2
                
            cv2.polylines(annotated_frame, [xyxyxyxy], isClosed=True, color=color, thickness=thickness)
        else:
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

    # 🔴 มาร์กจุดกึ่งกลางสีแดงทึบลงบนชิ้นงานที่เลือก
    cv2.circle(annotated_frame, (pixel_x, pixel_y), 6, (0, 0, 255), -1)

    # 🛠️ แทรกระบบบันทึกภาพผลลัพธ์ทับที่ตำแหน่งเดิมเพื่อส่งเข้าระบบ HMI
    output_image_path = os.path.join(save_dir, "detected_result.jpg")
    cv2.imwrite(output_image_path, annotated_frame)

    # ตรีโกณมิติแปลงมิลลิเมตร
    center_img_x = img_width / 2.0
    center_img_y = img_height / 2.0
    
    focal_length_x = img_width / (2.0 * math.tan(math.radians(66.8 / 2.0)))
    focal_length_y = img_height / (2.0 * math.tan(math.radians(55.0 / 2.0)))

    real_y = int(((pixel_x - center_img_x) * box_height) / focal_length_x)
    real_x = int(((center_img_y - pixel_y) * box_height) / focal_length_y) + 200

    # 🚀 เพิ่มการพ่นค่า Angle ออกไปที่สตริงปลายทาง
    print(f"Result: Box Found, height: {box_height} mm, X: {real_x} mm, Y: {real_y} mm, Angle: {final_angle} deg")

if __name__ == "__main__":
    main()