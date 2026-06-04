import os
import sys
import cv2
import numpy as np
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode

def main():
    save_dir = r"C:\Users\USER\Desktop\node_red\data"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    color_path = os.path.join(save_dir, "current_color.jpg")
    depth_path = os.path.join(save_dir, "current_depth.npy")

    pipeline = Pipeline()
    config = Config()

    try:
        # 1. Setup Color Stream
        color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        color_profile = color_profiles.get_default_video_stream_profile()
        config.enable_stream(color_profile)

        # 2. Setup Depth Stream
        depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        depth_profile = depth_profiles.get_default_video_stream_profile()
        config.enable_stream(depth_profile)

        # 🛠️ CRITICAL FIX: Force Orbbec Hardware to align Depth map onto Color Camera Coordinates (D2C)
        config.set_align_mode(OBAlignMode.HW_MODE) # Hardware-accelerated alignment

        pipeline.start(config)
    except Exception as e:
        print(f"Error: Cannot connect or align Astra 2 camera - {e}")
        sys.exit(1)

    import time
    time.sleep(2.0)  # Allow sensors and Auto-Exposure to settle properly

    color_captured = False
    depth_captured = False
    c_image = None
    d_image = None

    # Loop to capture stable, populated frames
    for i in range(100):
        frames = pipeline.wait_for_frames(100)
        if frames is None:
            continue
            
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        
        if color_frame is not None and not color_captured:
            c_data = color_frame.get_data()
            c_encoded = np.frombuffer(c_data, dtype=np.uint8)
            c_image = cv2.imdecode(c_encoded, cv2.IMREAD_COLOR)
            if c_image is not None:
                color_captured = True

        if depth_frame is not None and not depth_captured:
            d_data = depth_frame.get_data()
            d_width = depth_frame.get_width()
            d_height = depth_frame.get_height()
            temp_d_image = np.frombuffer(d_data, dtype=np.uint16)
            temp_d_image = temp_d_image.reshape((d_height, d_width))
            
            # Check if depth map contains valid populated distance readings
            if np.count_nonzero(temp_d_image) > (d_width * d_height * 0.1):
                d_image = temp_d_image.copy()
                depth_captured = True

        if color_captured and depth_captured:
            break
        
        time.sleep(0.03)

    pipeline.stop()

    if c_image is None or d_image is None:
        print("Error: Failed to capture valid aligned frames")
        sys.exit(1)

    # Save matched files
    cv2.imwrite(color_path, c_image)
    np.save(depth_path, d_image)
    
    print("Success: Capture complete with perfectly ALIGNED depth map")
    sys.exit(0)

if __name__ == "__main__":
    main()