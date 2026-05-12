import cv2
import os

video_path = '/mnt/data/yili/RDP-VLA/data/3854/17471/336480/observations/videos/head_color.mp4'
output_dir = '/mnt/data/yili/'
frames_to_extract = [120, 220]

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("无法打开视频文件")
else:
    for frame_no in frames_to_extract:
        # 设置读取位置（OpenCV 索引从 0 开始，第 120 帧对应索引 119）
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no - 1)
        ret, frame = cap.read()
        
        if ret:
            file_name = f'frame_{frame_no}.jpg'
            cv2.imwrite(os.path.join(output_dir, file_name), frame)
            print(f"已保存第 {frame_no} 帧至: {os.path.join(output_dir, file_name)}")
        else:
            print(f"无法读取第 {frame_no} 帧")

cap.release()