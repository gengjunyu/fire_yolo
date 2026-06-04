#!/usr/bin/env python3
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image as PILImage, ImageTk
import csv
import time
import threading
import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from yolo_detector.msg import DetectionInfo

class DetectionGUINode(Node):
    def __init__(self):
        super().__init__('detection_gui_node')
        
        self.bridge = CvBridge()
        
        self.subscription_image = self.create_subscription(
            Image,
            '/yolo/detection/image',
            self.image_callback,
            10)
        
        self.subscription_info = self.create_subscription(
            DetectionInfo,
            '/yolo/detection/info',
            self.info_callback,
            10)
        
        self.detection_logs = []
        self.alarm_active = False
        self.current_frame = None
        self.detection_info = {
            'timestamp': '--:--:--',
            'objects': []
        }
        
        self.rclpy_thread = threading.Thread(target=self.spin_rclpy)
        self.rclpy_thread.daemon = True
        self.rclpy_thread.start()
        
        self.root = tk.Tk()
        self.root.title("火灾检测系统")
        self.root.geometry("900x600")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        self.setup_ui()
        
        self.root.mainloop()

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        left_frame = ttk.Frame(main_frame)
        left_frame.grid(row=0, column=0, padx=10, pady=5, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        right_frame = ttk.Frame(main_frame)
        right_frame.grid(row=0, column=1, padx=10, pady=5, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.video_label = ttk.Label(left_frame, text="标注视频显示区")
        self.video_label.grid(row=0, column=0, pady=(0, 5))
        
        self.canvas = tk.Canvas(left_frame, width=640, height=480, bg='gray')
        self.canvas.grid(row=1, column=0)
        
        self.alarm_frame = ttk.LabelFrame(left_frame, text="报警模块")
        self.alarm_frame.grid(row=2, column=0, pady=10, sticky=(tk.W, tk.E))
        
        self.alarm_label = ttk.Label(self.alarm_frame, text="状态: 正常", font=('Arial', 16))
        self.alarm_label.grid(row=0, column=0, padx=10, pady=10)
        
        self.alarm_status = ttk.Label(self.alarm_frame, text="", font=('Arial', 20, 'bold'))
        self.alarm_status.grid(row=1, column=0, padx=10, pady=5)
        
        self.info_frame = ttk.LabelFrame(right_frame, text="检测信息区")
        self.info_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        self.time_label = ttk.Label(self.info_frame, text="检测时间: --:--:--", font=('Arial', 12))
        self.time_label.grid(row=0, column=0, padx=10, pady=5, sticky=tk.W)
        
        self.count_label = ttk.Label(self.info_frame, text="目标数量: 0", font=('Arial', 12))
        self.count_label.grid(row=1, column=0, padx=10, pady=5, sticky=tk.W)
        
        self.objects_frame = ttk.Frame(self.info_frame)
        self.objects_frame.grid(row=2, column=0, padx=10, pady=5, sticky=(tk.W, tk.E))
        
        self.object_labels = []
        
        self.log_button = ttk.Button(right_frame, text="保存日志", command=self.save_logs)
        self.log_button.grid(row=1, column=0, pady=10, sticky=(tk.W, tk.E))
        
        self.log_count_label = ttk.Label(right_frame, text=f"日志记录数: {len(self.detection_logs)}")
        self.log_count_label.grid(row=2, column=0, pady=5)

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            cv_image = cv2.resize(cv_image, (640, 480))
            frame_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            img = PILImage.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)

            # 必须在主线程更新UI（Tkinter非线程安全）
            self.root.after(0, lambda: self._update_canvas(imgtk))
            
            self.current_frame = cv_image
        except Exception as e:
            self.get_logger().error(f'Failed to process image: {e}')

    def _update_canvas(self, imgtk):
        """在主线程中更新Canvas显示"""
        self.canvas.delete("all")
        self.canvas.imgtk = imgtk
        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)

    def info_callback(self, msg):
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(msg.timestamp))
        
        objects = []
        for i in range(msg.object_count):
            if i < len(msg.classes) and i < len(msg.confidences):
                objects.append({
                    'class': msg.classes[i],
                    'confidence': msg.confidences[i]
                })
        
        self.detection_info = {
            'timestamp': timestamp,
            'objects': objects
        }
        
        # 必须在主线程更新UI
        self.root.after(0, self.update_info_panel)
        self.root.after(0, lambda: self.check_alarm(objects))
        self.root.after(0, lambda: self.add_log(objects))

    def update_info_panel(self):
        self.time_label.config(text=f"检测时间: {self.detection_info['timestamp']}")
        self.count_label.config(text=f"目标数量: {len(self.detection_info['objects'])}")
        
        for label in self.object_labels:
            label.destroy()
        self.object_labels.clear()
        
        row = 0
        for obj in self.detection_info['objects']:
            label = ttk.Label(self.objects_frame, 
                            text=f"{obj['class']}: {obj['confidence']:.2f}")
            label.grid(row=row, column=0, sticky=tk.W)
            self.object_labels.append(label)
            row += 1

    def check_alarm(self, objects):
        fire_detected = any(obj['class'] == 'fire' and obj['confidence'] >= 0.8 for obj in objects)
        smoke_detected = any(obj['class'] == 'smoke' and obj['confidence'] >= 0.8 for obj in objects)
        
        if fire_detected or smoke_detected:
            if not self.alarm_active:
                self.alarm_active = True
                self.alarm_label.config(text="状态: 报警", foreground='red')
                self.alarm_status.config(text="火灾预警", foreground='red')
                
                threading.Thread(target=self.sound_alarm, daemon=True).start()
        else:
            self.alarm_active = False
            self.alarm_label.config(text="状态: 正常", foreground='black')
            self.alarm_status.config(text="", foreground='black')

    def sound_alarm(self):
        while self.alarm_active:
            os.system('play -nq -t alsa synth 0.5 sine 800 2>/dev/null || true')
            time.sleep(0.5)

    def add_log(self, objects):
        log_entry = {
            'timestamp': self.detection_info['timestamp'],
            'object_count': len(objects),
            'objects': objects
        }
        self.detection_logs.append(log_entry)
        self.log_count_label.config(text=f"日志记录数: {len(self.detection_logs)}")
        
        if len(self.detection_logs) > 1000:
            self.detection_logs = self.detection_logs[-1000:]

    def save_logs(self):
        if not self.detection_logs:
            messagebox.showinfo("提示", "暂无日志记录")
            return
        
        filename = f"detection_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join(os.getcwd(), filename)
        
        try:
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['时间戳', '目标数量', '目标类别', '置信度'])
                
                for log in self.detection_logs:
                    if log['objects']:
                        for obj in log['objects']:
                            writer.writerow([
                                log['timestamp'],
                                log['object_count'],
                                obj['class'],
                                f"{obj['confidence']:.2f}"
                            ])
                    else:
                        writer.writerow([log['timestamp'], 0, '-', '-'])
            
            messagebox.showinfo("成功", f"日志已保存至:\n{filepath}")
        except Exception as e:
            messagebox.showerror("错误", f"保存日志失败: {str(e)}")

    def spin_rclpy(self):
        rclpy.spin(self)

    def on_closing(self):
        self.alarm_active = False
        self.destroy_node()
        self.root.destroy()

def main(args=None):
    rclpy.init(args=args)
    node = DetectionGUINode()
    rclpy.shutdown()

if __name__ == "__main__":
    main()