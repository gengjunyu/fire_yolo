import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import csv
import time
import threading
import os

class DetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("火灾检测系统")
        self.root.geometry("900x600")
        self.root.resizable(False, False)
        
        self.detection_logs = []
        self.alarm_active = False
        self.current_frame = None
        self.detection_info = {}
        
        self.setup_ui()
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头，将使用模拟图像")
            self.use_camera = False
        else:
            self.use_camera = True
            
        self.running = True
        self.update_thread = threading.Thread(target=self.update_frame)
        self.update_thread.start()
        
        self.alarm_thread = None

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

    def update_frame(self):
        while self.running:
            if self.use_camera:
                ret, frame = self.cap.read()
                if not ret:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "摄像头未连接", (200, 240), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
            
            frame = cv2.resize(frame, (640, 480))
            
            self.simulate_detection(frame)
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            
            self.canvas.imgtk = imgtk
            self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
            
            self.current_frame = frame
            
            time.sleep(0.03)

    def simulate_detection(self, frame):
        np.random.seed(int(time.time() * 1000) % 100000)
        objects = []
        height, width = frame.shape[:2]
        
        smoke_conf = np.random.uniform(0.0, 0.95)
        if smoke_conf > 0.3:
            x1, y1 = int(width * 0.2), int(height * 0.3)
            x2, y2 = int(width * 0.4), int(height * 0.5)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f'smoke: {smoke_conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            objects.append({'class': 'smoke', 'confidence': smoke_conf})
        
        fire_conf = np.random.uniform(0.0, 0.95)
        if fire_conf > 0.3:
            x1, y1 = int(width * 0.6), int(height * 0.5)
            x2, y2 = int(width * 0.8), int(height * 0.7)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f'fire: {fire_conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            objects.append({'class': 'fire', 'confidence': fire_conf})
        
        extinguisher_conf = np.random.uniform(0.0, 0.95)
        if extinguisher_conf > 0.5:
            x1, y1 = int(width * 0.1), int(height * 0.6)
            x2, y2 = int(width * 0.2), int(height * 0.8)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f'extinguisher: {extinguisher_conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            objects.append({'class': 'extinguisher', 'confidence': extinguisher_conf})
        
        self.detection_info = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'objects': objects
        }
        
        self.update_info_panel()
        self.check_alarm(objects)
        self.add_log(objects)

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
                
                if self.alarm_thread is None or not self.alarm_thread.is_alive():
                    self.alarm_thread = threading.Thread(target=self.sound_alarm)
                    self.alarm_thread.start()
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

    def on_closing(self):
        self.running = False
        if self.use_camera:
            self.cap.release()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = DetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()