#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import threading
import time

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from yolo_detector.msg import DetectionInfo

class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__('yolo_detector_node')
        
        self.bridge = CvBridge()
        self.use_local_camera = True
        self.cap = None
        self.running = True
        
        if YOLO_AVAILABLE:
            try:
                self.model = YOLO('/home/orangepi/yolo_ws/yolo11n.pt')
                self.get_logger().info('YOLO model loaded successfully')
            except Exception as e:
                self.get_logger().error(f'Failed to load YOLO model: {e}')
                self.model = None
        else:
            self.model = None
            self.get_logger().warn('YOLO not available, running in simulation mode')
        
        self.subscription = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.image_callback,
            10)
        
        self.detection_publisher = self.create_publisher(
            Image,
            '/yolo/detection/image',
            10)
        
        self.info_publisher = self.create_publisher(
            DetectionInfo,
            '/yolo/detection/info',
            10)
        
        self.get_logger().info('YOLO Detector Node started')
        
        self.get_logger().info('Waiting for camera image on topic: /camera/color/image_raw')
        
        self.class_colors = {
            'fire': (0, 0, 255),
            'smoke': (0, 255, 255),
            'extinguisher': (255, 0, 0),
            'person': (0, 255, 0),
            'cell phone': (128, 0, 128),
            'laptop': (0, 128, 128),
            'chair': (255, 128, 0),
            'table': (128, 255, 0)
        }
        
        self.target_classes = None

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f'Failed to convert image: {e}')
            return
        
        self.get_logger().debug(f'Received image: {cv_image.shape}')
        
        if self.model and YOLO_AVAILABLE:
            results = self.model(cv_image)
            self.process_results(cv_image, results)
        else:
            self.simulate_detection(cv_image)

    def process_results(self, cv_image, results):
        classes = []
        confidences = []
        bboxes = []
        
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                
                if self.target_classes is None or cls_name in self.target_classes:
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    color = self.class_colors.get(cls_name, (255, 255, 255))
                    cv2.rectangle(cv_image, (x1, y1), (x2, y2), color, 2)
                    label = f'{cls_name}: {conf:.2f}'
                    cv2.putText(cv_image, label, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    classes.append(cls_name)
                    confidences.append(conf)
                    bboxes.extend([x1, y1, x2, y2])
        
        self.publish_results(cv_image, classes, confidences, bboxes)

    def simulate_detection(self, cv_image):
        np.random.seed(int(self.get_clock().now().nanoseconds / 1000000))
        
        classes = []
        confidences = []
        bboxes = []
        
        height, width = cv_image.shape[:2]
        
        smoke_conf = np.random.uniform(0.0, 0.95)
        if smoke_conf > 0.3:
            x1, y1 = int(width * 0.2), int(height * 0.3)
            x2, y2 = int(width * 0.4), int(height * 0.5)
            cv2.rectangle(cv_image, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(cv_image, f'smoke: {smoke_conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            classes.append('smoke')
            confidences.append(smoke_conf)
            bboxes.extend([x1, y1, x2, y2])
        
        fire_conf = np.random.uniform(0.0, 0.95)
        if fire_conf > 0.3:
            x1, y1 = int(width * 0.6), int(height * 0.5)
            x2, y2 = int(width * 0.8), int(height * 0.7)
            cv2.rectangle(cv_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(cv_image, f'fire: {fire_conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            classes.append('fire')
            confidences.append(fire_conf)
            bboxes.extend([x1, y1, x2, y2])
        
        extinguisher_conf = np.random.uniform(0.0, 0.95)
        if extinguisher_conf > 0.5:
            x1, y1 = int(width * 0.1), int(height * 0.6)
            x2, y2 = int(width * 0.2), int(height * 0.8)
            cv2.rectangle(cv_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(cv_image, f'extinguisher: {extinguisher_conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            classes.append('extinguisher')
            confidences.append(extinguisher_conf)
            bboxes.extend([x1, y1, x2, y2])
        
        self.publish_results(cv_image, classes, confidences, bboxes)

    def camera_loop(self):
        while self.running and self.cap.isOpened():
            ret, cv_image = self.cap.read()
            if not ret:
                self.get_logger().warn('Failed to read frame from camera')
                break
            
            if self.model and YOLO_AVAILABLE:
                results = self.model(cv_image)
                self.process_results(cv_image, results)
            else:
                self.simulate_detection(cv_image)
            
            cv2.waitKey(1)
    
    def simulation_loop(self):
        frame_count = 0
        while self.running:
            cv_image = np.zeros((480, 640, 3), dtype=np.uint8)
            
            bg_color = (200, 200, 200)
            cv_image[:] = bg_color
            
            frame_count += 1
            
            cv2.putText(cv_image, f'Simulation Frame: {frame_count}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            
            if self.model and YOLO_AVAILABLE:
                results = self.model(cv_image)
                self.process_results(cv_image, results)
            else:
                self.simulate_detection(cv_image)
            
            time.sleep(0.1)
    
    def publish_results(self, cv_image, classes, confidences, bboxes):
        detection_msg = self.bridge.cv2_to_imgmsg(cv_image, 'bgr8')
        self.detection_publisher.publish(detection_msg)
        
        info_msg = DetectionInfo()
        info_msg.header.stamp = self.get_clock().now().to_msg()
        info_msg.timestamp = self.get_clock().now().nanoseconds / 1e9
        info_msg.object_count = len(classes)
        info_msg.classes = classes
        info_msg.confidences = confidences
        info_msg.bboxes = bboxes
        self.info_publisher.publish(info_msg)

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()