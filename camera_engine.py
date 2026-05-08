import cv2
import numpy as np
import time
import threading
import queue
import pyrealsense2 as rs
import torch
import os  
import config

# ---------------- YOLO SETUP ----------------
try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None
    print(f"Warning: YOLO library not found. Error: {e}")

class CameraEngine:
    def __init__(self):
        self.running = False
        self.lock = threading.Lock()
        
        self.texture_data = None
        self.new_frame_ready = False
        self.camera_status = "OK"
        self.cam_fps = 0.0

        self.manual_count = 0
        self.unlabeled_count = 0
        self.undefected_count = 0
        self.confirmed_count = 0
        
        self.last_defect_time = 0.0
        self.last_clean_time = 0.0
        
        self.last_clean_frame = None
        self.last_defect_frame = None 
        
        self.latest_raw_color = None
        self.latest_raw_depth = None
        self.clean_frame = None
        self.latest_frame = None
        
        self.calibrate_requested = False
        self.auto_snap_requested = False
        
        self.rs_pipeline = None
        self.rs_align = None
        self.rs_temporal_filter = None
        self.rs_threshold_filter = None
        self.rs_intrinsics = None
        self.rs_depth_scale = 0.001
        
        self.camera_thread = None
        self.yolo_thread = None
        self.frame_queue = queue.Queue(maxsize=1)
        self.io_queue = queue.Queue()
        self.io_thread = None
        self.yolo_model = None
        self.ui_device_text = "[YOLO ERROR]"
        self._init_yolo()

    def _init_yolo(self):
        if YOLO is not None:
            try:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                self.yolo_model = YOLO(config.YOLO_MODEL_PATH)
                self.yolo_model.to(device)
                self.ui_device_text = f"[YOLO ACTIVE - {device.upper()}]"
            except Exception as e:
                self.yolo_model = None

    def set_initial_counts(self, manual, unlabeled, undefected, confirmed=0):
        with self.lock:
            self.manual_count = manual
            self.unlabeled_count = unlabeled
            self.undefected_count = undefected
            self.confirmed_count = confirmed
            print(f"State -> Man: {manual} | Unl: {unlabeled} | Conf: {confirmed} | Cln: {undefected}")

    def register_manual_save(self, frame):
        with self.lock:
            self.manual_count += 1
            self.last_defect_time = time.time()
            if frame is not None:
                self.last_defect_frame = frame.copy()

    def _check_similarity(self, img1, img2):
        if img1 is None or img2 is None: return 0.0
        i1 = cv2.resize(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), (64, 64))
        i2 = cv2.resize(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), (64, 64))
        diff = cv2.absdiff(i1, i2)
        return 1.0 - (np.mean(diff) / 255.0)

    def start(self):
        if self.running: return True
        try:
            self.camera_status = "OK"
            self.rs_pipeline = rs.pipeline()
            rs_config = rs.config()
            rs_config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, config.CAM_FPS)
            rs_config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, config.CAM_FPS)
            
            profile = self.rs_pipeline.start(rs_config)
            self.rs_align = rs.align(rs.stream.color)
            
            self.rs_intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.rs_depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

            self.rs_temporal_filter = rs.temporal_filter()
            self.rs_temporal_filter.set_option(rs.option.filter_smooth_alpha, config.CONF_SMOOTH_ALPHA)
            self.rs_temporal_filter.set_option(rs.option.filter_smooth_delta, config.CONF_SMOOTH_DELTA)
            self.rs_temporal_filter.set_option(rs.option.holes_fill, 3)

            self.rs_threshold_filter = rs.threshold_filter()
            self.rs_threshold_filter.set_option(rs.option.min_distance, config.CONF_MIN_DIST_M) 
            self.rs_threshold_filter.set_option(rs.option.max_distance, config.CONF_MAX_DIST_M)
            
            self.running = True
            
            self.camera_thread = threading.Thread(target=self._camera_worker, daemon=True)
            self.yolo_thread = threading.Thread(target=self._yolo_worker, daemon=True)
            
            self.camera_thread.start()
            self.yolo_thread.start()
            self.io_thread = threading.Thread(target=self._io_worker, daemon=True)
            self.io_thread.start()
            return True
        except RuntimeError:
            self.rs_pipeline = None
            self.running = False
            return False

    def stop(self):
        self.running = False
        try:
            while not self.frame_queue.empty():
                self.frame_queue.get_nowait()
        except queue.Empty: pass

        while not self.io_queue.empty():
            time.sleep(0.1)
            
        if self.io_thread:
            self.io_thread.join(timeout=1.0)
            self.io_thread = None

        if self.camera_thread:
            self.camera_thread.join(timeout=1.0)
            self.camera_thread = None
        if self.yolo_thread:
            self.yolo_thread.join(timeout=1.0)
            self.yolo_thread = None
        if self.rs_pipeline:
            self.rs_pipeline.stop()
            self.rs_pipeline = None
            self.rs_align = None

    def request_calibration(self):
        with self.lock: self.calibrate_requested = True

    def get_state(self):
        with self.lock:
            return {
                "running": self.running,
                "new_frame_ready": self.new_frame_ready,
                "texture_data": self.texture_data,
                "camera_status": self.camera_status,
                "auto_snap_requested": self.auto_snap_requested,
                "latest_raw_color": self.latest_raw_color,
                "latest_raw_depth": self.latest_raw_depth,
                "clean_frame": self.clean_frame,
                "latest_frame": self.latest_frame,
                "intrinsics": self.rs_intrinsics,
                "depth_scale": self.rs_depth_scale,
                "unlabeled_count": self.unlabeled_count
            }

    def clear_frame_flag(self):
        with self.lock: self.new_frame_ready = False
            
    def clear_auto_snap_flag(self):
        with self.lock: self.auto_snap_requested = False

    def _camera_worker(self):
        fps_start_time = time.time()
        frame_count = 0
        fail_count = 0  
        
        while self.running:
            if self.rs_pipeline is None:
                time.sleep(0.01)
                continue
                
            if self.calibrate_requested:
                self._perform_soft_calibration()
                
            try:
                success, frames = self.rs_pipeline.try_wait_for_frames(timeout_ms=50)
                
                if not success:
                    fail_count += 1
                    if fail_count > 30: 
                        with self.lock: self.camera_status = "DISCONNECTED"
                    continue
                    
                fail_count = 0
                with self.lock: self.camera_status = "OK"
                    
                aligned = self.rs_align.process(frames)
                depth_frame = aligned.get_depth_frame()
                color_frame = aligned.get_color_frame()
                
                if not color_frame or not depth_frame: continue
                    
                depth_frame = self.rs_temporal_filter.process(depth_frame)
                depth_frame = self.rs_threshold_filter.process(depth_frame)
                
                raw_c = cv2.cvtColor(np.asanyarray(color_frame.get_data()), cv2.COLOR_RGB2BGR)
                raw_d = np.asanyarray(depth_frame.get_data())
                c_frame = cv2.resize(raw_c.copy(), (config.CAM_WIDTH, config.CAM_HEIGHT))
                
                with self.lock:
                    self.latest_raw_color = raw_c
                    self.latest_raw_depth = raw_d
                    self.clean_frame = c_frame

                try:
                    self.frame_queue.put_nowait(c_frame)
                except queue.Full:
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait(c_frame)
                    except queue.Empty: pass

                frame_count += 1
                now = time.time()
                if now - fps_start_time >= 1.0:
                    self.cam_fps = frame_count / (now - fps_start_time)
                    frame_count = 0
                    fps_start_time = now
                    
            except Exception:
                with self.lock: self.camera_status = "DISCONNECTED"
                time.sleep(0.05)

    def _yolo_worker(self):
        while self.running:
            try:
                frame_to_process = self.frame_queue.get(timeout=0.1)
            except queue.Empty: continue

            annotated_frame = frame_to_process.copy()
            auto_snap = False
            clean_snap = False
            current_time = time.time()
            
            if self.yolo_model:
                results = self.yolo_model(frame_to_process, verbose=False)
                annotated_frame = results[0].plot() 
                
                has_defect = len(results[0].boxes) > 0
                extracted_labels = []
                
                if has_defect:
                    if getattr(results[0], 'masks', None) is not None and results[0].masks is not None:
                        for mask, box in zip(results[0].masks.xyn, results[0].boxes):
                            class_id = int(box.cls[0])
                            coords = " ".join([f"{c[0]:.6f} {c[1]:.6f}" for c in mask])
                            extracted_labels.append(f"{class_id} {coords}")
                    elif results[0].boxes is not None:
                        for box in results[0].boxes:
                            class_id = int(box.cls[0])
                            x, y, w, h = box.xywhn[0]
                            extracted_labels.append(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                            
                    if (current_time - self.last_defect_time) >= config.CONF_UNLABELED_SNAP_COOLDOWN_S:
                        auto_snap = True
                        self.last_defect_time = current_time
                        self.last_defect_frame = frame_to_process.copy()
                        with self.lock: self.unlabeled_count += 1
                else:
                    with self.lock:
                        total_defects = self.manual_count + self.confirmed_count
                        ratio = min(config.CONF_TARGET_CLEAN_RATIO, 0.99)
                        target_clean = int((ratio * total_defects) / (1.0 - ratio))
                        deficit = target_clean - self.undefected_count
                    if deficit > 0:
                        time_since_defect = current_time - self.last_defect_time
                        time_since_clean = current_time - self.last_clean_time
                        
                        if time_since_defect >= config.CONF_CLEAN_SNAP_COOLDOWN_S and time_since_clean >= config.CONF_CLEAN_SNAP_COOLDOWN_S:
                            sim_clean = self._check_similarity(frame_to_process, self.last_clean_frame)
                            sim_defect = self._check_similarity(frame_to_process, self.last_defect_frame)
                            
                            if sim_clean < config.CONF_SIMILARITY_THRESHOLD and sim_defect < config.CONF_SIMILARITY_THRESHOLD:
                                clean_snap = True
                                self.last_clean_time = current_time
                                self.last_clean_frame = frame_to_process.copy()
                                with self.lock: self.undefected_count += 1

            if auto_snap:
                date_folder = time.strftime("%Y-%m-%d")
                timestamp = time.strftime("%H-%M-%S")
                save_path = os.path.join("data", "unlabeled_defects", date_folder, timestamp)
                
                self.io_queue.put({
                    "type": "auto_defect",
                    "save_path": save_path,
                    "orig_img": frame_to_process.copy(),
                    "def_img": annotated_frame.copy(),
                    "labels": extracted_labels
                })

            if clean_snap:
                self.io_queue.put({
                    "type": "clean",
                    "img": frame_to_process.copy()
                })

            rgba_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGBA)
            rgba_frame = rgba_frame.astype(np.float32) / 255.0
            tex_data = rgba_frame.ravel()
            
            with self.lock:
                self.latest_frame = annotated_frame
                self.texture_data = tex_data
                self.new_frame_ready = True
                if auto_snap: self.auto_snap_requested = True

    def _perform_soft_calibration(self):
        try:
            prof = self.rs_pipeline.get_active_profile()
            dev = prof.get_device()
            ds = dev.first_depth_sensor()
            try:
                cs = dev.first_color_sensor()
                has_color = True
            except RuntimeError:
                has_color = False

            roi = rs.region_of_interest()
            roi.min_x, roi.min_y = 160, 120
            roi.max_x, roi.max_y = 480, 360
            
            if ds.is_roi_sensor(): ds.as_roi_sensor().set_region_of_interest(roi)
            if has_color and cs.is_roi_sensor(): cs.as_roi_sensor().set_region_of_interest(roi)

            if ds.supports(rs.option.laser_power):
                max_laser = ds.get_option_range(rs.option.laser_power).max
                ds.set_option(rs.option.laser_power, max_laser)
            
            if ds.supports(rs.option.enable_auto_exposure):
                ds.set_option(rs.option.enable_auto_exposure, 1)
            if has_color and cs.supports(rs.option.enable_auto_exposure):
                cs.set_option(rs.option.enable_auto_exposure, 1)
        except Exception: pass
        finally:
            with self.lock: self.calibrate_requested = False

# ---------------- DISK I/O WORKER (ASYNC SAVING) ----------------
    def _io_worker(self):
        while self.running:
            try:
                task = self.io_queue.get(timeout=0.1)
            except queue.Empty: 
                continue

            task_type = task.get("type")
            
            try:
                if task_type == "auto_defect":
                    save_path = task["save_path"]
                    orig_img = task["orig_img"]
                    def_img = task["def_img"]
                    labels = task.get("labels", [])
                    
                    os.makedirs(save_path, exist_ok=True)
                    cv2.imwrite(os.path.join(save_path, "original.jpg"), orig_img)
                    cv2.imwrite(os.path.join(save_path, "defect.jpg"), def_img)
                    
                    thumb = cv2.resize(def_img, (120, 80), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(os.path.join(save_path, "thumb.jpg"), thumb)
                    
                    if labels:
                        with open(os.path.join(save_path, "original.txt"), "w") as f:
                            f.write("\n".join(labels))

                elif task_type == "clean":
                    img = task["img"]
                    
                    save_dir = os.path.join("data", "undefected")
                    os.makedirs(save_dir, exist_ok=True)
                    
                    max_id = 0
                    for filename in os.listdir(save_dir):
                        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                            name_part = os.path.splitext(filename)[0]
                            if name_part.startswith("cln_"):
                                try:
                                    max_id = max(max_id, int(name_part.split("_")[1]))
                                except ValueError: pass
                                
                    next_id = max_id + 1
                    cv2.imwrite(os.path.join(save_dir, f"cln_{next_id}.jpg"), img)
            except Exception as e:
                print(f"I/O Worker Error: {e}")
            finally:
                self.io_queue.task_done()