import dearpygui.dearpygui as dpg
import cv2
import numpy as np
import time
import os
import shutil
import multiprocessing as mp
import threading
from PIL import Image

import config
from ui_themes import setup_themes_and_fonts
from camera_engine import CameraEngine
from o3d_viewer import run_o3d_viewer

REV_MAIN_IMG_W = 800
REV_MAIN_IMG_H = 450

def scan_initial_data():
    def count_files(base_path, keyword=None):
        count = 0
        if not os.path.exists(base_path): return 0
        for root, dirs, files in os.walk(base_path):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    if keyword:
                        if keyword in file: count += 1
                    else: count += 1
        return count

    man_c = count_files(os.path.join("data", "manual_defects"))
    unl_c = count_files(os.path.join("data", "unlabeled_defects"), "original")
    und_c = count_files(os.path.join("data", "undefected"))
    conf_c = count_files(os.path.join("data", "labeled_defects", "images"))
    return man_c, unl_c, und_c, conf_c

def rebuild_date_index():
    state["date_to_index"] = {}
    state["available_dates"] = []
    
    for i, path in enumerate(state["review_list"]):
        date_str = os.path.basename(os.path.dirname(path)) 
        
        if date_str not in state["date_to_index"]:
            state["date_to_index"][date_str] = i
            state["available_dates"].append(date_str)
            
    state["available_dates"].sort()

def prep_image_for_dpg(filepath, target_w, target_h):
    if not os.path.exists(filepath): return None
    img = cv2.imread(filepath)
    if img is None: return None
    img = cv2.resize(img, (target_w, target_h))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    return (img.astype(np.float32) / 255.0).ravel()

engine = CameraEngine()
m_count, u_count, cl_count, cf_count = scan_initial_data()
engine.set_initial_counts(m_count, u_count, cl_count, cf_count)

state = {
    "active_content": None, 
    "transition_val": 0.0,
    "is_sliding_forward": False,
    "is_sliding_back": False,
    "page_speed": 2.0,
    "split_val": 0.0,  
    "snap_reveal": 0.0,
    
    "inspection_opened_once": False,
    "is_inspecting": False,
    "has_snap": False,
    "snap_saved": False,
    "is_pinned": False,
    "snap_cooldown": 0.0,
    "shutter_flash_time": 0.0,
    "pending_cam_start": False,

    "displayed_snap": None,
    "clean_raw_snap": None,
    "clean_raw_depth": None,
    
    "snap_zoom_level": 1.0,
    "zoom_center_x": 0.5, 
    "zoom_center_y": 0.5,
    "is_dragging": False,
    "last_mouse_x": 0.0,
    "last_mouse_y": 0.0,
    
    "viewing_3d": False,
    "o3d_process": None,           
    "shared_depth_limit": None,    
    "shared_is_running": None,
    
    "review_list": [],
    "review_idx": 0,
    "review_orig_img": None,
    "review_def_img": None,
    "show_defect": False,
    "flip_anim_val": 0.0,
    "available_dates": [], 
    "date_to_index": {},
    "review_nav_cooldown": 0.0,

    "film_scroll_x": 0.0,
    "film_target_scroll": 0.0,
    "loaded_thumbs": [-1] * 15,
    "film_scales": [1.0] * 15,
    "active_film_idx": -1,
    "is_mouse_in_film_zone": False
}

def ease_out_quad(t):
    return 1 - (1 - t) * (1 - t)

def get_or_create_thumb(folder_path):
    if not os.path.exists(folder_path): return None
    thumb_path = os.path.join(folder_path, "thumb.jpg")
    if not os.path.exists(thumb_path):
        def_path = os.path.join(folder_path, "defect.jpg")
        orig_path = os.path.join(folder_path, "original.jpg")
        img_path = def_path if os.path.exists(def_path) else orig_path
        if not os.path.exists(img_path): return None
        img = cv2.imread(img_path)
        if img is None: return None
        thumb = cv2.resize(img, (120, 80), interpolation=cv2.INTER_AREA)
        cv2.imwrite(thumb_path, thumb)
    else:
        thumb = cv2.imread(thumb_path)
        if thumb is None: return None
        if thumb.shape[:2] != (80, 120): thumb = cv2.resize(thumb, (120, 80))
        
    thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGBA)
    return (thumb.astype(np.float32) / 255.0).ravel()

def open_inspection():
    state["active_content"] = "inspection"
    dpg.show_item("win_inspection")
    state["is_sliding_forward"] = True
    state["is_sliding_back"] = False
    
    if not state["inspection_opened_once"]:
        state["pending_cam_start"] = True
        state["inspection_opened_once"] = True
    else:
        state["pending_cam_start"] = False

def open_review():
    state["active_content"] = "review"
    load_review_list()
    dpg.show_item("win_review")
    state["is_sliding_forward"] = True
    state["is_sliding_back"] = False

def go_home():
    state["is_sliding_back"] = True
    state["is_sliding_forward"] = False
    if state["active_content"] == "inspection" and state["is_inspecting"]: toggle_inspection()
    _, u_c, _, _ = scan_initial_data()
    if dpg.does_item_exist("btn_hub_review"): dpg.configure_item("btn_hub_review", label="Review Pending")

def load_review_list():
    state["review_list"] = []
    base = os.path.join("data", "unlabeled_defects")
    if os.path.exists(base):
        for root, dirs, files in os.walk(base):
            if "original.jpg" in files and "defect.jpg" in files:
                state["review_list"].append(root)
    rebuild_date_index()
    if state["review_idx"] >= len(state["review_list"]): state["review_idx"] = 0
    state["film_target_scroll"] = state["review_idx"] * 130
    state["film_scroll_x"] = state["film_target_scroll"]
    update_review_display()

def update_review_display():
    if not state["review_list"]:
        dpg.set_value("rev_counter", "0 / 0")
        dpg.set_value("review_texture", np.zeros((REV_MAIN_IMG_H, REV_MAIN_IMG_W, 4), dtype=np.float32).ravel())
        if dpg.does_item_exist("btn_rev_prev"):
            dpg.configure_item("btn_rev_prev", show=False)
            dpg.configure_item("spacer_rev_prev", show=True)
            dpg.configure_item("btn_rev_next", show=False)
            dpg.configure_item("spacer_rev_next", show=True)
        return

    idx = state["review_idx"]
    total = len(state["review_list"])
    dpg.set_value("rev_counter", f"{idx + 1} / {total}")

    has_prev = idx > 0
    has_next = idx < total - 1
    if dpg.does_item_exist("btn_rev_prev"):
        dpg.configure_item("btn_rev_prev", show=has_prev)
        dpg.configure_item("spacer_rev_prev", show=not has_prev)
        dpg.configure_item("btn_rev_next", show=has_next)
        dpg.configure_item("spacer_rev_next", show=not has_next)

    folder = state["review_list"][idx]
    state["review_orig_img"] = prep_image_for_dpg(os.path.join(folder, "original.jpg"), REV_MAIN_IMG_W, REV_MAIN_IMG_H)
    state["review_def_img"] = prep_image_for_dpg(os.path.join(folder, "defect.jpg"), REV_MAIN_IMG_W, REV_MAIN_IMG_H)

    state["show_defect"] = False
    state["flip_anim_val"] = 0.0
    if state["review_orig_img"] is not None: dpg.set_value("review_texture", state["review_orig_img"])

    if dpg.does_item_exist("btn_current_date"):
        dpg.configure_item("btn_current_date", label=get_current_date_str())

def next_review_item():
    if not state["review_list"]: return
    if state["review_idx"] < len(state["review_list"]) - 1:
        state["review_idx"] += 1
        state["film_target_scroll"] = state["review_idx"] * 130
        update_review_display()

def prev_review_item():
    if not state["review_list"]: return
    if state["review_idx"] > 0:
        state["review_idx"] -= 1
        state["film_target_scroll"] = state["review_idx"] * 130
        update_review_display()

def review_action(action):
    if not state["review_list"]: return
    current_dir = state["review_list"][state["review_idx"]]
    try:
        date_folder_path = os.path.dirname(current_dir)
        if action == "ignore": shutil.rmtree(current_dir)
        elif action == "safe":
            save_dir = os.path.join("data", "undefected")
            os.makedirs(save_dir, exist_ok=True)
            
            max_id = 0
            for filename in os.listdir(save_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    name_part = os.path.splitext(filename)[0]
                    if name_part.startswith("cln_"):
                        try:
                            max_id = max(max_id, int(name_part.split("_")[1]))
                        except (ValueError, IndexError): pass
            
            next_id = max_id + 1
            shutil.copy(os.path.join(current_dir, "original.jpg"), os.path.join(save_dir, f"cln_{next_id}.jpg"))
            shutil.rmtree(current_dir)
            
        elif action == "confirm":
            images_dir = os.path.join("data", "labeled_defects", "images")
            labels_dir = os.path.join("data", "labeled_defects", "labels")
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(labels_dir, exist_ok=True)
            
            max_id = 0
            for filename in os.listdir(images_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    name_part = os.path.splitext(filename)[0]
                    if name_part.startswith("def_"):
                        try:
                            max_id = max(max_id, int(name_part.split("_")[1]))
                        except (ValueError, IndexError): pass
            
            next_id = max_id + 1
            new_name = f"def_{next_id}"
            
            shutil.copy(os.path.join(current_dir, "original.jpg"), os.path.join(images_dir, f"{new_name}.jpg"))
            
            txt_path = os.path.join(current_dir, "original.txt")
            if os.path.exists(txt_path):
                shutil.copy(txt_path, os.path.join(labels_dir, f"{new_name}.txt"))
                
            shutil.rmtree(current_dir)

        if os.path.exists(date_folder_path) and not os.listdir(date_folder_path): os.rmdir(date_folder_path)

        state["review_list"].pop(state["review_idx"])
        rebuild_date_index()
        if state["review_idx"] >= len(state["review_list"]): state["review_idx"] = max(0, len(state["review_list"]) - 1)
        
        state["loaded_thumbs"] = [-1] * 15
        state["film_target_scroll"] = state["review_idx"] * 130
        
        update_review_display()
        m_c, u_c, cl_c, cf_c = scan_initial_data()
        engine.set_initial_counts(m_c, u_c, cl_c, cf_c)
    except Exception as e: print(f"Review Action Error: {e}")

def get_current_date_str():
    if not state["review_list"]: return "No Pending Snaps"
    path = state["review_list"][state["review_idx"]]
    return os.path.basename(os.path.dirname(path))

def jump_to_prev_date():
    curr = get_current_date_str()
    if curr in state["available_dates"]:
        idx = state["available_dates"].index(curr)
        if idx > 0:
            prev_d = state["available_dates"][idx - 1]
            state["review_idx"] = state["date_to_index"][prev_d]
            state["film_target_scroll"] = state["review_idx"] * 130
            update_review_display()

def jump_to_next_date():
    curr = get_current_date_str()
    if curr in state["available_dates"]:
        idx = state["available_dates"].index(curr)
        if idx < len(state["available_dates"]) - 1:
            next_d = state["available_dates"][idx + 1]
            state["review_idx"] = state["date_to_index"][next_d]
            state["film_target_scroll"] = state["review_idx"] * 130
            update_review_display()

def open_calendar_modal():
    if not state["review_list"]: return
    dpg.set_value("cal_warning_text", "")
    cw, ch = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
    dpg.set_item_pos("calendar_modal", [cw // 2 - 150, ch // 2 - 150])
    dpg.show_item("calendar_modal")

def on_date_picked(sender, app_data):
    year = app_data['year'] + 1900
    month = app_data['month'] + 1
    day = app_data['month_day']
    
    target_date = f"{year:04d}-{month:02d}-{day:02d}"
    
    if target_date in state["date_to_index"]:
        state["review_idx"] = state["date_to_index"][target_date]
        state["film_target_scroll"] = state["review_idx"] * 130
        update_review_display()
        dpg.hide_item("calendar_modal")
    else:
        dpg.set_value("cal_warning_text", f"No pending snaps found for {target_date}")

def toggle_inspection():
    if state.get("cam_starting", False) or state.get("cam_stopping", False):
        return

    if not state["is_inspecting"]:
        state["cam_starting"] = True
        state["is_inspecting"] = True
        dpg.configure_item("btn_toggle_cam", label="Stop Inspection")
        dpg.bind_item_theme("btn_toggle_cam", "btn_red_theme")
        
        def _start_cam():
            success = engine.start()
            state["bg_cam_success"] = success
            state["cam_starting"] = False
        threading.Thread(target=_start_cam, daemon=True).start()
        
    else:
        state["cam_stopping"] = True
        state["is_inspecting"] = False
        dpg.configure_item("btn_toggle_cam", label="Resume Inspection")
        dpg.bind_item_theme("btn_toggle_cam", "btn_green_theme")
        
        def _stop_cam():
            engine.stop()
            state["bg_cam_stopped"] = True
            state["cam_stopping"] = False
        threading.Thread(target=_stop_cam, daemon=True).start()

def toggle_3d_view():
    eng_state = engine.get_state()
    if state["clean_raw_snap"] is None or state["clean_raw_depth"] is None or eng_state["intrinsics"] is None: return
    if not np.any(state["clean_raw_depth"]): return 
       
    state["viewing_3d"] = not state["viewing_3d"]
    if state["viewing_3d"]:
        state["shared_is_running"].value = 1
        intr_dict = {
            'w': eng_state["intrinsics"].width, 'h': eng_state["intrinsics"].height,
            'fx': eng_state["intrinsics"].fx, 'fy': eng_state["intrinsics"].fy,
            'ppx': eng_state["intrinsics"].ppx, 'ppy': eng_state["intrinsics"].ppy
        }
        p = mp.Process(target=run_o3d_viewer, args=(
            state["clean_raw_depth"], state["clean_raw_snap"], intr_dict, 
            eng_state["depth_scale"], state["shared_depth_limit"], state["shared_is_running"]
        ))
        p.start()
        state["o3d_process"] = p
        dpg.configure_item("btn_3d_view", label="Close 3D")
        dpg.bind_item_theme("btn_3d_view", "btn_red_theme")
    else:
        state["shared_is_running"].value = 0 
        if state["o3d_process"]:
            state["o3d_process"].join(timeout=1.0)
            if state["o3d_process"].is_alive(): state["o3d_process"].terminate()
            state["o3d_process"] = None
        dpg.configure_item("btn_3d_view", label="View 3D")
        dpg.bind_item_theme("btn_3d_view", "btn_blue_theme")

def toggle_pin():
    if state["has_snap"]:
        state["is_pinned"] = not state["is_pinned"]
        if state["is_pinned"]:
            dpg.configure_item("btn_pin_snap", label="Unpin Snap")
            dpg.bind_item_theme("btn_pin_snap", "btn_red_theme") 
        else:
            dpg.configure_item("btn_pin_snap", label="Pin Snap")
            dpg.bind_item_theme("btn_pin_snap", "btn_blue_theme")

def update_snap_display():
    if state["displayed_snap"] is not None:
        zoom = state["snap_zoom_level"]
        H, W, _ = state["displayed_snap"].shape
        if zoom > 1.0:
            crop_w, crop_h = int(W / zoom), int(H / zoom)
            cx, cy = int(W * state["zoom_center_x"]), int(H * state["zoom_center_y"])
            x1 = max(0, min(W - crop_w, cx - crop_w // 2))
            y1 = max(0, min(H - crop_h, cy - crop_h // 2))
            cropped_img = state["displayed_snap"][y1:y1+crop_h, x1:x1+crop_w]
            frame_to_show = cv2.resize(cropped_img, (config.CAM_WIDTH, config.CAM_HEIGHT), interpolation=cv2.INTER_LINEAR)
        else: frame_to_show = state["displayed_snap"]

        rgba_snap = cv2.cvtColor(frame_to_show, cv2.COLOR_BGR2RGBA).astype(np.float32) / 255.0
        dpg.set_value("snap_texture", rgba_snap.ravel())

def take_snap(sender=None, app_data=None, user_data=None, is_auto=False):
    eng_state = engine.get_state()
    if eng_state["latest_frame"] is not None and eng_state["clean_frame"] is not None:
        state["displayed_snap"] = eng_state["latest_frame"].copy()
        state["clean_raw_snap"] = eng_state["latest_raw_color"].copy()
        state["clean_raw_depth"] = eng_state["latest_raw_depth"].copy()
            
    if state["displayed_snap"] is not None:
        state["snap_saved"] = False 
        state["snap_zoom_level"] = 1.0 
        state["zoom_center_x"], state["zoom_center_y"] = 0.5, 0.5
        state["shutter_flash_time"] = 0.1 
        
        state["is_pinned"] = not is_auto
        if dpg.does_item_exist("btn_pin_snap"):
            if is_auto:
                dpg.configure_item("btn_pin_snap", label="Pin Snap")
                dpg.bind_item_theme("btn_pin_snap", "btn_blue_theme")
            else:
                dpg.configure_item("btn_pin_snap", label="Unpin Snap")
                dpg.bind_item_theme("btn_pin_snap", "btn_red_theme")
        
        if state["viewing_3d"]: toggle_3d_view()
        update_snap_display()
        state["has_snap"] = True
        
        if dpg.does_item_exist("btn_save_snap"):
            dpg.configure_item("btn_save_snap", label="Save")
            dpg.bind_item_theme("btn_save_snap", "btn_blue_theme")

def ignore_snap(sender=None, app_data=None, user_data=None):
    state["has_snap"] = False
    state["is_pinned"] = False
    state["snap_cooldown"] = 1.5 
    if state["viewing_3d"]: toggle_3d_view()

def save_snap():
    if state["displayed_snap"] is not None and not state["snap_saved"]:
        dpg.set_value("snap_filename_input", f"{time.strftime('%H-%M-%S')}")
        cw, ch = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
        dpg.set_item_pos("save_modal", [cw // 2 - 175, ch // 2 - 50])
        dpg.show_item("save_modal")
        dpg.focus_item("snap_filename_input")

def confirm_save(sender=None, app_data=None, user_data=None):
    if state["clean_raw_snap"] is not None and not state["snap_saved"]:
        date_folder = time.strftime("%Y-%m-%d")
        save_path = os.path.join("data", "manual_defects", date_folder)
        os.makedirs(save_path, exist_ok=True)
        user_filename = dpg.get_value("snap_filename_input").strip() 
        if not user_filename: user_filename = f"manual_defect_{time.strftime('%H-%M-%S')}"
        if not user_filename.lower().endswith(('.png', '.jpg', '.jpeg')): user_filename += ".jpg"
        cv2.imwrite(os.path.join(save_path, user_filename), state["clean_raw_snap"])
        engine.register_manual_save(state["clean_raw_snap"])
        
        state["snap_saved"] = True
        state["snap_cooldown"] = 1.5
        
        if dpg.does_item_exist("btn_save_snap"):
            dpg.configure_item("btn_save_snap", label="Saved!")
            dpg.bind_item_theme("btn_save_snap", "btn_green_theme")
        dpg.hide_item("save_modal")

def on_mouse_click(sender, app_data):
    if app_data == dpg.mvMouseButton_Left:
        if state["active_content"] == "review":
            for slot in range(15):
                if dpg.does_item_exist(f"film_img_{slot}") and dpg.is_item_shown(f"film_img_{slot}"):
                    if dpg.is_item_hovered(f"film_img_{slot}"):
                        idx = state["loaded_thumbs"][slot]
                        if 0 <= idx < len(state["review_list"]):
                            state["review_idx"] = idx
                            state["film_target_scroll"] = state["review_idx"] * 130
                            update_review_display()
                        break

def on_mouse_scroll(sender, app_data):
    if state["active_content"] == "inspection" and state["has_snap"] and dpg.is_item_hovered("snap_image_widget"):
        mouse_pos = dpg.get_mouse_pos(local=True)
        state["zoom_center_x"] = np.clip(mouse_pos[0] / config.CAM_WIDTH, 0, 1)
        state["zoom_center_y"] = np.clip(mouse_pos[1] / config.CAM_HEIGHT, 0, 1)
        state["snap_zoom_level"] = np.clip(state["snap_zoom_level"] + (0.3 if app_data > 0 else -0.3), 1.0, 8.0)
        update_snap_display()

def on_key_release(sender, app_data):
    if dpg.does_item_exist("save_modal") and dpg.is_item_shown("save_modal"):
        if app_data == dpg.mvKey_Escape: dpg.hide_item("save_modal")
        elif app_data == dpg.mvKey_Return: confirm_save()
        return  
        
    if state["active_content"] == "inspection":
        if app_data == dpg.mvKey_P: toggle_inspection()
        elif app_data == dpg.mvKey_Spacebar and state["is_inspecting"]: take_snap(is_auto=False)
        elif app_data == dpg.mvKey_S and state["has_snap"]: save_snap()
        elif app_data == dpg.mvKey_Escape and state["has_snap"]: ignore_snap()
        elif app_data == dpg.mvKey_C and state["is_inspecting"]: engine.request_calibration()

if __name__ == '__main__':
    mp.freeze_support() 
    init_depth = max(config.CONF_MIN_DIST_M, min(0.4, config.CONF_MAX_DIST_M))
    state["shared_depth_limit"] = mp.Value('f', init_depth) 
    state["shared_is_running"] = mp.Value('i', 0) 

    dpg.create_context()
    bold_font, header_font = setup_themes_and_fonts()

    try:
        with Image.open("Background.JPEG") as img:
            img_data = (np.array(img.convert('RGBA'), dtype=np.float32) / 255.0).ravel()
            w_orig, h_orig = img.size
    except: img_data, w_orig, h_orig = None, 1536, 864

    with dpg.texture_registry(show=False):
        if img_data is not None: dpg.add_static_texture(width=w_orig, height=h_orig, default_value=img_data, tag="bg_texture")
        blank = np.zeros((config.CAM_HEIGHT, config.CAM_WIDTH, 4), dtype=np.float32).ravel()
        dpg.add_dynamic_texture(width=config.CAM_WIDTH, height=config.CAM_HEIGHT, default_value=blank, tag="cv_texture")
        dpg.add_dynamic_texture(width=config.CAM_WIDTH, height=config.CAM_HEIGHT, default_value=blank, tag="snap_texture")
        blank_rev = np.zeros((REV_MAIN_IMG_H, REV_MAIN_IMG_W, 4), dtype=np.float32).ravel()
        dpg.add_dynamic_texture(width=REV_MAIN_IMG_W, height=REV_MAIN_IMG_H, default_value=blank_rev, tag="review_texture")
        
        for i in range(15):
            dpg.add_dynamic_texture(width=120, height=80, default_value=np.zeros((80, 120, 4), dtype=np.float32).ravel(), tag=f"film_tex_{i}")

    with dpg.window(tag="win_bg", no_title_bar=True, no_move=True, no_resize=True, no_scrollbar=True):
        if img_data is not None: dpg.add_image("bg_texture", tag="ui_bg_image", tint_color=[255, 255, 255, 255])

    with dpg.window(tag="win_hub", no_title_bar=True, no_move=True, no_resize=True, no_background=True, no_scrollbar=True):
        dpg.add_spacer(height=10, tag="hub_spacer_top")
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=10, tag="hub_spacer_left")
            with dpg.group():
                dpg.add_button(label="Live Inspection", tag="btn_hub_insp", width=400, height=120, callback=open_inspection)
                dpg.bind_item_theme(dpg.last_item(), "btn_blue_theme")
                dpg.add_spacer(height=20)
                dpg.add_button(label="Review Pending", tag="btn_hub_review", width=400, height=120, callback=open_review)
                dpg.bind_item_theme(dpg.last_item(), "btn_green_theme")

    with dpg.window(tag="win_inspection", show=False, no_title_bar=True, no_move=True, no_resize=True, no_scrollbar=True):
        with dpg.child_window(height=50, tag="header_panel", no_scrollbar=True):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Home", tag="btn_home_insp", width=160, height=35, callback=go_home)
                dpg.bind_item_theme(dpg.last_item(), "btn_ghost_theme")
                dpg.add_spacer(width=20)
                dpg.add_text("Elsewedy cable inspection system", color=(255, 255, 255, 0), tag="dash_title")
            
        dpg.add_spacer(height=5)
        with dpg.group(horizontal=True, horizontal_spacing=0):
            dpg.add_spacer(width=300, tag="center_spacer") 
            with dpg.group(tag="snap_column_group", show=False):
                with dpg.child_window(width=config.CAM_WIDTH + 40, height=config.BLOCK_HEIGHT, tag="snap_panel", no_scrollbar=True):
                    dpg.add_spacer(height=10)
                    dpg.add_text(" Saved Snap", color=(255, 255, 255), tag="snap_title")
                    dpg.add_separator()
                    dpg.add_spacer(height=10)
                    dpg.add_image("snap_texture", tag="snap_image_widget")
                
                with dpg.group(horizontal=True, horizontal_spacing=10):
                    btn_w = (config.CAM_WIDTH + 40 - 10) // 2 
                    dpg.add_button(label="Save", tag="btn_save_snap", width=btn_w, height=45, callback=save_snap)
                    dpg.add_button(label="View 3D", tag="btn_3d_view", width=btn_w, height=45, callback=toggle_3d_view)
                dpg.add_spacer(height=5) 
                with dpg.group(horizontal=True, horizontal_spacing=10):
                    dpg.add_button(label="Pin Snap", tag="btn_pin_snap", width=btn_w, height=45, callback=toggle_pin)
                    dpg.add_button(label="Discard", tag="btn_ignore_snap", width=btn_w, height=45, callback=ignore_snap)
                    
                dpg.bind_item_theme("btn_save_snap", "btn_blue_theme")
                dpg.bind_item_theme("btn_3d_view", "btn_blue_theme")
                dpg.bind_item_theme("btn_pin_snap", "btn_blue_theme")
                dpg.bind_item_theme("btn_ignore_snap", "btn_red_theme")

            dpg.add_spacer(width=20, tag="panel_gap", show=False)
            with dpg.group(tag="cam_column_group"):
                with dpg.child_window(width=config.CAM_WIDTH + 40, height=config.BLOCK_HEIGHT, tag="cam_panel", no_scrollbar=True):
                    dpg.add_spacer(height=10)
                    dpg.add_text(" 2D Surface Camera", color=(255, 255, 255), tag="cam_title")                    
                    dpg.add_separator()
                    dpg.add_spacer(height=10)
                    dpg.add_image("cv_texture")

                with dpg.group(horizontal=True, horizontal_spacing=0):
                    dpg.add_button(label="Initializing Camera...", tag="btn_toggle_cam", width=config.CAM_WIDTH + 40, height=45, callback=toggle_inspection)
                    dpg.bind_item_theme("btn_toggle_cam", "btn_green_theme")
                    dpg.add_spacer(width=0, tag="btn_gap", show=False)
                    dpg.add_button(label="Take a snap", tag="btn_snap", width=1, height=45, callback=take_snap, show=False)
                    dpg.bind_item_theme("btn_snap", "btn_blue_theme")

    with dpg.window(tag="win_review", show=False, no_title_bar=True, no_move=True, no_resize=True, no_scrollbar=True):
        with dpg.child_window(height=50, tag="review_header", no_scrollbar=True):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Home", tag="btn_home_rev", width=160, height=35, callback=go_home)
                dpg.bind_item_theme(dpg.last_item(), "btn_ghost_theme")
                dpg.add_spacer(width=20)
                dpg.add_text("Review Pending Detections", color=(255, 255, 255, 255), tag="rev_title")
                dpg.add_spacer(width=20, tag="rev_header_spacer")
                dpg.add_text("0 / 0", color=(0, 255, 255, 255), tag="rev_counter")

        dpg.add_spacer(height=15) 

        dpg.add_spacer(height=5)
        with dpg.group(horizontal=True, horizontal_spacing=0):
            dpg.add_spacer(width=10, tag="date_nav_spacer_left")
            dpg.add_button(label="< Day", tag="btn_prev_date", width=80, height=35, callback=jump_to_prev_date)
            dpg.bind_item_theme(dpg.last_item(), "btn_ghost_theme")
            
            dpg.add_button(label="YYYY-MM-DD", tag="btn_current_date", width=200, height=35, callback=open_calendar_modal)
            dpg.bind_item_theme(dpg.last_item(), "btn_blue_theme")
            
            dpg.add_button(label="Day >", tag="btn_next_date", width=80, height=35, callback=jump_to_next_date)
            dpg.bind_item_theme(dpg.last_item(), "btn_ghost_theme")
        dpg.add_spacer(height=5)

        with dpg.group(horizontal=True, horizontal_spacing=0):
            dpg.add_spacer(width=10, tag="rev_left_space")
            dpg.add_button(label="<", tag="btn_rev_prev", width=50, height=REV_MAIN_IMG_H, callback=prev_review_item)
            dpg.add_spacer(width=50, height=REV_MAIN_IMG_H, tag="spacer_rev_prev", show=False)
            dpg.add_spacer(width=5)
            dpg.add_image("review_texture", tag="review_image_widget")
            dpg.add_spacer(width=5)
            dpg.add_button(label=">", tag="btn_rev_next", width=50, height=REV_MAIN_IMG_H, callback=next_review_item)
            dpg.add_spacer(width=50, height=REV_MAIN_IMG_H, tag="spacer_rev_next", show=False)

        dpg.add_spacer(height=10) 
        
        with dpg.group(horizontal=True, horizontal_spacing=0):
            dpg.add_spacer(width=10, tag="rev_btn_space")
            btn_w, btn_h = 180, 45 
            dpg.add_button(label="Delete", tag="btn_rev_ignore", width=btn_w, height=btn_h, callback=lambda: review_action("ignore"))
            dpg.bind_item_theme(dpg.last_item(), "btn_gray_theme")
            dpg.add_spacer(width=15)
            dpg.add_button(label="Safe", tag="btn_rev_safe", width=btn_w, height=btn_h, callback=lambda: review_action("safe"))
            dpg.bind_item_theme(dpg.last_item(), "btn_green_theme")
            dpg.add_spacer(width=15)
            dpg.add_button(label="Defect", tag="btn_rev_defect", width=btn_w, height=btn_h, callback=lambda: review_action("confirm"))
            dpg.bind_item_theme(dpg.last_item(), "btn_red_theme")
            
        for i in range(15): dpg.add_image(f"film_tex_{i}", tag=f"film_img_{i}", show=False)

    with dpg.window(tag="save_modal", modal=True, show=False, label="Image name", no_resize=True, no_move=True, width=350):
        dpg.bind_item_theme("save_modal", "modal_theme")
        dpg.add_spacer(height=5)
        dpg.add_input_text(tag="snap_filename_input", width=320, on_enter=True, callback=confirm_save)
        dpg.add_spacer(height=15)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=125)
            dpg.add_button(label="OK", width=90, height=30, callback=confirm_save)
            dpg.bind_item_theme(dpg.last_item(), "btn_green_theme")
            dpg.add_button(label="Cancel", width=90, height=30, callback=lambda: dpg.hide_item("save_modal"))
            dpg.bind_item_theme(dpg.last_item(), "btn_red_theme")

    with dpg.window(tag="calendar_modal", modal=True, show=False, label="Select Date", no_resize=True, no_move=True, width=300):
        dpg.bind_item_theme("calendar_modal", "modal_theme")
        dpg.add_date_picker(tag="date_picker", level=0, callback=on_date_picked)
        dpg.add_spacer(height=10)
        dpg.add_text("", tag="cal_warning_text", color=(255, 100, 100))
        dpg.add_spacer(height=10)
        dpg.add_button(label="Close", width=120, height=30, callback=lambda: dpg.hide_item("calendar_modal"))
        dpg.bind_item_theme(dpg.last_item(), "btn_gray_theme")

    if bold_font:
        for tag in ["btn_hub_insp", "btn_hub_review", "cam_title", "snap_title", "btn_toggle_cam", "btn_snap", "btn_save_snap", "btn_3d_view", "btn_ignore_snap", "btn_pin_snap", "btn_rev_ignore", "btn_rev_safe", "btn_rev_defect", "btn_rev_prev", "btn_rev_next"]:
            if dpg.does_item_exist(tag): dpg.bind_item_font(tag, bold_font)

    if header_font:
        for tag in ["btn_home_insp", "btn_home_rev", "dash_title", "rev_title", "rev_counter"]:
            if dpg.does_item_exist(tag): dpg.bind_item_font(tag, header_font)

    dpg.bind_item_theme("header_panel", "header_theme")
    dpg.bind_item_theme("review_header", "header_theme")
    dpg.bind_item_theme("cam_panel", "panel_theme")
    dpg.bind_item_theme("snap_panel", "panel_theme")

    with dpg.handler_registry():
        dpg.add_mouse_click_handler(callback=on_mouse_click)
        dpg.add_mouse_wheel_handler(callback=on_mouse_scroll)
        dpg.add_key_release_handler(callback=on_key_release)

    dpg.create_viewport(title='Elsewedy Cable Defect Detection', width=1536, height=864, decorated=True)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.maximize_viewport()

    prev_time = time.perf_counter()

    while dpg.is_dearpygui_running():
        now = time.perf_counter()
        dt = min(now - prev_time, 0.1)
        prev_time = now

        if state["review_nav_cooldown"] > 0:
            state["review_nav_cooldown"] -= dt
            
        if state["active_content"] == "review" and state["review_nav_cooldown"] <= 0:
            if dpg.is_key_down(dpg.mvKey_Right):
                next_review_item()
                state["review_nav_cooldown"] = 0.05
            elif dpg.is_key_down(dpg.mvKey_Left):
                prev_review_item()
                state["review_nav_cooldown"] = 0.15
        
        cw, ch = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
        eng_state = engine.get_state()
            
        if state["viewing_3d"] and state["shared_is_running"].value == 0: toggle_3d_view() 
            
        if state["active_content"] == "inspection" and state["has_snap"]:
            if dpg.is_mouse_button_down(0):
                if not state["is_dragging"]:
                    if dpg.is_item_hovered("snap_image_widget"):
                        state["is_dragging"] = True
                        state["last_mouse_x"], state["last_mouse_y"] = dpg.get_mouse_pos()
                else:
                    mx, my = dpg.get_mouse_pos()
                    dx, dy = mx - state["last_mouse_x"], my - state["last_mouse_y"]
                    if dx != 0 or dy != 0:
                        zoom = state["snap_zoom_level"]
                        state["zoom_center_x"] -= (dx / config.CAM_WIDTH) / zoom
                        state["zoom_center_y"] -= (dy / config.CAM_HEIGHT) / zoom
                        state["zoom_center_x"] = np.clip(state["zoom_center_x"], 0, 1)
                        state["zoom_center_y"] = np.clip(state["zoom_center_y"], 0, 1)
                        state["last_mouse_x"], state["last_mouse_y"] = mx, my
                        update_snap_display()
            else: state["is_dragging"] = False

        if dpg.does_item_exist("hub_spacer_top"):
            dpg.set_item_height("hub_spacer_top", max(1, ch - 340))
            dpg.set_item_width("hub_spacer_left", max(1, (cw - 400) // 2))

        ts_dash = dpg.get_text_size("Elsewedy cable inspection system", font=header_font)
        if ts_dash and ts_dash[0] > 0: dpg.configure_item("dash_title", pos=[(cw - ts_dash[0]) / 2, (45 - ts_dash[1]) / 2])
        
        ts_rev = dpg.get_text_size("Review Pending Detections", font=header_font)
        if ts_rev and ts_rev[0] > 0:
            dpg.configure_item("rev_title", pos=[(cw - ts_rev[0]) / 2, (Header_H := 45 - ts_rev[1]) / 2])
            dpg.set_item_width("rev_header_spacer", max(1, (cw - ts_rev[0]) / 2 - 200))

        if dpg.does_item_exist("rev_left_space"):
            img_block_w = 50 + 5 + REV_MAIN_IMG_W + 5 + 50
            dpg.set_item_width("rev_left_space", max(1, (cw - img_block_w) // 2))
            btn_block_w = (180 * 3) + (15 * 2) 
            dpg.set_item_width("rev_btn_space", max(1, (cw - btn_block_w) // 2))
            
        if dpg.does_item_exist("date_nav_spacer_left"):
            nav_w = 80 + 200 + 80
            dpg.set_item_width("date_nav_spacer_left", max(1, (cw - nav_w) // 2))

        if state["active_content"] == "review":
            is_main_hovered = dpg.does_item_exist("review_image_widget") and dpg.is_item_hovered("review_image_widget")
            state["show_defect"] = is_main_hovered and dpg.is_mouse_button_down(dpg.mvMouseButton_Left)

            target_flip = 1.0 if state["show_defect"] else 0.0
            fade_speed = 8.0 
            
            if state["flip_anim_val"] != target_flip:
                if state["flip_anim_val"] < target_flip: state["flip_anim_val"] = min(target_flip, state["flip_anim_val"] + dt * fade_speed)
                else: state["flip_anim_val"] = max(target_flip, state["flip_anim_val"] - dt * fade_speed)
                
                v = state["flip_anim_val"]
                if state["review_orig_img"] is not None and state["review_def_img"] is not None:
                    blended_img = (state["review_def_img"] * v) + (state["review_orig_img"] * (1.0 - v))
                    dpg.set_value("review_texture", blended_img)

            mx, my = dpg.get_mouse_pos()
            FILM_ZONE_H = 110
            is_mouse_in_film_zone = (my > ch - FILM_ZONE_H) and len(state["review_list"]) > 0
            
            state["active_film_idx"] = state["review_idx"] 

            if is_mouse_in_film_zone:
                is_over_any_thumb = False
                for slot in range(15):
                    if dpg.does_item_exist(f"film_img_{slot}") and dpg.is_item_hovered(f"film_img_{slot}"):
                        is_over_any_thumb = True
                        break
                
                if not is_over_any_thumb:
                    TRIGGER_ZONE_W = 100 
                    if mx < TRIGGER_ZONE_W: 
                        speed_mult = (TRIGGER_ZONE_W - mx) / TRIGGER_ZONE_W
                        state["film_target_scroll"] -= 25 * speed_mult * dt * 60
                    elif mx > cw - TRIGGER_ZONE_W: 
                        speed_mult = (mx - (cw - TRIGGER_ZONE_W)) / TRIGGER_ZONE_W
                        state["film_target_scroll"] += 25 * speed_mult * dt * 60
            else:
                if state["active_film_idx"] >= 0 and state["active_film_idx"] < len(state["review_list"]):
                    state["film_target_scroll"] = state["active_film_idx"] * 130
                    
            max_scroll = max(0, (len(state["review_list"]) - 1) * 130)
            state["film_target_scroll"] = np.clip(state["film_target_scroll"], 0, max_scroll)
            state["film_scroll_x"] += (state["film_target_scroll"] - state["film_scroll_x"]) * 10.0 * dt
            
            base_x_center = (cw / 2) - 60
            
            start_idx, end_idx = 0, 0
            if len(state["review_list"]) > 0:
                start_idx = max(0, int((state["film_scroll_x"] - base_x_center - 150) / 130))
                end_idx = min(len(state["review_list"]), int((state["film_scroll_x"] - base_x_center + cw + 150) / 130) + 1)
            
            for i in range(15): dpg.hide_item(f"film_img_{i}")
            
            for idx in range(start_idx, end_idx):
                item_x = base_x_center + (idx * 130) - state["film_scroll_x"]
                slot = idx % 15 
                
                if state["loaded_thumbs"][slot] != idx:
                    tex_data = get_or_create_thumb(state["review_list"][idx])
                    if tex_data is not None: dpg.set_value(f"film_tex_{slot}", tex_data)
                    state["loaded_thumbs"][slot] = idx
                    
                dpg.show_item(f"film_img_{slot}")
                
                is_thumb_hovered = dpg.is_item_hovered(f"film_img_{slot}")
                if is_thumb_hovered:
                    dpg.move_item(f"film_img_{slot}", parent="win_review")
                target_scale = 1.35 if is_thumb_hovered else 1.0
                
                if idx == state["active_film_idx"] and not is_mouse_in_film_zone:
                    target_scale = max(target_scale, 1.2) 
                
                state["film_scales"][slot] += (target_scale - state["film_scales"][slot]) * 15.0 * dt
                s = state["film_scales"][slot]
                
                w, h = int(120 * s), int(80 * s)
                Bottom_Margin = 15
                y = (ch - Bottom_Margin) - h 
                
                dpg.set_item_width(f"film_img_{slot}", w)
                dpg.set_item_height(f"film_img_{slot}", h)
                dpg.set_item_pos(f"film_img_{slot}", [int(item_x - (w - 120)/2), int(y)])

        if "bg_cam_success" in state:
            success = state.pop("bg_cam_success")
            if success:
                state["is_inspecting"] = True
                dpg.bind_item_theme("btn_toggle_cam", "btn_red_theme")
                dpg.configure_item("btn_toggle_cam", label="Stop Inspection")
            else:
                state["is_inspecting"] = False
                dpg.configure_item("btn_toggle_cam", label="Start Inspection")
                dpg.bind_item_theme("btn_toggle_cam", "btn_green_theme")

        if state.get("bg_cam_stopped", False):
            state.pop("bg_cam_stopped")
            state["is_inspecting"] = False
            dpg.bind_item_theme("btn_toggle_cam", "btn_green_theme")
            dpg.configure_item("btn_toggle_cam", label="Resume Inspection")

        if state["is_sliding_forward"]:
            state["transition_val"] = min(1.0, state["transition_val"] + state["page_speed"] * dt)
            if state["transition_val"] >= 1.0: 
                state["is_sliding_forward"] = False
                if state.get("pending_cam_start"):
                    toggle_inspection()
                    state["pending_cam_start"] = False
                    
        elif state["is_sliding_back"]:
            state["transition_val"] = max(0.0, state["transition_val"] - state["page_speed"] * dt)
            if state["transition_val"] <= 0.0:
                state["is_sliding_back"] = False
                state["active_content"] = None
                dpg.hide_item("win_inspection")
                dpg.hide_item("win_review")

        eased_t = ease_out_quad(state["transition_val"])
        for win in ["win_bg", "win_hub", "win_inspection", "win_review"]:
            if dpg.does_item_exist(win):
                dpg.set_item_width(win, cw)
                dpg.set_item_height(win, ch)
                if win == "win_bg": dpg.set_item_pos(win, [int(-cw * eased_t * 0.5), 0])
                elif win == "win_hub": dpg.set_item_pos(win, [int(-cw * eased_t), 0])
                elif win in ["win_inspection", "win_review"]:
                    if state["active_content"] == win.split("_")[1]: dpg.set_item_pos(win, [int(cw * (1 - eased_t)), 0])
                    else: dpg.set_item_pos(win, [cw * 2, 0])

        if dpg.does_item_exist("ui_bg_image"):
            dpg.set_item_width("ui_bg_image", cw)
            dpg.set_item_height("ui_bg_image", ch)
            dpg.configure_item("ui_bg_image", tint_color=[255, 255, 255, max(0, min(255, int(255 * (1.0 - eased_t))))])

        state["snap_reveal"] += ((1.0 if state["has_snap"] else 0.0) - state["snap_reveal"]) * 10.0 * dt
        reveal_eased = ease_out_quad(state["snap_reveal"])
        current_snap_w = max(1, int((config.CAM_WIDTH + 40) * reveal_eased))
        current_gap_w = max(0, int(20 * reveal_eased))

        if state["snap_reveal"] > 0.01:
            if not dpg.is_item_shown("snap_column_group"):
                dpg.show_item("snap_column_group")
                dpg.show_item("panel_gap")
            btn_half_w = max(1, (current_snap_w - 10) // 2)
            dpg.set_item_width("snap_panel", current_snap_w)
            dpg.set_item_width("btn_save_snap", btn_half_w)
            dpg.set_item_width("btn_3d_view", current_snap_w - btn_half_w - 10)
            dpg.set_item_width("btn_pin_snap", btn_half_w)
            dpg.set_item_width("btn_ignore_snap", current_snap_w - btn_half_w - 10)
            dpg.set_item_width("panel_gap", current_gap_w)
            current_total_w = (config.CAM_WIDTH + 40) + current_gap_w + current_snap_w
        else:
            if dpg.is_item_shown("snap_column_group"):
                dpg.hide_item("snap_column_group")
                dpg.hide_item("panel_gap")
            current_total_w = config.CAM_WIDTH + 40

        if dpg.does_item_exist("center_spacer"):
            dpg.set_item_width("center_spacer", max(0, int((cw - current_total_w) / 2)))

        if dpg.does_item_exist("btn_toggle_cam"):
            target_split = 1.0 if state["active_content"] == "inspection" else 0.0
            state["split_val"] += (target_split - state["split_val"]) * 12.0 * dt
            
            if state["split_val"] > 0.01:
                if not dpg.is_item_shown("btn_snap"):
                    dpg.show_item("btn_snap")
                    dpg.show_item("btn_gap")
                split_eased = ease_out_quad(state["split_val"])
                snap_btn_w = max(1, int(((config.CAM_WIDTH + 40) - 8) // 2 * split_eased))
                dpg.set_item_width("btn_snap", snap_btn_w)
                dpg.set_item_width("btn_gap", int(8 * split_eased))
                dpg.set_item_width("btn_toggle_cam", (config.CAM_WIDTH + 40) - snap_btn_w - int(8 * split_eased))
            else:
                if dpg.is_item_shown("btn_snap"):
                    dpg.hide_item("btn_snap")
                    dpg.hide_item("btn_gap")
                dpg.set_item_width("btn_toggle_cam", config.CAM_WIDTH + 40)

        if state["is_inspecting"] and state["active_content"] == "inspection":
            if state["snap_cooldown"] > 0: state["snap_cooldown"] -= dt
            if eng_state["auto_snap_requested"]:
                engine.clear_auto_snap_flag()
                if state["snap_cooldown"] <= 0 and not state["is_pinned"]:
                    take_snap(is_auto=True)
                    state["snap_cooldown"] = 1.5
            
            if state["shutter_flash_time"] > 0:
                state["shutter_flash_time"] -= dt
                dpg.set_value("cv_texture", np.ones((config.CAM_HEIGHT, config.CAM_WIDTH, 4), dtype=np.float32).ravel())
            elif eng_state["camera_status"] == "DISCONNECTED":
                err_frame = np.zeros((config.CAM_HEIGHT, config.CAM_WIDTH, 3), dtype=np.uint8)
                cv2.putText(err_frame, "HARDWARE DISCONNECTED", (20, config.CAM_HEIGHT//2), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 4)
                dpg.set_value("cv_texture", cv2.cvtColor(err_frame, cv2.COLOR_BGR2RGBA).astype(np.float32).ravel() / 255.0)
            elif eng_state["new_frame_ready"] and eng_state["texture_data"] is not None:
                if not state["is_sliding_forward"] and not state["is_sliding_back"]:
                    dpg.set_value("cv_texture", eng_state["texture_data"])
                engine.clear_frame_flag()

        dpg.render_dearpygui_frame()

    engine.stop()
    state["shared_is_running"].value = 0
    if state["o3d_process"]:
        state["o3d_process"].join(timeout=1.0)
        if state["o3d_process"].is_alive(): state["o3d_process"].terminate()
    dpg.destroy_context()