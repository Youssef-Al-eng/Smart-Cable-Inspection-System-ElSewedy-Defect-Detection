import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import cv2
import numpy as np
import copy
import config

# ---------------- ALGORITHMS ----------------
def calculate_deviation_heatmap(pcd, plane_model, heatmap_range=0.002):
    [a, b, c, d] = plane_model
    points = np.asarray(pcd.points)
    if len(points) == 0: return pcd

    normal = np.array([a, b, c])
    deviation = np.dot(points, normal) + d
    
    colors = np.zeros_like(points)
    scale = 1.0 / heatmap_range 
    
    abs_dev = np.abs(deviation)
    saturation = np.clip(abs_dev * scale, 0, 1)
    
    mask_pos = deviation > 0
    mask_neg = deviation <= 0
    
    colors[mask_pos, 0] = saturation[mask_pos]
    colors[mask_pos, 1] = 1.0 - saturation[mask_pos]
    colors[mask_pos, 2] = 0
    
    colors[mask_neg, 0] = 0
    colors[mask_neg, 1] = 1.0 - saturation[mask_neg]
    colors[mask_neg, 2] = saturation[mask_neg]
    
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def create_base_cloud(raw_depth, raw_color, intrinsics, depth_scale, limit_m):
    max_d = int(limit_m / depth_scale) if depth_scale > 0 else int(limit_m * 1000)
    proc_depth = raw_depth.copy()
    proc_depth[proc_depth > max_d] = 0
    rgb = cv2.cvtColor(raw_color, cv2.COLOR_BGR2RGB)

    o3d_d = o3d.geometry.Image(proc_depth)
    scale = 1.0 / depth_scale if depth_scale > 0 else 1000.0

    rgbd_nat = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(rgb), o3d_d, depth_scale=scale, depth_trunc=3.0, convert_rgb_to_intensity=False)
    
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_nat, intrinsics)
    pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    pcd = pcd.voxel_down_sample(voxel_size=0.002)
    
    return pcd

# ---------------- VIEWER PROCESS ----------------
def run_o3d_viewer(raw_depth, raw_color, intr_dict, depth_scale, shared_depth_limit, shared_is_running):
    intrinsics = o3d.camera.PinholeCameraIntrinsic(
        intr_dict['w'], intr_dict['h'], intr_dict['fx'], intr_dict['fy'], intr_dict['ppx'], intr_dict['ppy']
    )
    
    gui.Application.instance.initialize()
    window = gui.Application.instance.create_window("Advanced 3D Inspection", 1200, 800)
    
    widget3d = gui.SceneWidget()
    widget3d.scene = rendering.Open3DScene(window.renderer)
    
    mat = rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = 3.0

    plane_model = None
    spacing_m = 0.3
    current_limit = shared_depth_limit.value
    pcd_rgb = o3d.geometry.PointCloud()
    pcd_heat = o3d.geometry.PointCloud()

    def update_scene():
        nonlocal pcd_rgb, pcd_heat
        widget3d.scene.remove_geometry("rgb")
        widget3d.scene.remove_geometry("heat")
        
        pcd_rgb = create_base_cloud(raw_depth, raw_color, intrinsics, depth_scale, current_limit)
        pcd_heat = copy.deepcopy(pcd_rgb)
        
        if plane_model is not None:
            pcd_heat = calculate_deviation_heatmap(pcd_heat, plane_model)
        else:
            pts = np.asarray(pcd_heat.points)
            if len(pts) > 0:
                z_vals = pts[:, 2]
                min_z, max_z = z_vals.min(), z_vals.max()
                rng = max_z - min_z if (max_z - min_z) > 0 else 1.0
                norm = (z_vals - min_z) / rng
                cmap = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
                cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB).reshape(-1, 3) / 255.0
                pcd_heat.colors = o3d.utility.Vector3dVector(cmap)
                
        pcd_heat.translate((spacing_m, 0, 0))
        
        widget3d.scene.add_geometry("rgb", pcd_rgb, mat)
        widget3d.scene.add_geometry("heat", pcd_heat, mat)
        
        bounds = widget3d.scene.bounding_box
        if not bounds.is_empty():
            widget3d.setup_camera(60.0, bounds, bounds.get_center())

    em = window.theme.font_size
    panel = gui.Vert(0, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))
    
    lbl_title = gui.Label("3D Defect Analysis")
    lbl_status = gui.Label("Status: Standard Min-Max Map")
    lbl_status.text_color = gui.Color(0.5, 0.5, 0.5)
    
    lbl_radius = gui.Label("Est. Radius: N/A")
    lbl_radius.text_color = gui.Color(1.0, 0.5, 0.0)

    btn_fit = gui.Button("Fit Background Plane (Advanced)")
    def on_fit():
        nonlocal plane_model
        if len(pcd_rgb.points) < 100: return
        try:
            lbl_status.text = "Status: Fitting Plane..."
            gui.Application.instance.post_to_main_thread(window, _run_ransac)
        except Exception as e:
            lbl_status.text = f"Error: {e}"
            lbl_status.text_color = gui.Color(1.0, 0.0, 0.0)

    def _run_ransac():
        nonlocal plane_model
        model, inliers = pcd_rgb.segment_plane(distance_threshold=0.002, ransac_n=3, num_iterations=2000)
        plane_model = model
        
        pts = np.asarray(pcd_rgb.points)
        if len(pts) > 0:
            z_vals = pts[:, 2]
            depth_range = np.max(z_vals) - np.min(z_vals)
            radius_mm = (depth_range * 1000) / 2.0 
            lbl_radius.text = f"Est. Radius: {radius_mm:.1f} mm"
            
        lbl_status.text = "Status: Plane-Referenced Map Active"
        lbl_status.text_color = gui.Color(0.0, 1.0, 0.0)
        
        update_scene()
            
    btn_fit.set_on_clicked(on_fit)

    slider = gui.Slider(gui.Slider.DOUBLE)
    slider.set_limits(config.CONF_MIN_DIST_M, config.CONF_MAX_DIST_M)
    slider.double_value = current_limit
    def on_slider(val):
        nonlocal current_limit
        current_limit = val
        shared_depth_limit.value = val
        update_scene()
    slider.set_on_value_changed(on_slider)

    btn_reset = gui.Button("Reset Camera")
    def on_reset():
        bounds = widget3d.scene.bounding_box
        if not bounds.is_empty():
            widget3d.setup_camera(60.0, bounds, bounds.get_center())
    btn_reset.set_on_clicked(on_reset)

    panel.add_child(lbl_title)
    panel.add_child(gui.Label(""))
    panel.add_child(gui.Label("Clip Background (m):"))
    panel.add_child(slider)
    panel.add_child(gui.Label(""))
    panel.add_child(btn_fit)
    panel.add_child(lbl_status)
    panel.add_child(lbl_radius)
    panel.add_child(gui.Label(""))
    panel.add_child(btn_reset)

    def on_layout(layout_context):
        r = window.content_rect
        widget3d.frame = r
        pref = panel.calc_preferred_size(layout_context, gui.Widget.Constraints())
        panel.frame = gui.Rect(r.get_right() - pref.width, r.y, pref.width, min(r.height, pref.height))

    window.set_on_layout(on_layout)
    window.add_child(widget3d)
    window.add_child(panel)

    def on_close():
        shared_is_running.value = 0
        return True
    window.set_on_close(on_close)

    gui.Application.instance.post_to_main_thread(window, update_scene)

    gui.Application.instance.run()