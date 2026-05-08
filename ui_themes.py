# ui_themes.py
import dearpygui.dearpygui as dpg
import os

def setup_themes_and_fonts():
    """Initializes all custom fonts and themes for the application."""
    
    # 1. Load Fonts
    bold_font = None
    header_font = None
    with dpg.font_registry():
        font_paths = ["C:/Windows/Fonts/arialbd.ttf", "arialbd.ttf"]
        for path in font_paths:
            if os.path.exists(path):
                bold_font = dpg.add_font(path, 42)
                header_font = dpg.add_font(path, 18) # خط ناعم ومناسب للبار العلوي
                break

    # 2. Build Themes
    with dpg.theme(tag="global_theme"):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0)
            dpg.add_theme_style(dpg.mvStyleVar_WindowBorderSize, 0)
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (15, 23, 42, 255)) 

    with dpg.theme(tag="panel_theme"):
        with dpg.theme_component(dpg.mvChildWindow):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (15, 23, 42, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (51, 65, 85, 255))
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 8)
            dpg.add_theme_style(dpg.mvStyleVar_ChildBorderSize, 1)

    with dpg.theme(tag="header_theme"):
        with dpg.theme_component(dpg.mvChildWindow):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (30, 41, 59, 255))

    with dpg.theme(tag="btn_green_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (22, 163, 74))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (34, 197, 94))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8)

    with dpg.theme(tag="btn_red_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (220, 38, 38))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (239, 68, 68))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8)

    with dpg.theme(tag="btn_blue_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (2, 132, 199)) 
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (14, 165, 233))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8)

    with dpg.theme(tag="btn_gray_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (71, 85, 105))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (100, 116, 139))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8)

    with dpg.theme(tag="btn_ghost_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 0, 0, 0)) 
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (255, 255, 255, 30))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (148, 163, 184, 255))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)

    with dpg.theme(tag="modal_theme"):
        with dpg.theme_component(dpg.mvWindowAppItem):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (15, 23, 42, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive, (30, 41, 59, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (51, 65, 85, 255))
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 15, 15)
        with dpg.theme_component(dpg.mvInputText):
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (30, 41, 59, 255))
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 5, 5)

    # 3. Apply Base Themes
    dpg.bind_theme("global_theme")
    
    return bold_font, header_font