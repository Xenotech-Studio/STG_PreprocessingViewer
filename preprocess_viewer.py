import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Tuple, Optional

import math
import numpy as np
import torch

# Windows 键码常量（用于 Tab 键检测）
_VK_TAB = 0x09
_win_key = None
if os.name == "nt":
    try:
        import ctypes  # type: ignore
        _win_key = ctypes.windll.user32  # type: ignore[attr-defined]
    except Exception:
        _win_key = None

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
SPACETIME_ROOT = os.path.join(WORKSPACE_ROOT, "SpacetimeGaussians")
GAUSSIAN_ROOT = os.path.join(SPACETIME_ROOT, "thirdparty", "gaussian_splatting")

for path in (WORKSPACE_ROOT, SPACETIME_ROOT, GAUSSIAN_ROOT):
    if path not in sys.path:
        sys.path.append(path)

from Utils.XenoViewerPy.xeno_viewer import XenoViewer, cv2, wrap_time, to_uint8_bgr  # type: ignore
from SpacetimeGaussians.thirdparty.gaussian_splatting.scene.colmap_loader import (  # type: ignore  # noqa: E501
    Camera,
    qvec2rotmat,
    read_extrinsics_binary,
    read_intrinsics_binary,
    read_points3D_binary,
)


DEFAULT_AXIS_MODE = "mY_UP"  # Allowed values: "Z_UP", "mY_UP"


@dataclass
class CameraVisual:
    name: str
    center: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    color_bgr: Tuple[int, int, int]
    frustum_points: np.ndarray
    frustum_segments: List[Tuple[int, int]]
    image_bgr: Optional[np.ndarray] = None


def find_available_frames(scene_path: str) -> List[int]:
    """查找所有可用的帧索引（colmap_* 目录）"""
    scene_path = os.path.abspath(scene_path)
    available_frames = []
    
    # 检查是否直接是 colmap 目录
    if os.path.isdir(os.path.join(scene_path, "sparse")):
        # 如果直接是 colmap 目录，尝试从父目录查找
        parent = os.path.dirname(scene_path)
        if os.path.basename(scene_path).startswith("colmap_"):
            try:
                frame_idx = int(os.path.basename(scene_path).split("_")[1])
                available_frames.append(frame_idx)
            except (ValueError, IndexError):
                pass
        scene_path = parent
    
    # 在 scene_path 下查找 colmap_* 目录
    if os.path.isdir(scene_path):
        for item in os.listdir(scene_path):
            if item.startswith("colmap_"):
                try:
                    frame_idx = int(item.split("_")[1])
                    colmap_path = os.path.join(scene_path, item)
                    if os.path.isdir(os.path.join(colmap_path, "sparse", "0")):
                        available_frames.append(frame_idx)
                except (ValueError, IndexError):
                    continue
    
    # 在 scene_path/point 下查找 colmap_* 目录
    point_dir = os.path.join(scene_path, "point")
    if os.path.isdir(point_dir):
        for item in os.listdir(point_dir):
            if item.startswith("colmap_"):
                try:
                    frame_idx = int(item.split("_")[1])
                    colmap_path = os.path.join(point_dir, item)
                    if os.path.isdir(os.path.join(colmap_path, "sparse", "0")):
                        available_frames.append(frame_idx)
                except (ValueError, IndexError):
                    continue
    
    return sorted(list(set(available_frames)))


def resolve_colmap_dir(scene_path: str, reference: int) -> str:
    scene_path = os.path.abspath(scene_path)
    if os.path.isdir(os.path.join(scene_path, "sparse")):
        return scene_path

    candidate = os.path.join(scene_path, f"colmap_{reference}")
    if os.path.isdir(candidate):
        return candidate

    candidate = os.path.join(scene_path, "point", f"colmap_{reference}")
    if os.path.isdir(candidate):
        return candidate

    raise FileNotFoundError(
        f"未找到 colmap_{reference} 目录，请检查 --scene_path 是否指向数据根目录或 colmap_* 文件夹。"
    )


def normalize(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    if n <= 1e-9:
        return vec
    return vec / n


class PreprocessViewer(XenoViewer):
    def __init__(self, args: argparse.Namespace) -> None:
        self.axis_mode = getattr(args, "axis_mode", DEFAULT_AXIS_MODE)
        super().__init__(
            window_name="预处理可视化 (WASD/鼠标飞行, Q/E 切换帧, [ ] 调帧, Tab 切换相机, ` 切换照片, ESC 退出)",
            width=args.width,
            height=args.height,
            fov_y_deg=args.fov_y,
            axis_mode=self.axis_mode,
            show_axes=True,
        )
        self.args = args
        self.cam_size = max(
            1e-3, float(getattr(args, "cam_size", 0.3))
        )
        self._camera_image_index: Dict[str, str] = {}
        self._camera_image_cache: Dict[str, Optional[np.ndarray]] = {}
        self.points_xyz = np.zeros((0, 3), dtype=np.float32)
        self.points_rgb = np.zeros((0, 3), dtype=np.float32)
        self.points_bgr = np.zeros((0, 3), dtype=np.float32)
        self.ones_cache = np.zeros((0, 1), dtype=np.float32)
        self.cameras: List[CameraVisual] = []
        self.vggt_init_cameras: List[CameraVisual] = []  # VGGT 初始位姿（灰色相机）
        self.colmap_json_cameras: List[CameraVisual] = []  # COLMAP JSON 位姿（白色相机）
        self.colmap_dir = ""
        self.base_cam_center: Optional[np.ndarray] = None
        self.base_cam_forward: Optional[np.ndarray] = None
        
        # 帧切换相关
        self.available_frames: List[int] = []
        self.current_frame_idx: int = 0
        self.current_reference_frame: int = getattr(args, "reference_frame", 0)
        
        # 相机对齐相关：当前对齐到的相机索引
        self.current_aligned_camera_idx: int = 0
        
        # 保存初始相机位置，用于帧切换后恢复视角
        self._saved_camera_pos: Optional[np.ndarray] = None
        self._saved_camera_forward: Optional[np.ndarray] = None
        self.print_stats: bool = bool(getattr(args, "print_stats", False))
        self.print_stats_interval: int = int(getattr(args, "print_stats_interval", 60))
        self._stats_counter: int = 0
        self.print_camera_info: bool = bool(getattr(args, "print_camera_info", False))
        requested_point_size = max(1, int(getattr(args, "point_size", 1)))
        if requested_point_size % 2 == 0:
            requested_point_size += 1
        self.point_size = requested_point_size
        self._point_offsets = self._build_point_offsets(self.point_size)
        
        # GPU 加速相关
        self.use_gpu = torch.cuda.is_available() and getattr(args, "use_gpu", True)
        self.device = torch.device("cuda" if self.use_gpu else "cpu")
        self.points_xyz_torch: Optional[torch.Tensor] = None
        self.points_bgr_torch: Optional[torch.Tensor] = None
        self._gpu_depth_buffer: Optional[torch.Tensor] = None
        self._gpu_color_buffer: Optional[torch.Tensor] = None
        self._gpu_ones: Optional[torch.Tensor] = None
        self._gpu_offset_cache: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None
        
        # 相机四棱锥照片显示控制
        self.show_camera_images: bool = True

    def _find_cam00(self, cameras: List[CameraVisual]) -> CameraVisual:
        """查找 cam00 相机，如果找不到则返回第一个相机"""
        # 使用正则表达式精确匹配 cam00（不匹配 cam01, cam10 等）
        # 匹配格式：cam00、cam00.png、CAM00 等（不区分大小写）
        pattern = re.compile(r'^cam00(\.\w+)?$', re.IGNORECASE)
        
        # 先尝试精确匹配 cam00
        for cam in cameras:
            # 去掉路径，只获取文件名
            name_base = os.path.splitext(cam.name)[0]
            if pattern.match(name_base) or pattern.match(cam.name):
                return cam
        
        # 如果找不到，尝试查找名称中包含 cam00 的相机（作为后备）
        for cam in cameras:
            name_lower = cam.name.lower()
            if "cam00" in name_lower:
                return cam
        
        # 如果都找不到，返回第一个相机
        if cameras:
            print(f"[PreprocessViewer] 警告：未找到 cam00 相机，使用第一个相机 {cameras[0].name}")
            return cameras[0]
        
        raise RuntimeError("没有找到任何相机")

    def _update_yaw_pitch(
        self, yaw: float, pitch: float, dx: float, dy: float
    ) -> Tuple[float, float]:
        return super()._update_yaw_pitch(yaw, pitch, dx, -dy)

    def _transform_move_vector(
        self,
        move: np.ndarray,
        forward: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        world_up: np.ndarray,
    ) -> np.ndarray:
        f_comp = float(np.dot(move, forward))
        r_comp = float(np.dot(move, right))
        u_comp = float(np.dot(move, world_up))
        residual = move - (
            f_comp * forward + r_comp * right + u_comp * world_up
        )
        inverted = (-f_comp) * forward + (-r_comp) * right + u_comp * world_up
        return inverted + residual

    def load_assets(self) -> None:
        # 查找所有可用的帧
        if not self.available_frames:
            self.available_frames = find_available_frames(self.args.scene_path)
            if not self.available_frames:
                raise FileNotFoundError(
                    f"未找到任何 colmap_* 目录，请检查 --scene_path 是否正确。"
                )
            print(f"[PreprocessViewer] 找到 {len(self.available_frames)} 个可用帧: {self.available_frames}")
        
        # 使用当前帧索引
        if self.current_reference_frame not in self.available_frames:
            # 如果当前帧不可用，使用第一个可用帧
            self.current_reference_frame = self.available_frames[0]
            print(f"[PreprocessViewer] 帧 {self.args.reference_frame} 不可用，切换到帧 {self.current_reference_frame}")
        
        self.current_frame_idx = self.available_frames.index(self.current_reference_frame)
        
        self.colmap_dir = resolve_colmap_dir(
            self.args.scene_path, self.current_reference_frame
        )

        self._build_image_index()

        # 优先尝试 distorted/sparse/0/points3D.bin，如果不存在则尝试 sparse/0/points3D.bin
        sparse_dir = os.path.join(self.colmap_dir, "sparse", "0")
        distorted_sparse_dir = os.path.join(self.colmap_dir, "distorted", "sparse", "0")
        
        points_path = None
        possible_paths = [
            os.path.join(distorted_sparse_dir, "points3D.bin"),
            os.path.join(sparse_dir, "points3D.bin"),
        ]
        
        for path in possible_paths:
            if os.path.isfile(path):
                points_path = path
                break
        
        if points_path is None:
            raise FileNotFoundError(f"未找到点云文件。尝试路径: {possible_paths}")

        xyz, rgb, _ = read_points3D_binary(points_path)
        original_count = xyz.shape[0]
        if xyz.size == 0:
            raise RuntimeError("points3D.bin 中不存在点云，请确认 COLMAP 已成功运行。")

        xyz = xyz.astype(np.float32)
        rgb = rgb.astype(np.float32) / 255.0

        if self.args.max_points is not None and xyz.shape[0] > self.args.max_points:
            rng = np.random.default_rng(self.args.seed)
            indices = rng.choice(xyz.shape[0], self.args.max_points, replace=False)
            xyz = xyz[indices]
            rgb = rgb[indices]
            print(
                f"[PreprocessViewer] 点云原始 {original_count} 个，随机下采样到 {xyz.shape[0]} 个。"
            )
        else:
            print(f"[PreprocessViewer] 点云共 {xyz.shape[0]} 个，无需下采样。")

        self.points_xyz = xyz
        self.points_rgb = np.clip(rgb, 0.0, 1.0)
        self.points_bgr = self.points_rgb[:, ::-1].copy()  # 复制以避免负步长
        self.ones_cache = np.ones((self.points_xyz.shape[0], 1), dtype=np.float32)
        
        # 将点云数据移到 GPU（如果可用）
        if self.use_gpu:
            self.points_xyz_torch = torch.from_numpy(self.points_xyz.copy()).to(self.device)
            self.points_bgr_torch = torch.from_numpy(self.points_bgr.copy()).to(self.device)

        # 尝试加载 VGGT 初始点云
        self.vggt_init_points_xyz, self.vggt_init_points_rgb = self._load_vggt_init_pointcloud(sparse_dir)
        if self.vggt_init_points_xyz is not None and len(self.vggt_init_points_xyz) > 0:
            print(f"[PreprocessViewer] 加载了 {len(self.vggt_init_points_xyz)} 个 VGGT 初始点云点")
            if self.use_gpu:
                self.vggt_init_points_xyz_torch = torch.from_numpy(self.vggt_init_points_xyz.copy()).to(self.device)
                self.vggt_init_points_rgb_torch = torch.from_numpy(self.vggt_init_points_rgb.copy()).to(self.device)
        else:
            self.vggt_init_points_xyz = None
            self.vggt_init_points_rgb = None

        self.cameras = self._load_cameras(sparse_dir)
        if not self.cameras:
            raise RuntimeError("未能解析任何相机，请检查 images.bin / cameras.bin。")
        
        # 尝试加载 VGGT 初始位姿（灰色相机）
        self.vggt_init_cameras = self._load_vggt_init_cameras(sparse_dir)
        if self.vggt_init_cameras:
            print(f"[PreprocessViewer] 加载了 {len(self.vggt_init_cameras)} 个 VGGT 初始位姿（灰色相机）")
        else:
            print(f"[PreprocessViewer] 未找到 VGGT 初始位姿文件，跳过灰色相机显示")
        
        # 尝试加载 COLMAP JSON 位姿（白色相机）
        self.colmap_json_cameras = self._load_colmap_json_cameras(sparse_dir)
        if self.colmap_json_cameras:
            print(f"[PreprocessViewer] 加载了 {len(self.colmap_json_cameras)} 个 COLMAP JSON 位姿（白色相机）")
        else:
            print(f"[PreprocessViewer] 未找到 COLMAP JSON 位姿文件，跳过白色相机显示")

        # 自动查找 cam00 相机作为初始相机
        cam00 = self._find_cam00(self.cameras)
        print(f"[PreprocessViewer] 使用相机 {cam00.name} 作为初始视角")
        
        # 找到 cam00 在相机列表中的索引
        for idx, cam in enumerate(self.cameras):
            if cam.name == cam00.name:
                self.current_aligned_camera_idx = idx
                break
        
        # 如果保存了相机位置，使用保存的位置；否则使用 cam00 的位置
        if self._saved_camera_pos is not None and self._saved_camera_forward is not None:
            self.axis_system._overrides[self.axis_system.mode] = self._saved_camera_pos.astype(
                np.float32
            )
            self.base_cam_center = self._saved_camera_pos.astype(np.float32)
            self.base_cam_forward = self._saved_camera_forward.astype(np.float32)
        else:
            self.axis_system._overrides[self.axis_system.mode] = cam00.center.astype(
                np.float32
            )
            self.base_cam_center = cam00.center.astype(np.float32)
            self.base_cam_forward = cam00.forward.astype(np.float32)

        self.time_min = 0.0
        self.time_max = 1.0
        self.time_step = 1.0
        self.play_rate = 0.0
        self.sim_time = 0.0
        self.playing = False

    def build_camera(
        self,
        view: np.ndarray,
        proj: np.ndarray,
        fov_x: float,
        fov_y: float,
        znear: float,
        zfar: float,
        sim_time: float,
    ) -> Tuple[SimpleNamespace, torch.Tensor]:
        view = view.astype(np.float64)
        proj = proj.astype(np.float64)
        full64 = proj @ view
        full32 = full64.astype(np.float32)
        rot = view[:3, :3]
        trans = view[:3, 3]
        position = (-rot.T @ trans)
        forward = -rot[2]
        forward = normalize(forward)

        cam = SimpleNamespace(
            view=view,
            proj=proj,
            full_np=full64,
            full_torch=torch.from_numpy(full32),
            position=position,
            forward=forward,
        )

        return cam, cam.full_torch

    def get_initial_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.base_cam_center is not None and self.base_cam_forward is not None:
            return (
                self.base_cam_center.copy(),
                -self.base_cam_forward.copy(),
            )
        return super().get_initial_pose()
    
    def switch_to_next_camera(self) -> Tuple[np.ndarray, np.ndarray]:
        """切换到下一个相机（按名称排序），返回新的位置和朝向"""
        if not self.cameras:
            return self.base_cam_center.copy(), self.base_cam_forward.copy()
        
        # 切换到下一个相机索引
        self.current_aligned_camera_idx = (self.current_aligned_camera_idx + 1) % len(self.cameras)
        target_cam = self.cameras[self.current_aligned_camera_idx]
        
        # 更新 base_cam_center 和 base_cam_forward
        self.base_cam_center = target_cam.center.copy()
        self.base_cam_forward = target_cam.forward.copy()
        
        # 更新 axis_system 的 override
        self.axis_system._overrides[self.axis_system.mode] = self.base_cam_center.astype(np.float32)
        
        print(f"[PreprocessViewer] 切换到相机 {target_cam.name} ({self.current_aligned_camera_idx + 1}/{len(self.cameras)})")
        
        return self.base_cam_center.copy(), self.base_cam_forward.copy()
    
    def run(self) -> None:
        """重写 run() 方法，修改 Tab 键处理以切换相机"""
        self.load_assets()

        pos, initial_forward = self.get_initial_pose()
        pos = pos.astype(np.float64)
        initial_forward = initial_forward.astype(np.float64)
        if np.linalg.norm(initial_forward) <= 1e-9:
            initial_forward = -pos / (np.linalg.norm(pos) + 1e-9)
        initial_forward = initial_forward / (np.linalg.norm(initial_forward) + 1e-9)
        forward_dir = initial_forward
        yaw, pitch = self.axis_system.look_dir_to_angles(forward_dir)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.width, self.height)

        def on_mouse(event, x, y, flags, param):
            nonlocal pos, yaw, pitch
            # 检测 Control + 鼠标左键点击来切换锁定状态
            ctrl_pressed = False
            if _win_key is not None:
                ctrl_pressed = bool(_win_key.GetAsyncKeyState(0x11) & 0x8000)  # VK_CONTROL
            else:
                ctrl_pressed = bool(flags & cv2.EVENT_FLAG_CTRLKEY)
            
            if event == cv2.EVENT_LBUTTONDOWN and ctrl_pressed:
                self._locked = not self._locked
                if not self._locked:
                    self._dragging = False
                    self._pan_dragging = False
                return
            
            if self._locked:
                return
            
            if event == cv2.EVENT_RBUTTONDOWN:
                self._dragging = True
                self._last_mouse = (x, y)
            elif event == cv2.EVENT_RBUTTONUP:
                self._dragging = False
            elif event == cv2.EVENT_MBUTTONDOWN:
                self._pan_dragging = True
                self._last_mouse = (x, y)
            elif event == cv2.EVENT_MBUTTONUP:
                self._pan_dragging = False
            elif event == cv2.EVENT_MOUSEMOVE:
                dx = x - self._last_mouse[0]
                dy = y - self._last_mouse[1]
                self._last_mouse = (x, y)
                if self._dragging:
                    yaw, pitch = self._update_yaw_pitch(yaw, pitch, dx, dy)
                elif self._pan_dragging:
                    _, right_vec, up_vec = self.axis_system.compute_camera_axes(yaw, pitch)
                    pos -= right_vec * dx * self.pan_sensitivity
                    pos += up_vec * dy * self.pan_sensitivity

        cv2.setMouseCallback(self.window_name, on_mouse)

        last = time.time()
        self._show_axes_flag = self.show_axes
        self.playing = True

        try:
            while True:
                key = cv2.waitKey(1) & 0xFF
                try:
                    vis = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
                    if vis <= 0:
                        cv2.destroyAllWindows()
                        return
                except Exception:
                    cv2.destroyAllWindows()
                    return
                if key == 27:  # ESC
                    break

                now = time.time()
                dt = now - last
                last = now
                if self.playing:
                    self.sim_time = wrap_time(
                        self.sim_time + dt * self.play_rate, self.time_min, self.time_max
                    )

                move = np.zeros(3, dtype=np.float64)
                speed = self.move_speed
                forward, right, up = self.axis_system.compute_camera_axes(yaw, pitch)
                world_up = self.axis_system.world_up

                w_down = a_down = s_down = d_down = False
                space_down = shift_down = alt_down = False
                tab_down = oem3_down = False
                q_down = e_down = False

                if _win_key is not None:
                    w_down = bool(_win_key.GetAsyncKeyState(0x57) & 0x8000)  # VK_W
                    a_down = bool(_win_key.GetAsyncKeyState(0x41) & 0x8000)  # VK_A
                    s_down = bool(_win_key.GetAsyncKeyState(0x53) & 0x8000)  # VK_S
                    d_down = bool(_win_key.GetAsyncKeyState(0x44) & 0x8000)  # VK_D
                    q_down = bool(_win_key.GetAsyncKeyState(0x51) & 0x8000)  # VK_Q
                    e_down = bool(_win_key.GetAsyncKeyState(0x45) & 0x8000)  # VK_E
                    space_down = bool(_win_key.GetAsyncKeyState(0x20) & 0x8000)  # VK_SPACE
                    shift_down = bool(_win_key.GetAsyncKeyState(0x10) & 0x8000)  # VK_SHIFT
                    alt_down = bool(_win_key.GetAsyncKeyState(0x12) & 0x8000)  # VK_MENU
                    tab_down = bool(_win_key.GetAsyncKeyState(_VK_TAB) & 0x8000)
                    oem3_down = bool(_win_key.GetAsyncKeyState(0xC0) & 0x8000)  # VK_OEM3
                else:
                    q_down = key == ord("q") or key == ord("Q")
                    e_down = key == ord("e") or key == ord("E")

                if not self._locked:
                    if _win_key is not None:
                        if w_down:
                            move -= forward * speed
                        if s_down:
                            move += forward * speed
                        if a_down:
                            move -= right * speed
                        if d_down:
                            move += right * speed
                        if space_down:
                            move += world_up * speed
                        if shift_down or alt_down:
                            move -= world_up * speed

                        # 修改 Tab 键处理：切换相机而不是播放/暂停
                        if tab_down and not self._prev_tab:
                            new_pos, new_forward = self.switch_to_next_camera()
                            pos = new_pos.astype(np.float64)
                            forward_dir = -new_forward.astype(np.float64)
                            forward_dir = forward_dir / (np.linalg.norm(forward_dir) + 1e-9)
                            yaw, pitch = self.axis_system.look_dir_to_angles(forward_dir)
                        self._prev_tab = tab_down

                        if oem3_down and not self._prev_oem3:
                            # '`' 键切换相机四棱锥照片显示
                            self.show_camera_images = not self.show_camera_images
                            print(f"[PreprocessViewer] 相机照片显示: {'开启' if self.show_camera_images else '关闭'}")
                        self._prev_oem3 = oem3_down
                    else:
                        if key == ord("w") or key == ord("W"):
                            move -= forward * speed
                        if key == ord("s") or key == ord("S"):
                            move += forward * speed
                        if key == ord("a") or key == ord("A"):
                            move -= right * speed
                        if key == ord("d") or key == ord("D"):
                            move += right * speed
                        if key == ord(" "):
                            move += world_up * speed
                        if key == ord("`"):
                            # '`' 键切换相机四棱锥照片显示
                            self.show_camera_images = not self.show_camera_images
                            print(f"[PreprocessViewer] 相机照片显示: {'开启' if self.show_camera_images else '关闭'}")
                        if key == 9:  # Tab
                            new_pos, new_forward = self.switch_to_next_camera()
                            pos = new_pos.astype(np.float64)
                            forward_dir = -new_forward.astype(np.float64)
                            forward_dir = forward_dir / (np.linalg.norm(forward_dir) + 1e-9)
                            yaw, pitch = self.axis_system.look_dir_to_angles(forward_dir)

                    if key == ord("+") or key == ord("="):
                        self.play_rate = min(64.0, self.play_rate * 2.0)
                    if key == ord("-") or key == ord("_"):
                        self.play_rate = max(0.001, self.play_rate * 0.5)
                    if key == ord("["):
                        self.adjust_time(-self.time_step)
                    if key == ord("]"):
                        self.adjust_time(self.time_step)

                if _win_key is not None:
                    if q_down and not self._prev_q:
                        self.adjust_time(-self.time_step)
                    if e_down and not self._prev_e:
                        self.adjust_time(self.time_step)
                    self._prev_q = q_down
                    self._prev_e = e_down
                else:
                    if q_down:
                        self.adjust_time(-self.time_step)
                    if e_down:
                        self.adjust_time(self.time_step)

                move = self._transform_move_vector(move, forward, right, up, world_up)
                pos += move

                view, proj, fov_x, fov_y_rad, znear, zfar = self._build_fps_camera(pos, forward, right, up)

                cam, full = self.build_camera(view, proj, fov_x, fov_y_rad, znear, zfar, self.sim_time)
                image_tensor = self.render_frame(cam, self.sim_time)
                if image_tensor.shape[0] > 3:
                    image_tensor = image_tensor[:3]
                img_bgr = to_uint8_bgr(image_tensor)
                img_bgr = np.ascontiguousarray(img_bgr)

                if self._show_axes_flag:
                    self.draw_world_axes(img_bgr, full)

                cv2.imshow(self.window_name, img_bgr)
        finally:
            cv2.destroyAllWindows()
    
    def adjust_time(self, delta: float) -> None:
        """重写父类方法：使用 Q/E 键切换帧而不是调整时间"""
        # delta > 0 表示下一帧 (E键)，delta < 0 表示上一帧 (Q键)
        if delta > 0:
            self.switch_frame(1)
        else:
            self.switch_frame(-1)
    
    def switch_frame(self, direction: int) -> None:
        """切换帧
        Args:
            direction: 1 表示下一帧，-1 表示上一帧
        """
        if not self.available_frames:
            return
        
        # 保存当前相机位置
        if self.base_cam_center is not None and self.base_cam_forward is not None:
            self._saved_camera_pos = self.base_cam_center.copy()
            self._saved_camera_forward = self.base_cam_forward.copy()
        
        # 切换帧索引
        self.current_frame_idx += direction
        
        # 循环处理
        if self.current_frame_idx < 0:
            self.current_frame_idx = len(self.available_frames) - 1
        elif self.current_frame_idx >= len(self.available_frames):
            self.current_frame_idx = 0
        
        # 获取新的帧索引
        new_frame = self.available_frames[self.current_frame_idx]
        if new_frame == self.current_reference_frame:
            return  # 没有变化
        
        print(f"[PreprocessViewer] 切换到帧 {new_frame} ({self.current_frame_idx + 1}/{len(self.available_frames)})")
        
        # 更新当前帧
        self.current_reference_frame = new_frame
        
        # 重新加载点云和相机数据
        self._reload_frame_data()
    
    def _reload_frame_data(self) -> None:
        """重新加载当前帧的点云和相机数据"""
        # 解析新的 colmap 目录
        self.colmap_dir = resolve_colmap_dir(
            self.args.scene_path, self.current_reference_frame
        )
        
        # 优先尝试 distorted/sparse/0/points3D.bin，如果不存在则尝试 sparse/0/points3D.bin
        sparse_dir = os.path.join(self.colmap_dir, "sparse", "0")
        distorted_sparse_dir = os.path.join(self.colmap_dir, "distorted", "sparse", "0")
        
        points_path = None
        possible_paths = [
            os.path.join(distorted_sparse_dir, "points3D.bin"),
            os.path.join(sparse_dir, "points3D.bin"),
        ]
        
        for path in possible_paths:
            if os.path.isfile(path):
                points_path = path
                break
        
        if points_path is None:
            print(f"[PreprocessViewer] 警告：帧 {self.current_reference_frame} 的点云文件不存在，跳过。尝试路径: {possible_paths}")
            return
        
        # 重新加载点云
        xyz, rgb, _ = read_points3D_binary(points_path)
        if xyz.size == 0:
            print(f"[PreprocessViewer] 警告：帧 {self.current_reference_frame} 的点云为空，跳过。")
            return
        
        xyz = xyz.astype(np.float32)
        rgb = rgb.astype(np.float32) / 255.0
        
        # 应用下采样（如果需要）
        if self.args.max_points is not None and xyz.shape[0] > self.args.max_points:
            rng = np.random.default_rng(self.args.seed)
            indices = rng.choice(xyz.shape[0], self.args.max_points, replace=False)
            xyz = xyz[indices]
            rgb = rgb[indices]
        
        self.points_xyz = xyz
        self.points_rgb = np.clip(rgb, 0.0, 1.0)
        self.points_bgr = self.points_rgb[:, ::-1].copy()
        self.ones_cache = np.ones((self.points_xyz.shape[0], 1), dtype=np.float32)
        
        # 更新 GPU 数据
        if self.use_gpu:
            self.points_xyz_torch = torch.from_numpy(self.points_xyz.copy()).to(self.device)
            self.points_bgr_torch = torch.from_numpy(self.points_bgr.copy()).to(self.device)
        
        # 重新加载 VGGT 初始点云
        self.vggt_init_points_xyz, self.vggt_init_points_rgb = self._load_vggt_init_pointcloud(sparse_dir)
        if self.vggt_init_points_xyz is not None and len(self.vggt_init_points_xyz) > 0:
            if self.use_gpu:
                self.vggt_init_points_xyz_torch = torch.from_numpy(self.vggt_init_points_xyz.copy()).to(self.device)
                self.vggt_init_points_rgb_torch = torch.from_numpy(self.vggt_init_points_rgb.copy()).to(self.device)
        
        # 重新加载相机
        self.cameras = self._load_cameras(sparse_dir)
        
        if not self.cameras:
            print(f"[PreprocessViewer] 警告：帧 {self.current_reference_frame} 没有相机数据。")
            return
        
        # 重新加载 VGGT 初始位姿（灰色相机）
        self.vggt_init_cameras = self._load_vggt_init_cameras(sparse_dir)
        if self.vggt_init_cameras:
            print(f"[PreprocessViewer] 帧 {self.current_reference_frame} 加载了 {len(self.vggt_init_cameras)} 个 VGGT 初始位姿（灰色相机）")
        
        # 重新加载 COLMAP JSON 位姿（白色相机）
        self.colmap_json_cameras = self._load_colmap_json_cameras(sparse_dir)
        if self.colmap_json_cameras:
            print(f"[PreprocessViewer] 帧 {self.current_reference_frame} 加载了 {len(self.colmap_json_cameras)} 个 COLMAP JSON 位姿（白色相机）")
        
        # 自动查找 cam00 相机作为初始相机（如果保存了位置则使用保存的位置）
        cam00 = self._find_cam00(self.cameras)
        
        if self._saved_camera_pos is not None and self._saved_camera_forward is not None:
            self.axis_system._overrides[self.axis_system.mode] = self._saved_camera_pos.astype(
                np.float32
            )
            self.base_cam_center = self._saved_camera_pos.astype(np.float32)
            self.base_cam_forward = self._saved_camera_forward.astype(np.float32)
        else:
            self.axis_system._overrides[self.axis_system.mode] = cam00.center.astype(
                np.float32
            )
            self.base_cam_center = cam00.center.astype(np.float32)
            self.base_cam_forward = cam00.forward.astype(np.float32)
        
        print(f"[PreprocessViewer] 帧 {self.current_reference_frame} 加载完成：{xyz.shape[0]} 个点，{len(self.cameras)} 个相机。")

    def render_frame(self, cam: SimpleNamespace, sim_time: float) -> torch.Tensor:
        if self.use_gpu and self.points_xyz_torch is not None:
            # 使用 GPU 加速渲染
            depth_buffer, color_buffer = self._rasterize_points_gpu(cam)
            img_bgr = color_buffer.cpu().numpy()
        else:
            # 回退到 CPU 渲染
            depth_buffer = np.full(self.width * self.height, np.inf, dtype=np.float32)
            color_buffer = np.zeros((self.width * self.height, 3), dtype=np.float32)
            self._rasterize_points(cam, depth_buffer, color_buffer)
            img_bgr = color_buffer.reshape(self.height, self.width, 3)
        
        # 如果有 VGGT 初始点云，也在主点云之上绘制（直接使用相同的深度缓冲，不混合）
        if self.vggt_init_points_xyz is not None and len(self.vggt_init_points_xyz) > 0:
            # 将 RGB 转换为 BGR
            vggt_points_bgr = self.vggt_init_points_rgb[:, ::-1].copy()
            
            # 合并两个点云一起渲染（不混合，深度缓冲自动处理遮挡）
            if self.use_gpu:
                # GPU 模式：合并点云一起渲染
                all_points_xyz = np.concatenate([self.points_xyz, self.vggt_init_points_xyz], axis=0)
                all_points_bgr = np.concatenate([self.points_bgr, vggt_points_bgr], axis=0)
                
                # 临时替换点云数据进行渲染
                orig_points_xyz_torch = self.points_xyz_torch
                orig_points_bgr_torch = self.points_bgr_torch
                
                self.points_xyz_torch = torch.from_numpy(all_points_xyz.copy()).to(self.device)
                self.points_bgr_torch = torch.from_numpy(all_points_bgr.copy()).to(self.device)
                
                # 重新渲染合并后的点云
                depth_buffer, color_buffer = self._rasterize_points_gpu(cam)
                img_bgr = color_buffer.cpu().numpy()
                
                # 恢复原数据
                self.points_xyz_torch = orig_points_xyz_torch
                self.points_bgr_torch = orig_points_bgr_torch
            else:
                # CPU 模式下，直接在主 buffer 上渲染（深度缓冲会处理遮挡）
                self._rasterize_points_custom(
                    cam, depth_buffer, color_buffer,
                    self.vggt_init_points_xyz, vggt_points_bgr
                )
                img_bgr = color_buffer.reshape(self.height, self.width, 3)
        
        # 确保值在 0-1 范围内，然后转换为 uint8
        img_bgr = np.clip(img_bgr, 0.0, 1.0)
        img_bgr = (img_bgr * 255.0).astype(np.uint8)

        self._draw_cameras(img_bgr, cam)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # type: ignore
        img_tensor = torch.from_numpy(
            np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1))
        )

        if self.print_camera_info and self.print_stats:
            if self._stats_counter % max(1, self.print_stats_interval) == 0:
                self._log_camera_state(cam)

        return img_tensor

    def _build_fps_camera(
        self,
        pos: np.ndarray,
        forward: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = np.stack([right, -up, -forward], axis=0)
        view[:3, 3] = (-view[:3, :3] @ pos.reshape(3, 1)).flatten()

        fov_y = math.radians(self.fov_y_deg)
        aspect = max(1e-6, self.width / float(self.height))
        f = 1.0 / math.tan(0.5 * fov_y)
        # 减小近裁剪距离，避免相机照片在近距离时被裁剪
        znear, zfar = 0.01, 200.0
        proj = np.zeros((4, 4), dtype=np.float32)
        proj[0, 0] = f / aspect
        proj[1, 1] = f
        proj[2, 2] = (zfar + znear) / (znear - zfar)
        proj[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
        proj[3, 2] = -1.0

        fov_x = 2.0 * math.atan(math.tan(0.5 * fov_y) * aspect)
        return view, proj, fov_x, fov_y, znear, zfar

    def project_points_ndc(
        self, points_ws: np.ndarray, full: torch.Tensor
    ) -> np.ndarray:
        pts = points_ws.astype(np.float32)
        ones = np.ones((pts.shape[0], 1), dtype=np.float32)
        hom = np.concatenate([pts, ones], axis=1)
        mat = full.detach().cpu().numpy().astype(np.float32)
        clip = hom @ mat.T
        w = clip[:, 3:4]
        w = np.where(np.abs(w) < 1e-6, 1e-6, w)
        ndc = clip[:, :3] / w
        return ndc

    def _rasterize_points(
        self,
        cam: SimpleNamespace,
        depth_buffer: np.ndarray,
        color_buffer: np.ndarray,
    ) -> None:
        if self.points_xyz.size == 0:
            return

        hom = np.concatenate([self.points_xyz, self.ones_cache], axis=1)
        clip = hom @ cam.full_np.T
        w = clip[:, 3]
        valid_w = np.abs(w) > 1e-6
        clip = clip[valid_w]
        points = self.points_xyz[valid_w]
        colors = self.points_bgr[valid_w]
        valid_w_count = int(valid_w.sum())
        if valid_w_count == 0:
            if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
                print("[PreprocessViewer] 所有点 clip.w ≈ 0，可能在视锥平面上。")
            self._stats_counter += 1
            return

        ndc = clip[:, :3] / clip[:, 3:4]
        inside = np.all(np.abs(ndc[:, :2]) <= 1.0, axis=1)
        inside &= (ndc[:, 2] >= -1.0) & (ndc[:, 2] <= 1.0)
        inside_count = int(inside.sum())

        if inside_count == 0:
            if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
                ndc_min = ndc.min(axis=0)
                ndc_max = ndc.max(axis=0)
                print(
                    "[PreprocessViewer] 所有点均被 NDC 裁剪丢弃，"
                    f"ndc_min={ndc_min}, ndc_max={ndc_max}"
                )
            self._stats_counter += 1
            return

        ndc = ndc[inside]
        colors = colors[inside]
        points = points[inside]

        screen = self._ndc_to_screen(ndc[:, :2])
        xs = screen[:, 0].astype(np.int32)
        ys = screen[:, 1].astype(np.int32)

        valid = (
            (xs >= 0)
            & (xs < self.width)
            & (ys >= 0)
            & (ys < self.height)
        )
        screen_valid_count = int(valid.sum())
        if screen_valid_count == 0:
            return

        xs = xs[valid]
        ys = ys[valid]
        colors = colors[valid]
        points = points[valid]

        rel = points - cam.position
        depth = np.dot(rel, cam.forward)
        valid_depth = depth > 1e-4
        valid_depth_count = int(valid_depth.sum())
        if valid_depth_count == 0:
            if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
                print(f"[PreprocessViewer] 可见点 {points.shape[0]} 个，但深度全部 <= 0。")
            self._stats_counter += 1
            return

        xs = xs[valid_depth]
        ys = ys[valid_depth]
        colors = colors[valid_depth]
        depth = depth[valid_depth]

        write_count = 0
        for dx, dy in self._point_offsets:
            xs_off = xs + dx
            ys_off = ys + dy
            valid_off = (
                (xs_off >= 0)
                & (xs_off < self.width)
                & (ys_off >= 0)
                & (ys_off < self.height)
            )
            if not np.any(valid_off):
                continue
            xs_sel = xs_off[valid_off]
            ys_sel = ys_off[valid_off]
            idx_off = ys_sel * self.width + xs_sel
            depth_sel = depth[valid_off]
            color_sel = colors[valid_off]
            current_depth = depth_buffer[idx_off]
            update_mask = depth_sel < current_depth
            if np.any(update_mask):
                target_idx = idx_off[update_mask]
                depth_buffer[target_idx] = depth_sel[update_mask]
                color_buffer[target_idx] = color_sel[update_mask]
                write_count += int(update_mask.sum())

        if write_count == 0:
            if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
                print("[PreprocessViewer] 深度缓存已有像素，当前帧未写入。")
            self._stats_counter += 1
            return

        if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
            print(
                f"[PreprocessViewer] 投影点 {self.points_xyz.shape[0]} -> w!=0 {valid_w_count} -> inside {inside_count} "
                f"-> 屏幕有效 {screen_valid_count} -> depth>0 {valid_depth_count} -> 写入像素 {write_count}。"
            )
        self._stats_counter += 1

    def _rasterize_points_custom(
        self,
        cam: SimpleNamespace,
        depth_buffer: np.ndarray,
        color_buffer: np.ndarray,
        points_xyz: np.ndarray,
        points_bgr: np.ndarray,
    ) -> None:
        """渲染自定义点云（用于 VGGT 初始点云）"""
        if points_xyz.size == 0:
            return
        
        ones_cache = np.ones((points_xyz.shape[0], 1), dtype=np.float32)
        hom = np.concatenate([points_xyz, ones_cache], axis=1)
        clip = hom @ cam.full_np.T
        w = clip[:, 3]
        valid_w = np.abs(w) > 1e-6
        clip = clip[valid_w]
        points = points_xyz[valid_w]
        colors = points_bgr[valid_w]
        
        if int(valid_w.sum()) == 0:
            return
        
        ndc = clip[:, :3] / clip[:, 3:4]
        inside = np.all(np.abs(ndc[:, :2]) <= 1.0, axis=1)
        inside &= (ndc[:, 2] >= -1.0) & (ndc[:, 2] <= 1.0)
        
        if int(inside.sum()) == 0:
            return
        
        ndc = ndc[inside]
        colors = colors[inside]
        points = points[inside]
        
        screen = self._ndc_to_screen(ndc[:, :2])
        xs = screen[:, 0].astype(np.int32)
        ys = screen[:, 1].astype(np.int32)
        
        valid = (
            (xs >= 0)
            & (xs < self.width)
            & (ys >= 0)
            & (ys < self.height)
        )
        
        if int(valid.sum()) == 0:
            return
        
        xs = xs[valid]
        ys = ys[valid]
        colors = colors[valid]
        points = points[valid]
        
        rel = points - cam.position
        depth = np.dot(rel, cam.forward)
        valid_depth = depth > 1e-4
        
        if int(valid_depth.sum()) == 0:
            return
        
        xs = xs[valid_depth]
        ys = ys[valid_depth]
        colors = colors[valid_depth]
        depth = depth[valid_depth]
        
        # 使用与主点云相同的点尺寸设置
        write_count = 0
        for dx, dy in self._point_offsets:
            xs_off = xs + dx
            ys_off = ys + dy
            valid_off = (
                (xs_off >= 0)
                & (xs_off < self.width)
                & (ys_off >= 0)
                & (ys_off < self.height)
            )
            if not np.any(valid_off):
                continue
            xs_sel = xs_off[valid_off]
            ys_sel = ys_off[valid_off]
            idx_off = ys_sel * self.width + xs_sel
            depth_sel = depth[valid_off]
            color_sel = colors[valid_off]
            current_depth = depth_buffer[idx_off]
            update_mask = depth_sel < current_depth
            if np.any(update_mask):
                target_idx = idx_off[update_mask]
                depth_buffer[target_idx] = depth_sel[update_mask]
                color_buffer[target_idx] = color_sel[update_mask]
                write_count += int(update_mask.sum())

    def _rasterize_points_gpu(
        self,
        cam: SimpleNamespace,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """使用 PyTorch GPU 加速的点云光栅化"""
        if self.points_xyz_torch is None or self.points_bgr_torch is None:
            raise RuntimeError("GPU 点云数据未初始化")
        
        # 准备数据
        points = self.points_xyz_torch  # [N, 3]
        colors = self.points_bgr_torch  # [N, 3]
        full = cam.full_torch.to(self.device)  # [4, 4]
        height, width = self.height, self.width
        if (
            self._gpu_depth_buffer is None
            or self._gpu_depth_buffer.shape != (height, width)
        ):
            self._gpu_depth_buffer = torch.full(
                (height, width),
                float("inf"),
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self._gpu_depth_buffer.fill_(float("inf"))
        if (
            self._gpu_color_buffer is None
            or self._gpu_color_buffer.shape != (height, width, 3)
        ):
            self._gpu_color_buffer = torch.zeros(
                (height, width, 3),
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self._gpu_color_buffer.zero_()
        
        # 齐次坐标
        if (
            self._gpu_ones is None
            or self._gpu_ones.shape[0] != points.shape[0]
        ):
            self._gpu_ones = torch.ones(
                points.shape[0],
                1,
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self._gpu_ones.fill_(1.0)
        hom = torch.cat([points, self._gpu_ones], dim=1)  # [N, 4]
        
        # 投影到裁剪空间
        clip = hom @ full.T  # [N, 4]
        w = clip[:, 3:4]  # [N, 1]
        
        # 过滤 w ≈ 0 的点
        valid_w = torch.abs(w).squeeze() > 1e-6
        if not torch.any(valid_w):
            if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
                print("[PreprocessViewer] 所有点 clip.w ≈ 0，可能在视锥平面上。")
            self._stats_counter += 1
            depth_buffer = torch.full((self.height, self.width), float('inf'), device=self.device, dtype=torch.float32)
            color_buffer = torch.zeros((self.height, self.width, 3), device=self.device, dtype=torch.float32)
            return depth_buffer, color_buffer
        
        clip = clip[valid_w]
        points = points[valid_w]
        colors = colors[valid_w]
        w = w[valid_w]
        
        # NDC 坐标
        ndc = clip[:, :3] / w  # [M, 3]
        
        # 裁剪测试
        inside = (
            (torch.abs(ndc[:, 0]) <= 1.0) &
            (torch.abs(ndc[:, 1]) <= 1.0) &
            (ndc[:, 2] >= -1.0) &
            (ndc[:, 2] <= 1.0)
        )
        
        if not torch.any(inside):
            if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
                ndc_min = ndc.min(dim=0)[0].cpu().numpy()
                ndc_max = ndc.max(dim=0)[0].cpu().numpy()
                print(
                    "[PreprocessViewer] 所有点均被 NDC 裁剪丢弃，"
                    f"ndc_min={ndc_min}, ndc_max={ndc_max}"
                )
            self._stats_counter += 1
            depth_buffer = torch.full((self.height, self.width), float('inf'), device=self.device, dtype=torch.float32)
            color_buffer = torch.zeros((self.height, self.width, 3), device=self.device, dtype=torch.float32)
            return depth_buffer, color_buffer
        
        ndc = ndc[inside]
        colors = colors[inside]
        points = points[inside]
        
        # 转换到屏幕坐标
        screen_x = ((ndc[:, 0] * 0.5 + 0.5) * self.width)
        screen_y = ((ndc[:, 1] * 0.5 + 0.5) * self.height)
        # 翻转 X 轴以匹配 OpenCV 坐标系
        screen_x = (self.width - 1) - screen_x
        
        # 计算深度（沿相机前方向的距离）
        cam_pos = torch.from_numpy(cam.position).to(self.device)
        cam_forward = torch.from_numpy(cam.forward).to(self.device)
        rel = points - cam_pos  # [M, 3]
        depth = (rel * cam_forward).sum(dim=1)  # [M]
        valid_depth = depth > 1e-4
        
        if not torch.any(valid_depth):
            if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
                print(f"[PreprocessViewer] 可见点 {points.shape[0]} 个，但深度全部 <= 0。")
            self._stats_counter += 1
            depth_buffer = torch.full((self.height, self.width), float('inf'), device=self.device, dtype=torch.float32)
            color_buffer = torch.zeros((self.height, self.width, 3), device=self.device, dtype=torch.float32)
            return depth_buffer, color_buffer
        
        screen_x = screen_x[valid_depth]
        screen_y = screen_y[valid_depth]
        colors = colors[valid_depth]
        depth = depth[valid_depth]
        
        # 屏幕边界检查
        valid_screen = (
            (screen_x >= 0) & (screen_x < self.width) &
            (screen_y >= 0) & (screen_y < self.height)
        )
        
        if not torch.any(valid_screen):
            depth_buffer = torch.full((self.height, self.width), float('inf'), device=self.device, dtype=torch.float32)
            color_buffer = torch.zeros((self.height, self.width, 3), device=self.device, dtype=torch.float32)
            return depth_buffer, color_buffer
        
        screen_x = screen_x[valid_screen]
        screen_y = screen_y[valid_screen]
        colors = colors[valid_screen].to(dtype=torch.float32)
        depth = depth[valid_screen].to(dtype=torch.float32)
        
        # 转换为整数像素坐标
        xs = screen_x.long()
        ys = screen_y.long()
        
        # 初始化缓冲区
        depth_buffer = self._gpu_depth_buffer
        color_buffer = self._gpu_color_buffer
        
        # 处理点大小（绘制多个像素）
        if self.point_size > 1:
            if (
                self._gpu_offset_cache is None
                or self._gpu_offset_cache[2] != self.point_size
            ):
                half = self.point_size // 2
                offsets_x = torch.arange(
                    -half,
                    half + 1,
                    device=self.device,
                    dtype=torch.long,
                )
                offsets_y = torch.arange(
                    -half,
                    half + 1,
                    device=self.device,
                    dtype=torch.long,
                )
                grid_x, grid_y = torch.meshgrid(
                    offsets_x,
                    offsets_y,
                    indexing="ij",
                )
                offsets_x_flat = grid_x.flatten()
                offsets_y_flat = grid_y.flatten()
                self._gpu_offset_cache = (
                    offsets_x_flat,
                    offsets_y_flat,
                    self.point_size,
                )
            else:
                offsets_x_flat, offsets_y_flat, _ = self._gpu_offset_cache
            
            # 为每个点生成偏移后的像素坐标
            xs_expanded = (xs.unsqueeze(1) + offsets_x_flat.unsqueeze(0)).flatten()
            ys_expanded = (ys.unsqueeze(1) + offsets_y_flat.unsqueeze(0)).flatten()
            colors_expanded = colors.unsqueeze(1).expand(-1, len(offsets_x_flat), -1).reshape(-1, 3)
            depth_expanded = depth.unsqueeze(1).expand(-1, len(offsets_x_flat)).flatten()
            
            # 边界检查
            valid = (
                (xs_expanded >= 0) & (xs_expanded < self.width) &
                (ys_expanded >= 0) & (ys_expanded < self.height)
            )
            
            xs_expanded = xs_expanded[valid]
            ys_expanded = ys_expanded[valid]
            colors_expanded = colors_expanded[valid]
            depth_expanded = depth_expanded[valid]
            
            # 使用索引更新（向量化）
            indices = ys_expanded * self.width + xs_expanded
            current_depth = depth_buffer.view(-1)[indices]
            update_mask = depth_expanded < current_depth
            
            if torch.any(update_mask):
                target_indices = indices[update_mask]
                depth_buffer.view(-1)[target_indices] = depth_expanded[update_mask]
                color_buffer.view(-1, 3)[target_indices] = colors_expanded[update_mask]
                write_count = int(update_mask.sum())
            else:
                write_count = 0
        else:
            # 单像素点
            indices = ys * self.width + xs
            current_depth = depth_buffer.view(-1)[indices]
            update_mask = depth < current_depth
            
            if torch.any(update_mask):
                target_indices = indices[update_mask]
                depth_buffer.view(-1)[target_indices] = depth[update_mask]
                color_buffer.view(-1, 3)[target_indices] = colors[update_mask]
                write_count = int(update_mask.sum())
            else:
                write_count = 0
        
        if self.print_stats and self._stats_counter % max(1, self.print_stats_interval) == 0:
            valid_w_count = int(valid_w.sum())
            inside_count = int(inside.sum())
            screen_valid_count = int(valid_screen.sum())
            valid_depth_count = int(valid_depth.sum())
            print(
                f"[PreprocessViewer] [GPU] 投影点 {self.points_xyz.shape[0]} -> w!=0 {valid_w_count} -> inside {inside_count} "
                f"-> 屏幕有效 {screen_valid_count} -> depth>0 {valid_depth_count} -> 写入像素 {write_count}。"
            )
        self._stats_counter += 1
        
        # 重塑为 [H, W, 3] 格式
        color_buffer = color_buffer.reshape(self.height, self.width, 3)
        return depth_buffer, color_buffer

    @staticmethod
    def _build_point_offsets(size: int) -> List[Tuple[int, int]]:
        if size <= 1:
            return [(0, 0)]
        half = size // 2
        offsets = []
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                offsets.append((dx, dy))
        return offsets

    def _log_camera_state(self, cam: SimpleNamespace) -> None:
        pos = cam.position
        forward = cam.forward
        bbox_min = self.points_xyz.min(axis=0)
        bbox_max = self.points_xyz.max(axis=0)
        center = self.points_xyz.mean(axis=0)
        print("[PreprocessViewer] --- 相机状态 ---")
        print(f"[PreprocessViewer] pos={pos}, forward={forward}")
        print(f"[PreprocessViewer] point bbox min={bbox_min}, max={bbox_max}, center={center}")

    def _draw_cameras(self, img_bgr: np.ndarray, cam: SimpleNamespace) -> None:
        full = cam.full_torch
        
        # 先绘制 VGGT 初始位姿（灰色相机，带照片）
        if self.vggt_init_cameras:
            self._draw_camera_list(img_bgr, cam, self.vggt_init_cameras, show_images=True)
        
        # 白色相机已关闭显示（注释掉）
        # if self.colmap_json_cameras:
        #     self._draw_camera_list(img_bgr, cam, self.colmap_json_cameras)
        
        # 最后绘制优化后的相机（彩色相机）
        if not self.cameras:
            return
        for cam_vis in self.cameras:
            points = cam_vis.frustum_points
            ndc = self.project_points_ndc(points, full)
            # 线段和文字的严格检查（保持原来的裁剪方式）
            valid = np.isfinite(ndc).all(axis=1)
            valid &= (np.abs(ndc[:, 0]) <= 1.2) & (np.abs(ndc[:, 1]) <= 1.2)
            valid &= (ndc[:, 2] >= -1.0) & (ndc[:, 2] <= 1.0)
            
            # 为照片显示创建更宽松的检查（允许在近距离时显示）
            valid_for_image = np.isfinite(ndc).all(axis=1)
            valid_for_image &= (ndc[:, 2] >= -5.0) & (ndc[:, 2] <= 5.0)  # 非常宽松的 z 值范围
            
            if not np.any(valid):
                continue

            screen = self._ndc_to_screen(ndc[:, :2])
            # 根据标志决定是否显示相机照片，使用更宽松的有效性检查
            if self.show_camera_images:
                self._overlay_camera_image(img_bgr, cam_vis, screen, valid_for_image)
            for a, b in cam_vis.frustum_segments:
                if not (valid[a] and valid[b]):
                    continue
                p0 = (int(screen[a, 0]), int(screen[a, 1]))
                p1 = (int(screen[b, 0]), int(screen[b, 1]))
                cv2.line(img_bgr, p0, p1, cam_vis.color_bgr, 1, cv2.LINE_AA)  # type: ignore  # noqa: E501

            # draw forward direction
            origin = cam_vis.center
            target = origin + cam_vis.forward * self.args.camera_axis_scale
            ndc_dir = self.project_points_ndc(
                np.stack([origin, target], axis=0), full
            )
            dir_valid = np.isfinite(ndc_dir).all(axis=1)
            dir_valid &= (np.abs(ndc_dir[:, 0]) <= 1.2) & (np.abs(ndc_dir[:, 1]) <= 1.2)
            # 恢复严格的 z 值范围，避免线段乱显示
            dir_valid &= (ndc_dir[:, 2] >= -1.0) & (ndc_dir[:, 2] <= 1.0)
            if np.all(dir_valid):
                screen_dir = self._ndc_to_screen(ndc_dir[:, :2])
                p0 = (int(screen_dir[0, 0]), int(screen_dir[0, 1]))
                p1 = (int(screen_dir[1, 0]), int(screen_dir[1, 1]))
                cv2.arrowedLine(  # type: ignore
                    img_bgr, p0, p1, cam_vis.color_bgr, 1, cv2.LINE_AA, tipLength=0.2
                )
            if valid[0]:
                self._draw_camera_label(img_bgr, screen[0], cam_vis)
    
    def _draw_camera_list(self, img_bgr: np.ndarray, cam: SimpleNamespace, camera_list: List[CameraVisual], show_images: bool = False) -> None:
        """绘制相机列表（用于灰色和白色相机）
        
        Args:
            show_images: 是否显示相机照片
        """
        full = cam.full_torch
        for cam_vis in camera_list:
            points = cam_vis.frustum_points
            ndc = self.project_points_ndc(points, full)
            # 线段和文字的严格检查（保持原来的裁剪方式）
            valid = np.isfinite(ndc).all(axis=1)
            valid &= (np.abs(ndc[:, 0]) <= 1.2) & (np.abs(ndc[:, 1]) <= 1.2)
            valid &= (ndc[:, 2] >= -1.0) & (ndc[:, 2] <= 1.0)
            
            # 为照片显示创建更宽松的检查（允许在近距离时显示）
            valid_for_image = np.isfinite(ndc).all(axis=1)
            valid_for_image &= (ndc[:, 2] >= -5.0) & (ndc[:, 2] <= 5.0)  # 非常宽松的 z 值范围
            
            if not np.any(valid):
                continue

            screen = self._ndc_to_screen(ndc[:, :2])
            # 根据标志决定是否显示相机照片，使用更宽松的有效性检查
            if show_images and self.show_camera_images:
                self._overlay_camera_image(img_bgr, cam_vis, screen, valid_for_image)
            for a, b in cam_vis.frustum_segments:
                if not (valid[a] and valid[b]):
                    continue
                p0 = (int(screen[a, 0]), int(screen[a, 1]))
                p1 = (int(screen[b, 0]), int(screen[b, 1]))
                cv2.line(img_bgr, p0, p1, cam_vis.color_bgr, 1, cv2.LINE_AA)  # type: ignore  # noqa: E501

            # draw forward direction
            origin = cam_vis.center
            target = origin + cam_vis.forward * self.args.camera_axis_scale
            ndc_dir = self.project_points_ndc(
                np.stack([origin, target], axis=0), full
            )
            dir_valid = np.isfinite(ndc_dir).all(axis=1)
            dir_valid &= (np.abs(ndc_dir[:, 0]) <= 1.2) & (np.abs(ndc_dir[:, 1]) <= 1.2)
            dir_valid &= (ndc_dir[:, 2] >= -1.0) & (ndc_dir[:, 2] <= 1.0)
            if np.all(dir_valid):
                screen_dir = self._ndc_to_screen(ndc_dir[:, :2])
                p0 = (int(screen_dir[0, 0]), int(screen_dir[0, 1]))
                p1 = (int(screen_dir[1, 0]), int(screen_dir[1, 1]))
                cv2.arrowedLine(  # type: ignore
                    img_bgr, p0, p1, cam_vis.color_bgr, 1, cv2.LINE_AA, tipLength=0.2
                )
            
            # 绘制相机标签（与正常相机相同）
            if valid[0]:
                self._draw_camera_label(img_bgr, screen[0], cam_vis)

    def _ndc_to_screen(self, ndc_xy: np.ndarray) -> np.ndarray:
        screen = super()._ndc_to_screen(ndc_xy)
        if screen.size == 0:
            return screen
        screen[:, 0] = (self.width - 1) - screen[:, 0]
        return screen

    def _draw_camera_label(
        self,
        img_bgr: np.ndarray,
        screen_pos: np.ndarray,
        cam_vis: CameraVisual,
    ) -> None:
        if screen_pos.size < 2:
            return

        text = cam_vis.name
        if not text:
            return

        font = cv2.FONT_HERSHEY_SIMPLEX  # type: ignore
        base_cam_size = 0.3
        font_scale = float(self.cam_size) / base_cam_size if base_cam_size > 0 else 1.0
        font_scale = max(font_scale, 0.1)
        thickness = max(1, int(round(font_scale * 1.5)))
        x = int(round(screen_pos[0] + 6.0))
        y = int(round(screen_pos[1] - 6.0))
        x = max(0, min(self.width - 1, x))
        y = max(0, min(self.height - 1, y))

        color = tuple(int(c) for c in cam_vis.color_bgr)
        cv2.putText(
            img_bgr,
            text,
            (x, y),
            font,
            font_scale,
            (0, 0, 0),
            thickness=thickness + 1,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            img_bgr,
            text,
            (x, y),
            font,
            font_scale,
            color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )

    def _load_cameras(self, sparse_dir: str) -> List[CameraVisual]:
        images_path = os.path.join(sparse_dir, "images.bin")
        cameras_path = os.path.join(sparse_dir, "cameras.bin")
        if not os.path.isfile(images_path) or not os.path.isfile(cameras_path):
            raise FileNotFoundError("缺少 images.bin 或 cameras.bin，无法加载相机。")

        extrinsics = read_extrinsics_binary(images_path)
        intrinsics = read_intrinsics_binary(cameras_path)

        cams: List[CameraVisual] = []
        palette = self._build_camera_palette()

        all_items = sorted(extrinsics.values(), key=lambda item: item.name)
        cam_forward_c = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        cam_up_c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        for idx, extr in enumerate(all_items):
            # 读取 COLMAP 格式位姿（world-to-camera）
            # COLMAP: R_w2c = qvec2rotmat(qvec), t_w2c = tvec
            # 相机中心（world 坐标系）: center = -R_w2c^T @ t_w2c
            R_w2c = qvec2rotmat(extr.qvec).astype(np.float32)  # world-to-camera 旋转矩阵
            tvec = extr.tvec.astype(np.float32)  # world-to-camera 平移
            center = -(R_w2c.T @ tvec)  # 相机中心在 world 坐标系中的位置
            
            # 计算相机方向（从 world-to-camera 旋转矩阵）
            R_c2w = R_w2c.T  # camera-to-world 旋转矩阵
            forward = normalize(R_c2w @ cam_forward_c)
            up = normalize(R_c2w @ cam_up_c)
            right = normalize(np.cross(forward, up))
            up = normalize(np.cross(right, forward))

            cam_intr = intrinsics.get(extr.camera_id)
            fov_x, fov_y = self._compute_camera_fov(cam_intr)
            frustum_pts, segments = self._build_frustum(
                center,
                forward,
                right,
                up,
                self.cam_size,
                fov_x,
                fov_y,
            )
            cams.append(
                CameraVisual(
                    name=extr.name,
                    center=center,
                    forward=forward,
                    right=right,
                    up=up,
                    color_bgr=palette[idx % len(palette)],
                    frustum_points=frustum_pts,
                    frustum_segments=segments,
                    image_bgr=self._load_camera_image(extr.name),
                )
            )
        return cams

    def _load_vggt_init_cameras(self, sparse_dir: str) -> List[CameraVisual]:
        """加载 VGGT 初始位姿（灰色相机）- 从 COLMAP 二进制格式读取"""
        # 文件保存在 colmap_dir/distorted/sparse/0/vggt_init/
        # sparse_dir 通常是 colmap_dir/sparse/0
        # 需要从 sparse_dir 构建 distorted 路径
        possible_paths = [
            os.path.join(sparse_dir, "vggt_init"),  # 先尝试 sparse/0/vggt_init/ 下（备用）
        ]
        
        # 从 sparse_dir 构建 distorted 路径
        # sparse_dir = colmap_dir/sparse/0
        # 需要 colmap_dir/distorted/sparse/0/vggt_init/
        if "sparse" in sparse_dir:
            # 从 sparse/0 回到 colmap_dir
            colmap_dir = os.path.dirname(os.path.dirname(sparse_dir))
            distorted_path = os.path.join(colmap_dir, "distorted", "sparse", "0", "vggt_init")
            possible_paths.insert(0, distorted_path)  # 优先尝试这个路径
        
        vggt_init_dir = None
        for path in possible_paths:
            images_bin = os.path.join(path, "images.bin")
            cameras_bin = os.path.join(path, "cameras.bin")
            if os.path.isfile(images_bin) and os.path.isfile(cameras_bin):
                vggt_init_dir = path
                break
        
        if vggt_init_dir is None:
            return []
        
        try:
            # 从 COLMAP 二进制格式读取（与正常相机相同的方式）
            images_path = os.path.join(vggt_init_dir, "images.bin")
            cameras_path = os.path.join(vggt_init_dir, "cameras.bin")
            
            extrinsics = read_extrinsics_binary(images_path)
            intrinsics = read_intrinsics_binary(cameras_path)
            
            cams: List[CameraVisual] = []
            gray_color = (128, 128, 128)  # 灰色 BGR
            
            cam_forward_c = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            cam_up_c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            
            all_items = sorted(extrinsics.values(), key=lambda item: item.name)
            for extr in all_items:
                # 读取 COLMAP 格式位姿（world-to-camera）
                # COLMAP: R_w2c = qvec2rotmat(qvec), t_w2c = tvec
                # 相机中心（world 坐标系）: center = -R_w2c^T @ t_w2c
                R_w2c = qvec2rotmat(extr.qvec).astype(np.float32)  # world-to-camera 旋转矩阵
                center = -(R_w2c.T @ extr.tvec.astype(np.float32))  # 相机中心在 world 坐标系中的位置
                
                # 计算相机方向（从 world-to-camera 旋转矩阵）
                R_c2w = R_w2c.T  # camera-to-world 旋转矩阵
                forward = normalize(R_c2w @ cam_forward_c)
                up = normalize(R_c2w @ cam_up_c)
                right = normalize(np.cross(forward, up))
                up = normalize(np.cross(right, forward))
                
                # 获取相机内参（用于计算 FOV）
                cam_intr = intrinsics.get(extr.camera_id)
                if cam_intr is None:
                    continue
                
                fov_x, fov_y = self._compute_camera_fov(cam_intr)
                
                frustum_pts, segments = self._build_frustum(
                    center,
                    forward,
                    right,
                    up,
                    self.cam_size,
                    fov_x,
                    fov_y,
                )
                # 加载相机照片（与正常相机相同）
                camera_image = self._load_camera_image(extr.name)
                
                cams.append(
                    CameraVisual(
                        name=f"{extr.name} (VGGT init)",
                        center=center,
                        forward=forward,
                        right=right,
                        up=up,
                        color_bgr=gray_color,
                        frustum_points=frustum_pts,
                        frustum_segments=segments,
                        image_bgr=camera_image,  # 加载照片以便显示
                    )
                )
            
            return cams
        except Exception as e:
            print(f"[PreprocessViewer] 加载 VGGT 初始位姿失败: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _load_vggt_init_pointcloud(self, sparse_dir: str):
        """加载 VGGT 初始点云"""
        # 文件保存在 colmap_dir/distorted/sparse/0/vggt_init/points3D.bin
        possible_paths = [
            os.path.join(sparse_dir, "vggt_init", "points3D.bin"),  # 备用路径
        ]
        
        # 从 sparse_dir 构建 distorted 路径
        if "sparse" in sparse_dir:
            colmap_dir = os.path.dirname(os.path.dirname(sparse_dir))
            distorted_path = os.path.join(colmap_dir, "distorted", "sparse", "0", "vggt_init", "points3D.bin")
            possible_paths.insert(0, distorted_path)
        
        points_path = None
        for path in possible_paths:
            if os.path.isfile(path):
                points_path = path
                break
        
        if points_path is None:
            return None, None
        
        try:
            xyz, rgb, _ = read_points3D_binary(points_path)
            if xyz.size == 0:
                return None, None
            
            xyz = xyz.astype(np.float32)
            rgb = rgb.astype(np.float32) / 255.0
            rgb = np.clip(rgb, 0.0, 1.0)
            
            # 可选：应用下采样
            if self.args.max_points is not None and xyz.shape[0] > self.args.max_points:
                rng = np.random.default_rng(self.args.seed)
                indices = rng.choice(xyz.shape[0], self.args.max_points, replace=False)
                xyz = xyz[indices]
                rgb = rgb[indices]
            
            return xyz, rgb
        except Exception as e:
            print(f"[PreprocessViewer] 加载 VGGT 初始点云失败: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def _load_colmap_json_cameras(self, sparse_dir: str) -> List[CameraVisual]:
        """加载 COLMAP JSON 位姿（白色相机）"""
        # 文件保存在 colmap_dir/distorted/sparse/0/colmap_poses.json
        possible_paths = [
            os.path.join(sparse_dir, "colmap_poses.json"),  # 先尝试 sparse/0/ 下（备用）
        ]
        
        # 从 sparse_dir 构建 distorted 路径
        if "sparse" in sparse_dir:
            colmap_dir = os.path.dirname(os.path.dirname(sparse_dir))
            distorted_path = os.path.join(colmap_dir, "distorted", "sparse", "0", "colmap_poses.json")
            possible_paths.insert(0, distorted_path)  # 优先尝试这个路径
        
        colmap_poses_file = None
        for path in possible_paths:
            if os.path.isfile(path):
                colmap_poses_file = path
                break
        
        if colmap_poses_file is None:
            return []
        
        try:
            with open(colmap_poses_file, 'r') as f:
                data = json.load(f)
            
            poses_data = data.get("poses", {})
            if len(poses_data) == 0:
                return []
            
            cams: List[CameraVisual] = []
            white_color = (255, 255, 255)  # 白色 BGR
            
            cam_forward_c = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            cam_up_c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            
            for image_name, pose_info in sorted(poses_data.items()):
                # 读取 COLMAP 格式位姿（world-to-camera）
                qvec = np.array(pose_info["qvec"], dtype=np.float32)  # world-to-camera 旋转（四元数）
                tvec = np.array(pose_info["tvec"], dtype=np.float32)  # world-to-camera 平移
                intrinsic = np.array(pose_info["intrinsic"], dtype=np.float32)
                width = pose_info.get("width", 1024)
                height = pose_info.get("height", 1024)
                
                # 转换为相机中心位置和方向
                # COLMAP: R_w2c = qvec2rotmat(qvec), t_w2c = tvec
                # 相机中心（world 坐标系）: center = -R_w2c^T @ t_w2c
                R_w2c = qvec2rotmat(qvec).astype(np.float32)  # world-to-camera 旋转矩阵
                center = -(R_w2c.T @ tvec)  # 相机中心在 world 坐标系中的位置
                
                # 计算相机方向（从 world-to-camera 旋转矩阵）
                R_c2w = R_w2c.T  # camera-to-world 旋转矩阵
                forward = normalize(R_c2w @ cam_forward_c)
                up = normalize(R_c2w @ cam_up_c)
                right = normalize(np.cross(forward, up))
                up = normalize(np.cross(right, forward))
                
                # 从内参矩阵计算 FOV
                fx = intrinsic[0, 0]
                fy = intrinsic[1, 1]
                
                fov_x = 2 * math.atan(width / (2 * fx))
                fov_y = 2 * math.atan(height / (2 * fy))
                
                frustum_pts, segments = self._build_frustum(
                    center,
                    forward,
                    right,
                    up,
                    self.cam_size,
                    fov_x,
                    fov_y,
                )
                cams.append(
                    CameraVisual(
                        name=f"{image_name} (COLMAP JSON)",
                        center=center,
                        forward=forward,
                        right=right,
                        up=up,
                        color_bgr=white_color,
                        frustum_points=frustum_pts,
                        frustum_segments=segments,
                        image_bgr=None,  # 不显示照片
                    )
                )
            
            return cams
        except Exception as e:
            print(f"[PreprocessViewer] 加载 COLMAP JSON 位姿失败: {e}")
            import traceback
            traceback.print_exc()
            return []

    @staticmethod
    def _build_camera_palette() -> List[Tuple[int, int, int]]:
        return [
            (255, 128, 128),
            (255, 200, 0),
            (0, 200, 255),
            (180, 255, 120),
            (255, 0, 255),
            (120, 180, 255),
            (255, 128, 0),
            (0, 255, 128),
        ]

    @staticmethod
    def _build_frustum(
        center: np.ndarray,
        forward: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        plane_distance: float,
        fov_x: float,
        fov_y: float,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        plane_distance = max(1e-3, plane_distance)
        tip = center
        plane_center = center + forward * plane_distance
        half_width = plane_distance * math.tan(fov_x / 2.0)
        half_height = plane_distance * math.tan(fov_y / 2.0)
        corners = [
            plane_center + right * half_width + up * half_height,
            plane_center - right * half_width + up * half_height,
            plane_center - right * half_width - up * half_height,
            plane_center + right * half_width - up * half_height,
        ]
        points = np.vstack([center, np.stack(corners, axis=0)]).astype(np.float32)
        segments = [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 1),
        ]
        return points, segments

    def _build_image_index(self) -> None:
        self._camera_image_index.clear()
        scene_root = os.path.abspath(self.args.scene_path)
        if os.path.basename(scene_root).startswith("colmap_"):
            scene_root = os.path.dirname(scene_root)

        search_roots = [scene_root]
        additional_roots = [
            os.path.join(scene_root, "images"),
            os.path.join(scene_root, "undistorted_images"),
            os.path.join(scene_root, "images_raw"),
            os.path.join(scene_root, "rgb"),
        ]
        for root in additional_roots:
            if os.path.isdir(root):
                search_roots.append(root)

        for root in search_roots:
            for dirpath, _, filenames in os.walk(root):
                for fname in filenames:
                    if fname not in self._camera_image_index:
                        self._camera_image_index[fname] = os.path.join(dirpath, fname)

    def _resolve_camera_image_path(self, camera_name: str) -> Optional[str]:
        candidate = self._camera_image_index.get(camera_name)
        if candidate is not None:
            return candidate
        base, ext = os.path.splitext(camera_name)
        if ext:
            return None
        for suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            candidate = self._camera_image_index.get(f"{base}{suffix}")
            if candidate:
                return candidate
        return None

    def _load_camera_image(self, camera_name: str) -> Optional[np.ndarray]:
        if camera_name in self._camera_image_cache:
            return self._camera_image_cache[camera_name]
        path = self._resolve_camera_image_path(camera_name)
        if path is None:
            self._camera_image_cache[camera_name] = None
            return None
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # type: ignore
        if img is None:
            self._camera_image_cache[camera_name] = None
            return None
        max_width = 256
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            new_h = max(1, int(round(h * scale)))
            img = cv2.resize(
                img,
                (max_width, new_h),
                interpolation=cv2.INTER_AREA,
            )
        img = cv2.flip(img, 0)  # type: ignore
        self._camera_image_cache[camera_name] = img
        return img

    def _overlay_camera_image(
        self,
        img_bgr: np.ndarray,
        cam_vis: CameraVisual,
        screen: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        if cam_vis.image_bgr is None:
            return
        plane_indices = np.array([1, 2, 3, 4], dtype=np.int32)
        if screen.shape[0] <= plane_indices.max():
            return
        # 放宽检查：只要中心点和至少1个角点可见，就尝试显示照片
        # 即使某些角点在屏幕外或超出范围，也尝试显示部分照片
        valid_plane_mask = valid[plane_indices]
        valid_plane_count = np.sum(valid_plane_mask)
        # 允许只要至少有1个角点有效就尝试显示（极端情况下可能只显示部分）
        if valid_plane_count < 1:
            return
        
        # 使用所有角点的屏幕坐标（包括可能在屏幕外的点）
        dest = screen[plane_indices].astype(np.float32)
        dest = dest[[1, 0, 3, 2]]  # 重新排序以匹配源点顺序
        h, w = cam_vis.image_bgr.shape[:2]
        if h == 0 or w == 0:
            return
        src = np.array(
            [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
            dtype=np.float32,
        )
        try:
            matrix = cv2.getPerspectiveTransform(src, dest)
        except cv2.error:
            return

        image_to_draw = cv2.flip(cam_vis.image_bgr, 1)  # type: ignore
        warped = cv2.warpPerspective(
            image_to_draw,
            matrix,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        mask = cv2.warpPerspective(
            np.ones((h, w), dtype=np.uint8) * 255,
            matrix,
            (self.width, self.height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        visible = mask > 128
        if not np.any(visible):
            return
        img_bgr[visible] = warped[visible]

    def _default_fovs(self) -> Tuple[float, float]:
        fov_y = math.radians(self.args.fov_y)
        height = max(1, self.args.height)
        aspect = max(1e-6, self.args.width / float(height))
        fov_x = 2.0 * math.atan(math.tan(fov_y / 2.0) * aspect)
        return fov_x, fov_y

    def _compute_camera_fov(
        self, camera: Optional[Camera]
    ) -> Tuple[float, float]:
        default_fov_x, default_fov_y = self._default_fovs()
        if camera is None:
            return default_fov_x, default_fov_y

        params = camera.params
        fx: Optional[float] = None
        fy: Optional[float] = None
        model = camera.model

        if params is not None and params.size > 0:
            if model in {
                "PINHOLE",
                "OPENCV",
                "FULL_OPENCV",
                "OPENCV_FISHEYE",
                "FOV",
            }:
                if params.size >= 2:
                    fx, fy = float(params[0]), float(params[1])
            elif model in {
                "SIMPLE_PINHOLE",
                "SIMPLE_RADIAL",
                "SIMPLE_RADIAL_FISHEYE",
            }:
                fx = fy = float(params[0])
            else:
                fx = float(params[0])
                fy = float(params[1]) if params.size >= 2 else float(params[0])

        fov_x = default_fov_x
        fov_y = default_fov_y
        if fx is not None and fx > 1e-6 and camera.width > 0:
            fov_x = 2.0 * math.atan(camera.width / (2.0 * fx))
        if fy is not None and fy > 1e-6 and camera.height > 0:
            fov_y = 2.0 * math.atan(camera.height / (2.0 * fy))
        return fov_x, fov_y


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于预处理结果 (COLMAP) 的点云 + 相机可视化工具"
    )
    parser.add_argument(
        "--scene_path",
        required=True,
        help="指向场景根目录 (包含 point/colmap_* ) 或具体的 colmap_* 目录。",
    )
    parser.add_argument(
        "--reference_frame",
        type=int,
        default=0,
        help="使用哪一帧的 COLMAP 工程作为参考 (默认 0)。",
    )
    parser.add_argument("--width", type=int, default=1280, help="窗口宽度像素。")
    parser.add_argument("--height", type=int, default=720, help="窗口高度像素。")
    parser.add_argument("--fov_y", type=float, default=60.0, help="观察相机垂直 FOV。")
    parser.add_argument(
        "--max_points",
        type=int,
        default=200_000,
        help="可视化点云的最大点数，超出将随机下采样 (默认 200k)。",
    )
    parser.add_argument(
        "--cam_size",
        type=float,
        default=0.3,
        help="相机可视化矩形到底点的距离（世界单位）。",
    )
    parser.add_argument(
        "--camera_axis_scale",
        type=float,
        default=0.2,
        help="相机朝向箭头长度。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="点云下采样随机种子。",
    )
    parser.add_argument(
        "--print_stats",
        action="store_true",
        help="打印投影统计信息，便于排查点云不可见问题。",
    )
    parser.add_argument(
        "--print_stats_interval",
        type=int,
        default=60,
        help="打印统计的帧间隔，默认 60 帧。",
    )
    parser.add_argument(
        "--print_camera_info",
        action="store_true",
        help="打印相机位置、朝向与点云包围盒信息。",
    )
    parser.add_argument(
        "--point_size",
        type=int,
        default=1,
        help="在屏幕上绘制点的像素边长（奇数）。",
    )
    parser.add_argument(
        "--axis_mode",
        type=str,
        choices=["Z_UP", "mY_UP"],
        default=DEFAULT_AXIS_MODE,
        help="选择世界坐标系上方向（Z_UP 或 mY_UP，默认 mY_UP 对应 Y 轴向下数据集）。",
    )
    parser.add_argument(
        "--use_gpu",
        action="store_true",
        default=True,
        help="使用 GPU 加速点云渲染（如果 CUDA 可用）。",
    )
    parser.add_argument(
        "--no_gpu",
        dest="use_gpu",
        action="store_false",
        help="禁用 GPU 加速，强制使用 CPU 渲染。",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    viewer = PreprocessViewer(args)
    viewer.run()


if __name__ == "__main__":
    main()

