import math
import os
import random
import sys
import time
import numpy as np
import pygame
from PIL import Image, ImageDraw

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

print(f"[INFO] Active Python: {sys.executable} | Numba JIT: {HAS_NUMBA}")

# =========================================================
# 1. INITIALIZATION & SETTINGS
# =========================================================
pygame.init()

WIDTH, HEIGHT = 1150, 820
screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
pygame.display.set_caption("Worm's Garden Adventure 3D")

# 关闭文本输入法拦截，确保 Windows 中英文输入法下按键秒响应
pygame.key.stop_text_input()

clock = pygame.time.Clock()
FPS = 60
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 内部渲染分辨率预设 (按 F5 循环切换)
QUALITY_PRESETS = [
    ("FAST", 360),       # 极速模式 (360p)
    ("BALANCED", 480),   # 默认流畅高清模式 (480p)
    ("SHARP", 720),      # 超清模式 (720p)
    ("NATIVE", None),    # 1:1 匹配当前窗口分辨率
]

# 场景配色
BLACK = (10, 10, 16)
WHITE = (255, 255, 255)
RED = (255, 0, 0)

STONE_LIGHT = (178, 182, 184)
GOLD = (255, 195, 30)
START_GREEN = (40, 220, 75)
CHECKER_BLACK = (15, 15, 15)
CHECKER_WHITE = (245, 245, 245)

WATER_DARK = (5, 35, 75)
WATER_BLUE = (10, 90, 155)
WATER_HIGHLIGHT = (165, 230, 255)

FIREWORK_COLORS = [
    (40, 140, 255),
    (255, 80, 150),
    (170, 70, 255),
    (255, 200, 45),
]

WORM_GREEN = (75, 195, 65)
WORM_SEG_COLORS = [
    (35, 125, 35),
    (45, 155, 45),
    (55, 175, 50),
    WORM_GREEN,
]

BIRD_BODY = (18, 18, 26)
BIRD_WING = (45, 45, 62)
BIRD_BEAK = (255, 175, 30)

# 游戏与 3D 空间比例参数
COLS = 23
ROWS = 15
CELL = 50.0
WALL_THICKNESS = 8.0
CELL_3D = 2.0
SCALE_2D_TO_3D = CELL_3D / CELL

BALL_RADIUS = 11.0
BALL_SPEED = 230.0
DASH_MULTIPLIER = 1.65
TURN_SPEED_CAM3 = 2.8

JUMP_DURATION = 0.55
JUMP_COOLDOWN = 0.65
JUMP_HEIGHT_3D = 1.45

WATER_HOLE_COUNT = 9
WATER_HOLE_RADIUS = 13.0

ENEMY_RADIUS = 10.0
ENEMY_SPEED = 75.0

SILVER_VALUE = 50
GOLD_VALUE = 100
TOTAL_MEDALS = 4

MAX_PARTICLES = 120
SPARK_INTERVAL = 0.05

START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)

NEAR_PLANE = 0.3
FAR_PLANE = 110.0

# 方向光与环境光照参数
LIGHT_DIR = np.array([0.35, 0.88, 0.32], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)
LIGHT_TINT = np.array([1.02, 1.01, 0.98], dtype=np.float32)
AMBIENT_LIGHT = 0.50
DIFFUSE_LIGHT = 0.50
FOG_COL = np.array([175, 210, 195], dtype=np.float32)
SKY_COL = np.array([28, 78, 38], dtype=np.uint8)

SHADE_BINS = 32
SHADE_MIN = 0.42
SHADE_MAX = 1.12

font = pygame.font.Font(None, 25)
small_font = pygame.font.Font(None, 19)


# =========================================================
# 1.5 PILLOW 高清纹理生成与预烘焙光照查找表 (LUT)
# =========================================================
def generate_pillow_textures():
    """使用 Pillow 生成 128x128 无缝平铺草地与石砖纹理，并预烘焙 uint8 光照 LUT"""
    tex_size = 128

    grass_path = os.path.join(SCRIPT_DIR, "grass_tex.png")
    rng = random.Random(12)
    g_img = Image.new("RGB", (tex_size, tex_size), (42, 108, 50))
    g_draw = ImageDraw.Draw(g_img)
    g_draw.rectangle((0, 0, 63, 63), fill=(46, 114, 54))
    g_draw.rectangle((64, 64, 127, 127), fill=(46, 114, 54))
    for _ in range(1100):
        x, y = rng.randrange(tex_size), rng.randrange(tex_size)
        tone = rng.choice([(30, 88, 40), (56, 132, 62), (78, 156, 74), (36, 98, 45)])
        g_draw.line((x, y, (x + 1) % tex_size, (y - 4) % tex_size), fill=tone, width=1)
    g_img.save(grass_path, format="PNG")

    stone_path = os.path.join(SCRIPT_DIR, "stone_tex.png")
    s_img = Image.new("RGB", (tex_size, tex_size), (128, 132, 138))
    s_draw = ImageDraw.Draw(s_img)
    rng_s = random.Random(99)

    row_h = 32
    brick_w = 64
    for r_idx, row_y in enumerate(range(0, tex_size, row_h)):
        offset = (brick_w // 2) if (r_idx % 2 == 1) else 0
        s_draw.rectangle((0, row_y, tex_size - 1, row_y + 2), fill=(58, 62, 68))
        s_draw.line((0, row_y + 3, tex_size - 1, row_y + 3), fill=(176, 182, 188), width=1)
        s_draw.line((0, row_y + row_h - 1, tex_size - 1, row_y + row_h - 1), fill=(86, 90, 96), width=1)
        for col_x in range(0, tex_size, brick_w):
            vx = (col_x + offset) % tex_size
            shade_shift = rng_s.randint(-10, 10)
            b_col = (128 + shade_shift, 132 + shade_shift, 138 + shade_shift)
            bx0 = (vx + 3) % tex_size
            if bx0 + brick_w - 4 <= tex_size:
                s_draw.rectangle((bx0, row_y + 4, bx0 + brick_w - 5, row_y + row_h - 2), fill=b_col)
            s_draw.rectangle((vx, row_y, (vx + 2) % tex_size, row_y + row_h - 1), fill=(58, 62, 68))
            s_draw.line(((vx + 3) % tex_size, row_y + 3, (vx + 3) % tex_size, row_y + row_h - 2), fill=(172, 178, 184), width=1)

    for _ in range(900):
        x, y = rng_s.randrange(tex_size), rng_s.randrange(tex_size)
        tone = rng_s.choice([(96, 100, 106), (154, 158, 164), (112, 116, 122)])
        s_draw.point((x, y), fill=tone)
    s_img.save(stone_path, format="PNG")

    g_arr = np.asarray(g_img, dtype=np.float32)
    s_arr = np.asarray(s_img, dtype=np.float32)

    ground_shade = (AMBIENT_LIGHT + DIFFUSE_LIGHT * float(LIGHT_DIR[1])) * LIGHT_TINT
    grass_lit_2d = np.clip(g_arr * ground_shade, 0, 255).astype(np.uint8)
    grass_lit_flat = grass_lit_2d.reshape(-1, 3)

    s_flat = s_arr.reshape(-1, 3)
    stone_lut_flat = np.empty((SHADE_BINS, tex_size * tex_size, 3), dtype=np.uint8)
    for b in range(SHADE_BINS):
        s_val = SHADE_MIN + (SHADE_MAX - SHADE_MIN) * (b / (SHADE_BINS - 1))
        stone_lut_flat[b] = np.clip(s_flat * (s_val * LIGHT_TINT), 0, 255).astype(np.uint8)
    stone_lut_2d = stone_lut_flat.reshape(SHADE_BINS, tex_size, tex_size, 3)

    return s_arr, grass_lit_2d, grass_lit_flat, stone_lut_2d, stone_lut_flat


STONE_TEX, GRASS_LIT_2D, GRASS_LIT_FLAT, STONE_LUT_2D, STONE_LUT_FLAT = generate_pillow_textures()


def sample_lit_texture_uint8(tex_2d, tex_flat, u, v, bilinear=False):
    """零 np.floor 偏移整数查找的高速 uint8 纹理采样器 (支持 Nearest 与 Bilinear)"""
    if not bilinear:
        tx = (u * 128.0 + 4096.0).astype(np.int32) & 127
        ty = (v * 128.0 + 4096.0).astype(np.int32) & 127
        return tex_flat[(ty << 7) | tx]

    fx = u * 128.0 + 4095.5
    fy = v * 128.0 + 4095.5
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]

    x0_m = x0 & 127
    y0_m = y0 & 127
    x1_m = (x0 + 1) & 127
    y1_m = (y0 + 1) & 127

    c00 = tex_2d[y0_m, x0_m].astype(np.float32)
    c10 = tex_2d[y0_m, x1_m].astype(np.float32)
    c01 = tex_2d[y1_m, x0_m].astype(np.float32)
    c11 = tex_2d[y1_m, x1_m].astype(np.float32)

    top = c00 + (c10 - c00) * wx
    bot = c01 + (c11 - c01) * wx
    return np.clip(top + (bot - top) * wy, 0, 255).astype(np.uint8)


# =========================================================
# 2. 4x4 3D 矩阵变换与几何数学库
# =========================================================
def compute_render_size(win_w, win_h, target_h):
    win_w = max(1, win_w)
    win_h = max(1, win_h)
    if target_h is None:
        return win_w, win_h
    target_h = min(1400, max(160, int(target_h)))
    target_w = max(160, round(win_w * target_h / win_h))
    return int(target_w), int(target_h)


def translation(tx, ty, tz):
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def rotation_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [1, 0, 0, 0],
        [0, c, -s, 0],
        [0, s, c, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)


def rotation_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [c, 0, s, 0],
        [0, 1, 0, 0],
        [-s, 0, c, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [c, -s, 0, 0],
        [s, c, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)


def scale(sx, sy, sz):
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    return m


def perspective_matrix(fov_y, aspect, near, far):
    f = 1.0 / math.tan(fov_y * 0.5)
    nf = 1.0 / (near - far)
    return np.array([
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, (far + near) * nf, 2.0 * far * near * nf],
        [0.0, 0.0, -1.0, 0.0],
    ], dtype=np.float32)


def orthographic_matrix(half_w, half_h, near, far):
    nf = 1.0 / (near - far)
    return np.array([
        [1.0 / half_w, 0.0, 0.0, 0.0],
        [0.0, 1.0 / half_h, 0.0, 0.0],
        [0.0, 0.0, 2.0 * nf, (far + near) * nf],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)


def cell_center_2d(cell):
    x, y = cell
    return np.array([x * CELL + CELL / 2.0, y * CELL + CELL / 2.0], dtype=np.float32)


def pos2d_to_3d(pos2d, y=0.0):
    return np.array([pos2d[0] * SCALE_2D_TO_3D, y, pos2d[1] * SCALE_2D_TO_3D], dtype=np.float32)


def clip_textured_triangle_near(v0, v1, v2, uv0, uv1, uv2, near=NEAR_PLANE):
    """Sutherland-Hodgman 近平面裁剪并同步插值 UV 坐标"""
    poly = [(v0, uv0), (v1, uv1), (v2, uv2)]
    out = []
    for i in range(3):
        curr_p, curr_uv = poly[i]
        prev_p, prev_uv = poly[i - 1]
        curr_in = curr_p[2] <= -near
        prev_in = prev_p[2] <= -near
        if curr_in != prev_in:
            t = (-near - prev_p[2]) / (curr_p[2] - prev_p[2] + 1e-8)
            out.append((prev_p + t * (curr_p - prev_p), prev_uv + t * (curr_uv - prev_uv)))
        if curr_in:
            out.append((curr_p, curr_uv))
    if len(out) < 3:
        return []
    if len(out) == 3:
        return [(out[0][0], out[1][0], out[2][0], out[0][1], out[1][1], out[2][1])]
    return [
        (out[0][0], out[1][0], out[2][0], out[0][1], out[1][1], out[2][1]),
        (out[0][0], out[2][0], out[3][0], out[0][1], out[2][1], out[3][1]),
    ]


def save_clean_screenshot(surface):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"screenshot_3d_{timestamp}.png"
    filepath = os.path.join(SCRIPT_DIR, filename)
    raw_bytes = pygame.image.tostring(surface, "RGB")
    img = Image.frombytes("RGB", surface.get_size(), raw_bytes)
    img.save(filepath, format="PNG")
    return filename


# =========================================================
# 3. 3D 基础体素构建辅助函数
# =========================================================
_CUBE_VERTS = np.array([
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5], [0.5, 0.5,  0.5], [-0.5, 0.5,  0.5],
], dtype=np.float32)

_BOX_FACES_NO_BOTTOM = np.array([
    [0, 2, 1], [0, 3, 2],
    [4, 5, 6], [4, 6, 7],
    [0, 4, 7], [0, 7, 3],
    [1, 2, 6], [1, 6, 5],
    [3, 7, 6], [3, 6, 2],
], dtype=np.int32)


def build_box(cx, cy, cz, box_w, box_h, box_d, color, top_color=None, yaw=0.0):
    v = _CUBE_VERTS * np.array([box_w, box_h, box_d], dtype=np.float32)
    if yaw != 0.0:
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        v = v @ rot.T
    v = v + np.array([cx, cy, cz], dtype=np.float32)
    tris = v[_BOX_FACES_NO_BOTTOM]
    cols = np.repeat(np.array([color], dtype=np.float32), 10, axis=0)
    if top_color is not None:
        cols[8:] = np.array(top_color, dtype=np.float32)
    return tris, cols


def build_textured_wall_box(cx, cy, cz, box_w, box_h, box_d):
    """构建带完整 6 面 (侧面+顶面) UV 坐标的 3D 石砖墙体"""
    stone_mean = STONE_TEX.mean(axis=(0, 1))
    stone_top = np.clip(stone_mean * 1.24, 0, 255)
    tris, cols = build_box(cx, cy, cz, box_w, box_h, box_d, stone_mean, stone_top)

    u_x = box_w * 0.65
    u_z = box_d * 0.65
    v_y = box_h * 0.80
    top_u = box_w * 0.50
    top_v = box_d * 0.50

    uvs = np.array([
        [[0.0, v_y], [u_x, 0.0], [u_x, v_y]],
        [[0.0, v_y], [0.0, 0.0], [u_x, 0.0]],
        [[0.0, v_y], [u_x, v_y], [u_x, 0.0]],
        [[0.0, v_y], [u_x, 0.0], [0.0, 0.0]],
        [[0.0, v_y], [u_z, v_y], [u_z, 0.0]],
        [[0.0, v_y], [u_z, 0.0], [0.0, 0.0]],
        [[0.0, v_y], [0.0, 0.0], [u_z, 0.0]],
        [[0.0, v_y], [u_z, 0.0], [u_z, v_y]],
        [[0.0, 0.0], [0.0, top_v], [top_u, top_v]],
        [[0.0, 0.0], [top_u, top_v], [top_u, 0.0]],
    ], dtype=np.float32)
    tex_ids = np.full(10, 2, dtype=np.int32)
    return tris, cols, uvs, tex_ids


def build_ground_disc(cx, y, cz, rx, rz, color, segments=6):
    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    pts = np.stack([
        cx + np.cos(angles) * rx,
        np.full_like(angles, y),
        cz + np.sin(angles) * rz,
    ], axis=-1).astype(np.float32)
    center = np.array([cx, y, cz], dtype=np.float32)
    tris = []
    for i in range(segments):
        p1 = pts[i]
        p2 = pts[(i + 1) % segments]
        if np.cross(p1 - center, p2 - center)[1] < 0:
            tris.append([center, p2, p1])
        else:
            tris.append([center, p1, p2])
    tris_arr = np.array(tris, dtype=np.float32)
    cols = np.repeat(np.array([color], dtype=np.float32), len(tris_arr), axis=0)
    return tris_arr, cols


# =========================================================
# 4. 摄像机、双投影与全图/局部视野控制
# =========================================================
class Camera:
    def __init__(self):
        self.preset = 1
        self.projection_mode = "PERSP"
        self.orbit_yaw = 0.0
        self.zoom_scale = 1.0
        self.eye = np.array([23.0, 22.0, 28.0], dtype=np.float32)
        self.target = np.array([23.0, 0.0, 15.0], dtype=np.float32)
        self.fov = math.radians(52.0)

    def toggle_projection(self):
        self.projection_mode = "ORTHO" if self.projection_mode == "PERSP" else "PERSP"
        return self.projection_mode

    def adjust_zoom(self, delta):
        self.zoom_scale = max(0.45, min(2.65, self.zoom_scale + delta))

    def reset_orbit_zoom(self):
        self.orbit_yaw = 0.0
        self.zoom_scale = 1.0

    def get_ortho_half_height(self):
        dist = float(np.linalg.norm(self.target - self.eye))
        dist = max(4.5, dist)
        return dist * math.tan(self.fov * 0.5)

    def get_cull_params(self, cull_mode="FULL"):
        """
        默认 FULL 模式: 完整加载整张迷宫地图 (配合视锥体屏幕边界剔除)，
        游玩时画面内所有区域完整显示，绝不出现半截裁切边缘；
        按 V 键可切换至 LOCAL (16.5m 大范围局部模式)。
        """
        if cull_mode == "FULL":
            return float(self.target[0]), float(self.target[2]), None

        fwd_2d, _ = self.get_ground_basis_2d()
        cx = float(self.target[0] + fwd_2d[0] * 1.5)
        cz = float(self.target[2] + fwd_2d[1] * 1.5)
        return cx, cz, 16.5

    def _rotate_xz(self, offset, angle):
        if angle == 0.0:
            return offset
        c, s = math.cos(angle), math.sin(angle)
        ox, oy, oz = offset[0], offset[1], offset[2]
        return np.array([ox * c + oz * s, oy, -ox * s + oz * c], dtype=np.float32)

    def get_ground_basis_2d(self):
        fx = float(self.target[0] - self.eye[0])
        fz = float(self.target[2] - self.eye[2])
        length = math.hypot(fx, fz)
        if length < 1e-5:
            fwd = np.array([0.0, -1.0], dtype=np.float32)
        else:
            fwd = np.array([fx / length, fz / length], dtype=np.float32)
        right = np.array([-fwd[1], fwd[0]], dtype=np.float32)
        return fwd, right

    def update(self, player_pos3d, player_yaw, dt, snap=False, game=None, keys=None):
        if keys is not None and self.preset in (1, 2):
            if keys[pygame.K_q]:
                self.orbit_yaw += 1.65 * dt
            if keys[pygame.K_e]:
                self.orbit_yaw -= 1.65 * dt

        if self.preset == 1:
            base_off = np.array([0.0, 18.0 * self.zoom_scale, 12.0 * self.zoom_scale], dtype=np.float32)
            rot_off = self._rotate_xz(base_off, self.orbit_yaw)
            desired_eye = player_pos3d + rot_off
            desired_target = player_pos3d + np.array([0.0, 0.0, -0.5], dtype=np.float32)
            blend_rate = 9.0
        elif self.preset == 2:
            base_off = np.array([-11.0 * self.zoom_scale, 12.5 * self.zoom_scale, 11.0 * self.zoom_scale], dtype=np.float32)
            rot_off = self._rotate_xz(base_off, self.orbit_yaw)
            desired_eye = player_pos3d + rot_off
            desired_target = player_pos3d + np.array([0.5, 0.2, -0.5], dtype=np.float32)
            blend_rate = 9.0
        else:
            fx, fz = math.sin(player_yaw), math.cos(player_yaw)
            max_back = max(1.6, min(5.5, 3.8 * self.zoom_scale))
            safe_back = max_back
            if game is not None:
                safe_back = 0.9
                d_test = 0.9
                while d_test <= max_back:
                    tx = (player_pos3d[0] - fx * d_test) / SCALE_2D_TO_3D
                    tz = (player_pos3d[2] - fz * d_test) / SCALE_2D_TO_3D
                    if game.circle_hits_wall((tx, tz)):
                        break
                    safe_back = d_test
                    d_test += 0.25

            desired_eye = player_pos3d + np.array([-fx * safe_back, 2.55, -fz * safe_back], dtype=np.float32)
            desired_target = player_pos3d + np.array([fx * 3.6, 0.45, fz * 3.6], dtype=np.float32)
            blend_rate = 13.0

        if snap:
            self.eye = desired_eye.copy()
            self.target = desired_target.copy()
        else:
            blend = min(1.0, dt * blend_rate)
            self.eye += (desired_eye - self.eye) * blend
            self.target += (desired_target - self.target) * blend

    def get_view_matrix(self):
        forward = self.target - self.eye
        norm = np.linalg.norm(forward)
        forward = forward / norm if norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)

        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        r_norm = np.linalg.norm(right)
        right = right / r_norm if r_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

        up = np.cross(right, forward)
        view = np.eye(4, dtype=np.float32)
        view[0, :3] = right
        view[1, :3] = up
        view[2, :3] = -forward
        view[0, 3] = -np.dot(right, self.eye)
        view[1, 3] = -np.dot(up, self.eye)
        view[2, 3] = np.dot(forward, self.eye)
        return view

    def screen_to_ground_3d(self, mouse_pos, screen_w, screen_h, target_y=0.9):
        mx, my = mouse_pos
        aspect = screen_w / max(1, screen_h)
        ndc_x = (2.0 * mx / max(1, screen_w)) - 1.0
        ndc_y = 1.0 - (2.0 * my / max(1, screen_h))

        view = self.get_view_matrix()
        rot_inv = view[:3, :3].T

        if self.projection_mode == "ORTHO":
            half_h = self.get_ortho_half_height()
            half_w = half_h * aspect
            origin_cam = np.array([ndc_x * half_w, ndc_y * half_h, 0.0], dtype=np.float32)
            ray_origin = self.eye + (rot_inv @ origin_cam)
            ray_world = rot_inv @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            tan_half_fov = math.tan(self.fov * 0.5)
            ray_cam = np.array([
                ndc_x * aspect * tan_half_fov,
                ndc_y * tan_half_fov,
                -1.0,
            ], dtype=np.float32)
            ray_origin = self.eye
            ray_world = rot_inv @ ray_cam

        r_len = np.linalg.norm(ray_world)
        if r_len > 1e-6:
            ray_world /= r_len

        if abs(ray_world[1]) > 1e-4:
            t = (target_y - ray_origin[1]) / ray_world[1]
            if t > 0.5:
                hit = ray_origin + ray_world * min(t, 65.0)
                hit[1] = target_y
                return hit

        fallback = ray_origin + ray_world * 18.0
        fallback[1] = max(1.2, fallback[1])
        return fallback


# =========================================================
# 5. 游戏核心逻辑 (含 3D 真实高度碰撞 + SHIFT 涡轮冲刺)
# =========================================================
DIRECTIONS = {
    "N": (0, -1, "S"),
    "E": (1, 0, "W"),
    "S": (0, 1, "N"),
    "W": (-1, 0, "E"),
}


class WormGardenGame:
    def __init__(self):
        self.score = 0
        self.level = 1
        self.maze = []
        self.wall_rects = []

        self.static_tris = np.zeros((0, 3, 3), dtype=np.float32)
        self.static_centers = np.zeros((0, 3), dtype=np.float32)
        self.static_base_cols = np.zeros((0, 3), dtype=np.float32)
        self.static_norms = np.zeros((0, 3), dtype=np.float32)
        self.static_uvs = np.zeros((0, 3, 2), dtype=np.float32)
        self.static_tex_ids = np.zeros((0,), dtype=np.int32)
        self.floor_wire_tris = np.zeros((0, 3, 3), dtype=np.float32)

        self.position = cell_center_2d(START_CELL)
        self.worm_yaw = math.pi * 0.5
        self.walk_phase = 0.0
        self.jump_timer = 0.0
        self.jump_cooldown = 0.0
        self.spark_timer = 0.0

        self.stamina = 1.0
        self.is_dashing = False

        self.water_holes = []
        self.water_hole_cells = set()
        self.medals = []
        self.enemies = []
        self.particles = []
        self.collected_medals = 0
        self.start_time = time.time()
        self.toast_msg = ""
        self.toast_timer = 0.0

        self.generate_level()

    def get_jump_height(self):
        if self.jump_timer <= 0.0:
            return 0.0
        prog = 1.0 - (self.jump_timer / JUMP_DURATION)
        return math.sin(prog * math.pi) * JUMP_HEIGHT_3D

    def set_toast(self, msg, duration=1.8):
        self.toast_msg = msg
        self.toast_timer = duration

    def generate_maze(self):
        self.maze = [
            [{"walls": {"N": True, "E": True, "S": True, "W": True}, "visited": False} for _ in range(COLS)]
            for _ in range(ROWS)
        ]
        stack = [START_CELL]
        sx, sy = START_CELL
        self.maze[sy][sx]["visited"] = True

        while stack:
            x, y = stack[-1]
            neighbors = []
            for d, (dx, dy, opp) in DIRECTIONS.items():
                nx, ny = x + dx, y + dy
                if 0 <= nx < COLS and 0 <= ny < ROWS and not self.maze[ny][nx]["visited"]:
                    neighbors.append((nx, ny, d, opp))
            if neighbors:
                nx, ny, d, opp = random.choice(neighbors)
                self.maze[y][x]["walls"][d] = False
                self.maze[ny][nx]["walls"][opp] = False
                self.maze[ny][nx]["visited"] = True
                stack.append((nx, ny))
            else:
                stack.pop()

        self.maze[START_CELL[1]][START_CELL[0]]["walls"]["W"] = False
        self.maze[FINISH_CELL[1]][FINISH_CELL[0]]["walls"]["E"] = False

    def build_walls_and_static_mesh(self):
        self.wall_rects = []
        half = WALL_THICKNESS / 2.0
        t = WALL_THICKNESS

        for y in range(ROWS):
            for x in range(COLS):
                px, py = x * CELL, y * CELL
                w = self.maze[y][x]["walls"]
                if w["N"]:
                    self.wall_rects.append(pygame.Rect(px - half, py - half, CELL + t, t))
                if w["W"]:
                    self.wall_rects.append(pygame.Rect(px - half, py - half, t, CELL + t))
                if w["E"] and x == COLS - 1:
                    self.wall_rects.append(pygame.Rect(px + CELL - half, py - half, t, CELL + t))
                if w["S"] and y == ROWS - 1:
                    self.wall_rects.append(pygame.Rect(px - half, py + CELL - half, CELL + t, t))

        start_py = START_CELL[1] * CELL
        finish_py = FINISH_CELL[1] * CELL
        self.wall_rects.append(pygame.Rect(-t, start_py - half, t, CELL + t))
        self.wall_rects.append(pygame.Rect(COLS * CELL, finish_py - half, t, CELL + t))

        floor_tris = []
        grid_c, grid_r = 8, 5
        step_x = (COLS * CELL_3D) / grid_c
        step_z = (ROWS * CELL_3D) / grid_r
        for r in range(grid_r):
            z0, z1 = r * step_z, (r + 1) * step_z
            for c in range(grid_c):
                x0, x1 = c * step_x, (c + 1) * step_x
                floor_tris.append([[x0, 0.0, z0], [x0, 0.0, z1], [x1, 0.0, z1]])
                floor_tris.append([[x0, 0.0, z0], [x1, 0.0, z1], [x1, 0.0, z0]])
        self.floor_wire_tris = np.array(floor_tris, dtype=np.float32)

        tris_list = []
        cols_list = []
        uv_list = []
        tex_id_list = []

        # 0) 分块草地网格 (每格 2 个三角形，tex_id = 1)
        g_tris = []
        g_uvs = []
        for gz in range(-1, ROWS + 1):
            z0, z1 = gz * CELL_3D, (gz + 1) * CELL_3D
            for gx in range(-1, COLS + 1):
                x0, x1 = gx * CELL_3D, (gx + 1) * CELL_3D
                g_tris.append([[x0, 0.0, z0], [x0, 0.0, z1], [x1, 0.0, z1]])
                g_uvs.append([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
                g_tris.append([[x0, 0.0, z0], [x1, 0.0, z1], [x1, 0.0, z0]])
                g_uvs.append([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]])
        g_tris_arr = np.array(g_tris, dtype=np.float32)
        g_cols_arr = np.repeat(np.array([[56.0, 125.0, 62.0]], dtype=np.float32), len(g_tris_arr), axis=0)
        g_uvs_arr = np.array(g_uvs, dtype=np.float32)
        g_tids_arr = np.ones(len(g_tris_arr), dtype=np.int32)
        tris_list.append(g_tris_arr)
        cols_list.append(g_cols_arr)
        uv_list.append(g_uvs_arr)
        tex_id_list.append(g_tids_arr)

        wall_h = 1.25
        wall_w = WALL_THICKNESS * SCALE_2D_TO_3D

        # 1) 石砖墙体 (tex_id = 2)
        for y in range(ROWS + 1):
            for x in range(COLS):
                has_wall = self.maze[y][x]["walls"]["N"] if y < ROWS else self.maze[ROWS - 1][x]["walls"]["S"]
                if has_wall:
                    cx = (x + 0.5) * CELL_3D
                    cz = y * CELL_3D
                    bt, bc, buv, btid = build_textured_wall_box(cx, wall_h * 0.5, cz, CELL_3D + wall_w, wall_h, wall_w)
                    tris_list.append(bt); cols_list.append(bc); uv_list.append(buv); tex_id_list.append(btid)

        for x in range(COLS + 1):
            for y in range(ROWS):
                has_wall = self.maze[y][x]["walls"]["W"] if x < COLS else self.maze[y][COLS - 1]["walls"]["E"]
                if has_wall:
                    cx = x * CELL_3D
                    cz = (y + 0.5) * CELL_3D
                    bt, bc, buv, btid = build_textured_wall_box(cx, wall_h * 0.5, cz, wall_w, wall_h, CELL_3D + wall_w)
                    tris_list.append(bt); cols_list.append(bc); uv_list.append(buv); tex_id_list.append(btid)

        self.static_tris = np.concatenate(tris_list, axis=0)
        self.static_base_cols = np.concatenate(cols_list, axis=0)
        self.static_uvs = np.concatenate(uv_list, axis=0)
        self.static_tex_ids = np.concatenate(tex_id_list, axis=0)

        self.static_centers = self.static_tris.mean(axis=1)
        e1 = self.static_tris[:, 1] - self.static_tris[:, 0]
        e2 = self.static_tris[:, 2] - self.static_tris[:, 0]
        norms = np.cross(e1, e2)
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        self.static_norms = norms / np.maximum(lens, 1e-7)

    def reset_ball(self):
        self.position = cell_center_2d(START_CELL)
        self.worm_yaw = math.pi * 0.5
        self.jump_timer = 0.0
        self.jump_cooldown = 0.0
        self.spark_timer = 0.0
        self.is_dashing = False

    def start_jump(self):
        if self.jump_timer <= 0.0 and self.jump_cooldown <= 0.0:
            self.jump_timer = JUMP_DURATION
            self.jump_cooldown = JUMP_COOLDOWN

    def generate_water_holes(self):
        self.water_holes = []
        self.water_hole_cells = set()
        avail = [(x, y) for y in range(ROWS) for x in range(COLS) if (x, y) not in (START_CELL, FINISH_CELL)]
        random.shuffle(avail)
        for c in avail[:WATER_HOLE_COUNT]:
            self.water_hole_cells.add(c)
            self.water_holes.append({"pos": cell_center_2d(c), "phase": random.uniform(0, 2 * math.pi)})

    def generate_medals(self):
        self.medals = []
        avail = [
            (x, y) for y in range(ROWS) for x in range(COLS)
            if (x, y) not in (START_CELL, FINISH_CELL) and (x, y) not in self.water_hole_cells
        ]
        random.shuffle(avail)
        rewards = [("silver", SILVER_VALUE), ("silver", SILVER_VALUE), ("silver", SILVER_VALUE), ("gold", GOLD_VALUE)]
        for c, (mtype, val) in zip(avail, rewards):
            self.medals.append({"pos": cell_center_2d(c), "type": mtype, "value": val, "collected": False})

    def get_open_neighbors(self, cell):
        x, y = cell
        res = []
        for d, (dx, dy, _) in DIRECTIONS.items():
            if not self.maze[y][x]["walls"][d]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < COLS and 0 <= ny < ROWS:
                    res.append((nx, ny))
        return res

    def generate_enemies(self):
        self.enemies = []
        count = min(2 + self.level, 8)
        avail = [
            (x, y) for y in range(ROWS) for x in range(COLS)
            if (x, y) not in (START_CELL, FINISH_CELL) and (x, y) not in self.water_hole_cells
        ]
        random.shuffle(avail)
        for c in avail[:count]:
            nb = self.get_open_neighbors(c)
            if nb:
                self.enemies.append({
                    "cell": c,
                    "target": random.choice(nb),
                    "previous": c,
                    "pos": cell_center_2d(c),
                    "speed": ENEMY_SPEED + random.uniform(-10, 20),
                })

    def generate_level(self):
        self.reset_ball()
        self.collected_medals = 0
        self.particles.clear()
        self.stamina = 1.0
        self.generate_maze()
        self.build_walls_and_static_mesh()
        self.generate_water_holes()
        self.generate_medals()
        self.generate_enemies()
        self.start_time = time.time()

    def circle_hits_wall(self, pos):
        px, py = float(pos[0]), float(pos[1])
        if px < BALL_RADIUS or px > COLS * CELL - BALL_RADIUS:
            return True
        if py < BALL_RADIUS or py > ROWS * CELL - BALL_RADIUS:
            return True

        r2 = BALL_RADIUS * BALL_RADIUS
        for w in self.wall_rects:
            cx = max(w.left, min(px, w.right))
            cy = max(w.top, min(py, w.bottom))
            dx, dy = px - cx, py - cy
            if dx * dx + dy * dy < r2:
                return True
        return False

    def move_player(self, velocity_vec, dt, speed_mult=1.0):
        movement = velocity_vec * (BALL_SPEED * speed_mult) * dt
        steps = max(1, math.ceil(max(abs(movement[0]), abs(movement[1])) / 4.0))
        sx, sy = movement[0] / steps, movement[1] / steps
        for _ in range(steps):
            nx = np.array([self.position[0] + sx, self.position[1]], dtype=np.float32)
            if not self.circle_hits_wall(nx):
                self.position[0] = nx[0]
            ny = np.array([self.position[0], self.position[1] + sy], dtype=np.float32)
            if not self.circle_hits_wall(ny):
                self.position[1] = ny[1]

    def add_particle(self, p):
        self.particles.append(p)
        if len(self.particles) > MAX_PARTICLES:
            del self.particles[:len(self.particles) - MAX_PARTICLES]

    def spawn_spark_3d(self, dash_boost=False):
        p3 = pos2d_to_3d(self.position, y=0.22 + self.get_jump_height())
        ang = random.uniform(0, 2 * math.pi)
        spd = random.uniform(1.0, 3.0 if dash_boost else 2.2)
        vel = np.array([math.cos(ang) * spd, random.uniform(0.8, 2.2), math.sin(ang) * spd], dtype=np.float32)
        col = (80, 235, 255) if dash_boost else (255, 185, 35)
        self.add_particle({
            "pos": p3,
            "vel": vel,
            "life": random.uniform(0.25, 0.45),
            "size": 0.10 if dash_boost else 0.08,
            "color": col,
            "gravity": 2.5,
        })

    def spawn_firework_at_3d(self, world_pos3d):
        base_col = random.choice(FIREWORK_COLORS)
        for _ in range(36):
            ang = random.uniform(0, 2 * math.pi)
            elev = random.uniform(-0.35, 1.25)
            spd = random.uniform(2.8, 8.8)
            vel = np.array([math.cos(ang) * spd, elev * spd, math.sin(ang) * spd], dtype=np.float32)
            self.add_particle({
                "pos": world_pos3d.copy(),
                "vel": vel,
                "life": random.uniform(0.65, 1.15),
                "size": random.uniform(0.11, 0.18),
                "color": base_col,
                "gravity": 8.5,
            })

    def update(self, keys, dt, t_sec=0.0, camera=None):
        if self.toast_timer > 0.0:
            self.toast_timer = max(0.0, self.toast_timer - dt)

        if self.jump_timer > 0.0:
            self.jump_timer = max(0.0, self.jump_timer - dt)
        if self.jump_cooldown > 0.0:
            self.jump_cooldown = max(0.0, self.jump_cooldown - dt)

        want_dash = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
        is_moving = False
        camera_preset = camera.preset if camera is not None else 1

        if want_dash and self.stamina > 0.04:
            self.is_dashing = True
        else:
            self.is_dashing = False

        speed_mult = DASH_MULTIPLIER if self.is_dashing else 1.0

        if camera_preset == 3:
            turn = 0.0
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                turn += 1.0
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                turn -= 1.0
            if turn != 0.0:
                self.worm_yaw = (self.worm_yaw + turn * TURN_SPEED_CAM3 * dt) % (2 * math.pi)
                self.walk_phase += dt * 10.0

            throttle = 0.0
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                throttle += 1.0
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                throttle -= 0.75
            if throttle != 0.0:
                fwd_dir = np.array([math.sin(self.worm_yaw), math.cos(self.worm_yaw)], dtype=np.float32)
                self.move_player(fwd_dir * throttle, dt, speed_mult=speed_mult)
                self.walk_phase += dt * (19.0 if self.is_dashing else 14.0)
                is_moving = True
        else:
            fwd_input = 0.0
            right_input = 0.0
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                fwd_input += 1.0
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                fwd_input -= 1.0
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                right_input += 1.0
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                right_input -= 1.0

            if fwd_input != 0.0 or right_input != 0.0:
                if camera is not None:
                    cam_fwd, cam_right = camera.get_ground_basis_2d()
                else:
                    cam_fwd = np.array([0.0, -1.0], dtype=np.float32)
                    cam_right = np.array([1.0, 0.0], dtype=np.float32)

                direction = cam_fwd * fwd_input + cam_right * right_input
                norm = float(np.linalg.norm(direction))
                if norm > 0.0:
                    direction /= norm
                    self.move_player(direction, dt, speed_mult=speed_mult)
                    self.walk_phase += dt * (19.0 if self.is_dashing else 14.0)
                    target_yaw = math.atan2(float(direction[0]), float(direction[1]))
                    diff = (target_yaw - self.worm_yaw + math.pi) % (2 * math.pi) - math.pi
                    self.worm_yaw += diff * min(1.0, dt * 14.0)
                    is_moving = True

        if is_moving and self.is_dashing:
            self.stamina = max(0.0, self.stamina - 0.55 * dt)
            if self.stamina <= 0.01:
                self.is_dashing = False
        else:
            self.is_dashing = False
            self.stamina = min(1.0, self.stamina + 0.28 * dt)

        if is_moving:
            self.spark_timer += dt
            interval = SPARK_INTERVAL * 0.65 if self.is_dashing else SPARK_INTERVAL
            if self.spark_timer >= interval:
                self.spawn_spark_3d(dash_boost=self.is_dashing)
                self.spark_timer = 0.0
        else:
            self.spark_timer = 0.0

        jump_y = self.get_jump_height()

        if jump_y < 0.25:
            for hole in self.water_holes:
                if np.linalg.norm(self.position - hole["pos"]) < BALL_RADIUS + WATER_HOLE_RADIUS:
                    self.reset_ball()
                    self.set_toast("Fell into water! Back to START.")
                    return

        for enemy in self.enemies:
            cur = enemy["pos"]
            tgt = cell_center_2d(enemy["target"])
            d = tgt - cur
            dist = float(np.linalg.norm(d))
            if dist <= 2.0:
                enemy["pos"] = tgt.copy()
                enemy["previous"] = enemy["cell"]
                enemy["cell"] = enemy["target"]
                nb = self.get_open_neighbors(enemy["cell"])
                if nb:
                    alt = [n for n in nb if n != enemy["previous"]]
                    enemy["target"] = random.choice(alt if alt else nb)
            else:
                d /= dist
                step = enemy["speed"] * dt
                enemy["pos"] = tgt.copy() if step >= dist else cur + d * step

            if (jump_y + 0.52) > 0.35 and jump_y < 0.90:
                if np.linalg.norm(self.position - enemy["pos"]) < BALL_RADIUS + ENEMY_RADIUS:
                    self.reset_ball()
                    self.set_toast("Caught by a bird! Back to START.")
                    return

        worm_center_3d = pos2d_to_3d(self.position, y=jump_y + 0.26)
        for medal in self.medals:
            if not medal["collected"]:
                ax, _, az = pos2d_to_3d(medal["pos"])
                bob_y = 0.48 + math.sin(t_sec * 3.5 + ax) * 0.08
                apple_center_3d = np.array([ax, bob_y, az], dtype=np.float32)
                if float(np.linalg.norm(worm_center_3d - apple_center_3d)) < 1.05:
                    medal["collected"] = True
                    self.score += medal["value"]
                    self.collected_medals += 1
                    self.stamina = 1.0
                    if self.collected_medals == TOTAL_MEDALS:
                        self.set_toast("All 4 apples collected! Exit flag UNLOCKED!", 2.5)
                    else:
                        self.set_toast(f"Apple collected! Stamina FULL ({self.collected_medals}/{TOTAL_MEDALS})", 1.4)

        if np.linalg.norm(self.position - cell_center_2d(FINISH_CELL)) < 22.0:
            if self.collected_medals == TOTAL_MEDALS:
                self.level += 1
                self.generate_level()
                self.set_toast(f"Level {self.level}!")
            else:
                self.set_toast(
                    f"Exit locked! Collect all 4 apples first ({self.collected_medals}/{TOTAL_MEDALS}).",
                    0.6
                )

        alive = []
        for p in self.particles:
            p["pos"] += p["vel"] * dt
            p["vel"][1] -= p["gravity"] * dt
            p["life"] -= dt
            if p["life"] > 0.0:
                alive.append(p)
        self.particles = alive


# =========================================================
# 6. 全图 / 局部网格构建与 Numba JIT 光栅化管线
# =========================================================
def _in_cull_range(wx, wz, cull_cx, cull_cz, cull_r2):
    if cull_r2 is None:
        return True
    dx = wx - cull_cx
    dz = wz - cull_cz
    return (dx * dx + dz * dz) <= cull_r2


def build_dynamic_mesh(game, t_sec, cull_cx, cull_cz, cull_radius):
    t_list = []
    c_list = []
    cull_r2 = None if cull_radius is None else (cull_radius + 1.0) ** 2

    for hole in game.water_holes:
        hx, _, hz = pos2d_to_3d(hole["pos"])
        if not _in_cull_range(hx, hz, cull_cx, cull_cz, cull_r2):
            continue
        ripple = math.sin(t_sec * 3.0 + hole["phase"]) * 0.05
        for y_off, rx, rz, col in [
            (0.014, 0.62, 0.45, WATER_DARK),
            (0.026, 0.44 + ripple, 0.32 + ripple, WATER_BLUE),
        ]:
            gt, gc = build_ground_disc(hx, y_off, hz, rx, rz, col, segments=6)
            t_list.append(gt); c_list.append(gc)
        bt, bc = build_box(hx - 0.10, 0.036, hz - 0.06, 0.22, 0.015, 0.09, WATER_HIGHLIGHT)
        t_list.append(bt); c_list.append(bc)

    wave = math.sin(t_sec * 5.0) * 0.12
    start_x, _, start_z = pos2d_to_3d(cell_center_2d(START_CELL))
    start_x -= 0.75
    if _in_cull_range(start_x, start_z, cull_cx, cull_cz, cull_r2):
        bt, bc = build_box(start_x, 0.85, start_z, 0.1, 1.7, 0.1, (90, 65, 35))
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(start_x, 1.75, start_z, 0.18, 0.18, 0.18, GOLD)
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(start_x + 0.36, 1.42, start_z + wave, 0.68, 0.44, 0.06, START_GREEN)
        t_list.append(bt); c_list.append(bc)

    fin_x, _, fin_z = pos2d_to_3d(cell_center_2d(FINISH_CELL))
    fin_x += 0.75
    if _in_cull_range(fin_x, fin_z, cull_cx, cull_cz, cull_r2):
        unlocked = (game.collected_medals == TOTAL_MEDALS)
        beacon_col = START_GREEN if unlocked else (235, 55, 55)
        bt, bc = build_box(fin_x, 0.85, fin_z, 0.1, 1.7, 0.1, (90, 65, 35))
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(fin_x, 1.78, fin_z, 0.22, 0.22, 0.22, beacon_col)
        t_list.append(bt); c_list.append(bc)
        for r_i in range(2):
            for c_i in range(3):
                fcol = CHECKER_WHITE if (r_i + c_i) % 2 == 0 else CHECKER_BLACK
                bt, bc = build_box(
                    fin_x - 0.16 - c_i * 0.24, 1.5 - r_i * 0.22, fin_z + wave,
                    0.24, 0.22, 0.06, fcol
                )
                t_list.append(bt); c_list.append(bc)

    for medal in game.medals:
        if medal["collected"]:
            continue
        ax, _, az = pos2d_to_3d(medal["pos"])
        if not _in_cull_range(ax, az, cull_cx, cull_cz, cull_r2):
            continue
        bob = 0.48 + math.sin(t_sec * 3.5 + ax) * 0.08
        if medal["type"] == "silver":
            acol, top_hl = (235, 42, 46), (255, 118, 118)
        else:
            acol, top_hl = (255, 195, 25), (255, 245, 120)
        bt, bc = build_box(ax, bob, az, 0.62, 0.56, 0.62, acol, top_color=top_hl, yaw=t_sec * 1.8)
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(ax, bob + 0.36, az, 0.1, 0.22, 0.1, (90, 55, 25))
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(ax + 0.15, bob + 0.40, az, 0.26, 0.08, 0.14, (55, 175, 58))
        t_list.append(bt); c_list.append(bc)

    for enemy in game.enemies:
        ex, _, ez = pos2d_to_3d(enemy["pos"])
        if not _in_cull_range(ex, ez, cull_cx, cull_cz, cull_r2):
            continue
        wing_y = math.sin(t_sec * 11.0 + ex) * 0.15
        bt, bc = build_box(ex, 0.62, ez, 0.52, 0.36, 0.54, BIRD_BODY)
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(ex - 0.44, 0.68 + wing_y, ez, 0.44, 0.08, 0.28, BIRD_WING)
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(ex + 0.44, 0.68 + wing_y, ez, 0.44, 0.08, 0.28, BIRD_WING)
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(ex, 0.62, ez + 0.36, 0.18, 0.14, 0.25, BIRD_BEAK)
        t_list.append(bt); c_list.append(bc)

    jump_y = game.get_jump_height()

    px, _, pz = pos2d_to_3d(game.position)
    sh_r = max(0.22, 0.52 - jump_y * 0.12)
    gt, gc = build_ground_disc(px, 0.038, pz, sh_r, sh_r, (15, 45, 20), segments=6)
    t_list.append(gt); c_list.append(gc)

    fwd_x, fwd_z = math.sin(game.worm_yaw), math.cos(game.worm_yaw)
    right_x, right_z = math.cos(game.worm_yaw), -math.sin(game.worm_yaw)

    offsets = [-0.62, -0.40, -0.18, 0.05]
    radii = [0.34, 0.38, 0.42, 0.52]
    for idx, (off, seg_size, base_col) in enumerate(zip(offsets, radii, WORM_SEG_COLORS)):
        col = (65, 225, 235) if game.is_dashing else base_col
        wiggle = math.sin(game.walk_phase - idx * 1.1) * 0.07
        seg_x = px + fwd_x * off + right_x * wiggle
        seg_z = pz + fwd_z * off + right_z * wiggle
        bt, bc = build_box(
            seg_x, jump_y + seg_size * 0.5, seg_z,
            seg_size, seg_size, seg_size, col, yaw=game.worm_yaw
        )
        t_list.append(bt); c_list.append(bc)

    head_x = px + fwd_x * 0.05
    head_z = pz + fwd_z * 0.05
    for side in (-0.15, 0.15):
        eye_x = head_x + fwd_x * 0.25 + right_x * side
        eye_z = head_z + fwd_z * 0.25 + right_z * side
        bt, bc = build_box(eye_x, jump_y + 0.36, eye_z, 0.14, 0.14, 0.10, WHITE, yaw=game.worm_yaw)
        t_list.append(bt); c_list.append(bc)
        bt, bc = build_box(
            eye_x + fwd_x * 0.03, jump_y + 0.36, eye_z + fwd_z * 0.03,
            0.07, 0.07, 0.07, BLACK, yaw=game.worm_yaw
        )
        t_list.append(bt); c_list.append(bc)

    for p in game.particles:
        sz = p["size"]
        bt, bc = build_box(p["pos"][0], p["pos"][1], p["pos"][2], sz, sz, sz, p["color"])
        t_list.append(bt); c_list.append(bc)

    dyn_tris = np.concatenate(t_list, axis=0)
    dyn_cols = np.concatenate(c_list, axis=0)

    e1 = dyn_tris[:, 1] - dyn_tris[:, 0]
    e2 = dyn_tris[:, 2] - dyn_tris[:, 0]
    norms = np.cross(e1, e2)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    dyn_norms = norms / np.maximum(lens, 1e-7)
    return dyn_tris, dyn_cols, dyn_norms


if HAS_NUMBA:
    @njit(fastmath=True)
    def _numba_rasterize_kernel(
        color_buf, zbuf, order, pts_2d, cam_z, uvs, tex_ids,
        base_cols_u8, shade_bins, norm_cols, grass_lit_2d, stone_lut_2d,
        x0_all, x1_all, y0_all, y1_all, inv_areas, tri_min_z_all,
        is_ortho, bilinear, fog_enabled, debug_mode
    ):
        for k in range(len(order)):
            i = order[k]
            x0 = x0_all[i]
            x1 = x1_all[i]
            y0 = y0_all[i]
            y1 = y1_all[i]

            min_z = tri_min_z_all[i]
            max_buf_z = 0.0
            for yy in range(y0, y1 + 1):
                for xx in range(x0, x1 + 1):
                    zb = zbuf[yy, xx]
                    if zb > max_buf_z:
                        max_buf_z = zb
            if min_z >= max_buf_z:
                continue

            ax = pts_2d[i, 0, 0]
            ay = pts_2d[i, 0, 1]
            bx = pts_2d[i, 1, 0]
            by = pts_2d[i, 1, 1]
            cx = pts_2d[i, 2, 0]
            cy = pts_2d[i, 2, 1]
            inv_area = inv_areas[i]

            e0x = (cy - by) * inv_area
            e0y = (cx - bx) * inv_area
            e1x = (ay - cy) * inv_area
            e1y = (ax - cx) * inv_area

            cza = cam_z[i, 0]
            czb = cam_z[i, 1]
            czc = cam_z[i, 2]
            iza = 1.0 / (-cza) if not is_ortho else 1.0
            izb = 1.0 / (-czb) if not is_ortho else 1.0
            izc = 1.0 / (-czc) if not is_ortho else 1.0

            tid = tex_ids[i]
            sbin = shade_bins[i]

            u0 = uvs[i, 0, 0]
            v0 = uvs[i, 0, 1]
            u1 = uvs[i, 1, 0]
            v1 = uvs[i, 1, 1]
            u2 = uvs[i, 2, 0]
            v2 = uvs[i, 2, 1]
            uz0 = u0 * iza
            uz1 = u1 * izb
            uz2 = u2 * izc
            vz0 = v0 * iza
            vz1 = v1 * izb
            vz2 = v2 * izc

            r_base = base_cols_u8[i, 0]
            g_base = base_cols_u8[i, 1]
            b_base = base_cols_u8[i, 2]

            r_norm = norm_cols[i, 0]
            g_norm = norm_cols[i, 1]
            b_norm = norm_cols[i, 2]

            for yy in range(y0, y1 + 1):
                py = yy + 0.5
                wa_row = -(py - by) * e0y
                wb_row = -(py - cy) * e1y
                for xx in range(x0, x1 + 1):
                    px = xx + 0.5
                    wa = wa_row + (px - bx) * e0x
                    wb = wb_row + (px - cx) * e1x
                    wc = 1.0 - wa - wb
                    if wa < -1e-4 or wb < -1e-4 or wc < -1e-4:
                        continue

                    if is_ortho:
                        z_pix = -(czc + wa * (cza - czc) + wb * (czb - czc))
                    else:
                        inv_z = izc + wa * (iza - izc) + wb * (izb - izc)
                        z_pix = 1.0 / (inv_z if inv_z > 1e-6 else 1e-6)

                    if z_pix >= zbuf[yy, xx]:
                        continue
                    zbuf[yy, xx] = z_pix

                    if debug_mode == 3:
                        d_norm = 1.0 - (z_pix - 0.3) / 34.0
                        if d_norm < 0.06:
                            d_norm = 0.06
                        elif d_norm > 1.0:
                            d_norm = 1.0
                        g_val = np.uint8(d_norm * 255.0)
                        color_buf[yy, xx, 0] = g_val
                        color_buf[yy, xx, 1] = g_val
                        color_buf[yy, xx, 2] = g_val
                        continue

                    if debug_mode == 2:
                        color_buf[yy, xx, 0] = r_norm
                        color_buf[yy, xx, 1] = g_norm
                        color_buf[yy, xx, 2] = b_norm
                        continue

                    if tid == 0:
                        r_out = r_base
                        g_out = g_base
                        b_out = b_base
                    else:
                        if is_ortho:
                            u = u2 + wa * (u0 - u2) + wb * (u1 - u2)
                            v = v2 + wa * (v0 - v2) + wb * (v1 - v2)
                        else:
                            u = (uz2 + wa * (uz0 - uz2) + wb * (uz1 - uz2)) * z_pix
                            v = (vz2 + wa * (vz0 - vz2) + wb * (vz1 - vz2)) * z_pix

                        if not bilinear:
                            tx = int(u * 128.0 + 4096.0) & 127
                            ty = int(v * 128.0 + 4096.0) & 127
                            if tid == 1:
                                r_out = grass_lit_2d[ty, tx, 0]
                                g_out = grass_lit_2d[ty, tx, 1]
                                b_out = grass_lit_2d[ty, tx, 2]
                            else:
                                r_out = stone_lut_2d[sbin, ty, tx, 0]
                                g_out = stone_lut_2d[sbin, ty, tx, 1]
                                b_out = stone_lut_2d[sbin, ty, tx, 2]
                        else:
                            fx = u * 128.0 + 4095.5
                            fy = v * 128.0 + 4095.5
                            ix0 = int(fx)
                            iy0 = int(fy)
                            wx = fx - ix0
                            wy = fy - iy0
                            x0m = ix0 & 127
                            y0m = iy0 & 127
                            x1m = (ix0 + 1) & 127
                            y1m = (iy0 + 1) & 127

                            if tid == 1:
                                c00_r = float(grass_lit_2d[y0m, x0m, 0])
                                c10_r = float(grass_lit_2d[y0m, x1m, 0])
                                c01_r = float(grass_lit_2d[y1m, x0m, 0])
                                c11_r = float(grass_lit_2d[y1m, x1m, 0])
                                c00_g = float(grass_lit_2d[y0m, x0m, 1])
                                c10_g = float(grass_lit_2d[y0m, x1m, 1])
                                c01_g = float(grass_lit_2d[y1m, x0m, 1])
                                c11_g = float(grass_lit_2d[y1m, x1m, 1])
                                c00_b = float(grass_lit_2d[y0m, x0m, 2])
                                c10_b = float(grass_lit_2d[y0m, x1m, 2])
                                c01_b = float(grass_lit_2d[y1m, x0m, 2])
                                c11_b = float(grass_lit_2d[y1m, x1m, 2])
                            else:
                                c00_r = float(stone_lut_2d[sbin, y0m, x0m, 0])
                                c10_r = float(stone_lut_2d[sbin, y0m, x1m, 0])
                                c01_r = float(stone_lut_2d[sbin, y1m, x0m, 0])
                                c11_r = float(stone_lut_2d[sbin, y1m, x1m, 0])
                                c00_g = float(stone_lut_2d[sbin, y0m, x0m, 1])
                                c10_g = float(stone_lut_2d[sbin, y0m, x1m, 1])
                                c01_g = float(stone_lut_2d[sbin, y1m, x0m, 1])
                                c11_g = float(stone_lut_2d[sbin, y1m, x1m, 1])
                                c00_b = float(stone_lut_2d[sbin, y0m, x0m, 2])
                                c10_b = float(stone_lut_2d[sbin, y0m, x1m, 2])
                                c01_b = float(stone_lut_2d[sbin, y1m, x0m, 2])
                                c11_b = float(stone_lut_2d[sbin, y1m, x1m, 2])

                            r_out = np.uint8((c00_r + (c10_r - c00_r) * wx) * (1.0 - wy) + (c01_r + (c11_r - c01_r) * wx) * wy)
                            g_out = np.uint8((c00_g + (c10_g - c00_g) * wx) * (1.0 - wy) + (c01_g + (c11_g - c01_g) * wx) * wy)
                            b_out = np.uint8((c00_b + (c10_b - c00_b) * wx) * (1.0 - wy) + (c01_b + (c11_b - c01_b) * wx) * wy)

                    if fog_enabled:
                        ft = (z_pix - 14.0) / 25.0
                        if ft < 0.0:
                            ft = 0.0
                        elif ft > 1.0:
                            ft = 1.0
                        inv_ft = 1.0 - ft
                        r_out = np.uint8(r_out * inv_ft + 175.0 * ft)
                        g_out = np.uint8(g_out * inv_ft + 210.0 * ft)
                        b_out = np.uint8(b_out * inv_ft + 195.0 * ft)

                    color_buf[yy, xx, 0] = r_out
                    color_buf[yy, xx, 1] = g_out
                    color_buf[yy, xx, 2] = b_out


def rasterize_zbuffer_pipeline(
    color_buf, zbuf, pts_2d, cam_z, uvs, tex_ids, base_cols_u8, shade_bins,
    norm_cols, is_ortho, bilinear, fog_enabled, debug_mode
):
    """自适应双后端 Z-Buffer 光栅化器 (支持 Numba JIT 与高速纯 NumPy)"""
    bh, bw, _ = color_buf.shape

    ax_all = pts_2d[:, 0, 0]
    ay_all = pts_2d[:, 0, 1]
    bx_all = pts_2d[:, 1, 0]
    by_all = pts_2d[:, 1, 1]
    cx_all = pts_2d[:, 2, 0]
    cy_all = pts_2d[:, 2, 1]

    areas = (cx_all - ax_all) * (by_all - ay_all) - (cy_all - ay_all) * (bx_all - ax_all)
    x0_all = np.maximum(0, np.floor(np.minimum(np.minimum(ax_all, bx_all), cx_all)).astype(np.int32))
    x1_all = np.minimum(bw - 1, np.ceil(np.maximum(np.maximum(ax_all, bx_all), cx_all)).astype(np.int32))
    y0_all = np.maximum(0, np.floor(np.minimum(np.minimum(ay_all, by_all), cy_all)).astype(np.int32))
    y1_all = np.minimum(bh - 1, np.ceil(np.maximum(np.maximum(ay_all, by_all), cy_all)).astype(np.int32))

    valid = (np.abs(areas) >= 0.45) & (x1_all >= x0_all) & (y1_all >= y0_all)
    if not np.any(valid):
        return

    valid_idx = np.nonzero(valid)[0].astype(np.int32)
    order = valid_idx[np.argsort(-cam_z[valid_idx].mean(axis=1))]
    inv_areas = (1.0 / np.where(np.abs(areas) > 1e-6, areas, 1.0)).astype(np.float32)
    tri_min_z_all = (-cam_z.max(axis=1)).astype(np.float32)

    if HAS_NUMBA:
        _numba_rasterize_kernel(
            color_buf, zbuf, order, pts_2d, cam_z, uvs, tex_ids,
            base_cols_u8, shade_bins, norm_cols, GRASS_LIT_2D, STONE_LUT_2D,
            x0_all, x1_all, y0_all, y1_all, inv_areas, tri_min_z_all,
            bool(is_ortho), bool(bilinear), bool(fog_enabled), int(debug_mode)
        )
        return

    zbuf_flat = zbuf.ravel()
    color_flat = color_buf.reshape(-1, 3)

    xs_full = np.arange(bw, dtype=np.float32) + 0.5
    ys_full = np.arange(bh, dtype=np.float32) + 0.5

    for i in order:
        x0 = int(x0_all[i])
        x1 = int(x1_all[i])
        y0 = int(y0_all[i])
        y1 = int(y1_all[i])

        if tri_min_z_all[i] >= float(zbuf[y0:y1 + 1, x0:x1 + 1].max()):
            continue

        ax, ay = float(ax_all[i]), float(ay_all[i])
        bx, by = float(bx_all[i]), float(by_all[i])
        cx, cy = float(cx_all[i]), float(cy_all[i])
        inv_area = float(inv_areas[i])

        xs = xs_full[x0:x1 + 1]
        ys = ys_full[y0:y1 + 1]

        wa = ((xs - bx) * ((cy - by) * inv_area))[None, :] - ((ys - by) * ((cx - bx) * inv_area))[:, None]
        wb = ((xs - cx) * ((ay - cy) * inv_area))[None, :] - ((ys - cy) * ((ax - cx) * inv_area))[:, None]
        wc = 1.0 - wa - wb

        mask = (wa >= -1e-4) & (wb >= -1e-4) & (wc >= -1e-4)
        if not np.any(mask):
            continue

        yy, xx = np.nonzero(mask)
        wa_m = wa[yy, xx]
        wb_m = wb[yy, xx]

        if is_ortho:
            cza = float(cam_z[i, 0])
            czb = float(cam_z[i, 1])
            czc = float(cam_z[i, 2])
            z_pix = -(czc + wa_m * (cza - czc) + wb_m * (czb - czc))
        else:
            iza = 1.0 / (-float(cam_z[i, 0]))
            izb = 1.0 / (-float(cam_z[i, 1]))
            izc = 1.0 / (-float(cam_z[i, 2]))
            inv_z = izc + wa_m * (iza - izc) + wb_m * (izb - izc)
            z_pix = 1.0 / np.maximum(inv_z, 1e-6)

        flat_idx = (yy + y0) * bw + (xx + x0)
        keep = z_pix < zbuf_flat[flat_idx]
        if not np.any(keep):
            continue

        win_idx = flat_idx[keep]
        z_vis = z_pix[keep]
        zbuf_flat[win_idx] = z_vis

        if debug_mode == 3:
            d_norm = np.clip(1.0 - (z_vis - NEAR_PLANE) / 34.0, 0.06, 1.0)
            g = (d_norm * 255.0).astype(np.uint8)
            color_flat[win_idx] = np.stack([g, g, g], axis=-1)
            continue

        if debug_mode == 2:
            color_flat[win_idx] = norm_cols[i]
            continue

        tid = tex_ids[i]
        if tid == 0:
            if not fog_enabled:
                color_flat[win_idx] = base_cols_u8[i]
            else:
                ft = np.clip((z_vis - 14.0) / 25.0, 0.0, 1.0)[:, None]
                rgb_u8 = np.clip(base_cols_u8[i].astype(np.float32) * (1.0 - ft) + FOG_COL * ft, 0, 255).astype(np.uint8)
                color_flat[win_idx] = rgb_u8
        else:
            wa_v = wa_m[keep]
            wb_v = wb_m[keep]
            uv = uvs[i]
            u0, v0 = float(uv[0, 0]), float(uv[0, 1])
            u1, v1 = float(uv[1, 0]), float(uv[1, 1])
            u2, v2 = float(uv[2, 0]), float(uv[2, 1])
            if is_ortho:
                u = u2 + wa_v * (u0 - u2) + wb_v * (u1 - u2)
                v = v2 + wa_v * (v0 - v2) + wb_v * (v1 - v2)
            else:
                uz0, uz1, uz2 = u0 * iza, u1 * izb, u2 * izc
                vz0, vz1, vz2 = v0 * iza, v1 * izb, v2 * izc
                u = (uz2 + wa_v * (uz0 - uz2) + wb_v * (uz1 - uz2)) * z_vis
                v = (vz2 + wa_v * (vz0 - vz2) + wb_v * (vz1 - vz2)) * z_vis

            if tid == 1:
                rgb_u8 = sample_lit_texture_uint8(GRASS_LIT_2D, GRASS_LIT_FLAT, u, v, bilinear=bilinear)
            else:
                sbin = shade_bins[i]
                rgb_u8 = sample_lit_texture_uint8(
                    STONE_LUT_2D[sbin], STONE_LUT_FLAT[sbin], u, v, bilinear=bilinear
                )
            if fog_enabled:
                ft = np.clip((z_vis - 14.0) / 25.0, 0.0, 1.0)[:, None]
                rgb_u8 = np.clip(rgb_u8.astype(np.float32) * (1.0 - ft) + FOG_COL * ft, 0, 255).astype(np.uint8)
            color_flat[win_idx] = rgb_u8


class SoftwareRendererBuffers:
    """复用内存缓冲区，避免每帧重复分配 NumPy 数组"""
    def __init__(self):
        self.size = (0, 0)
        self.color_buf = None
        self.zbuf = None

    def get_buffers(self, w, h):
        if self.size != (w, h):
            self.size = (w, h)
            self.color_buf = np.empty((h, w, 3), dtype=np.uint8)
            self.zbuf = np.empty((h, w), dtype=np.float32)
        return self.color_buf, self.zbuf


RENDER_BUFFERS = SoftwareRendererBuffers()


def render_3d_scene(
    rw, rh, game, camera, fog_enabled, bilinear_enabled,
    wall_detail_enabled, debug_mode, t_sec, cull_mode="FULL"
):
    t_start = time.perf_counter()

    cull_cx, cull_cz, cull_radius = camera.get_cull_params(cull_mode)

    if cull_radius is None:
        s_tris = game.static_tris
        s_cols = game.static_base_cols
        s_norms = game.static_norms
        s_centers = game.static_centers
        s_uvs = game.static_uvs
        s_tids = game.static_tex_ids
    else:
        dx = game.static_centers[:, 0] - cull_cx
        dz = game.static_centers[:, 2] - cull_cz
        in_range = (dx * dx + dz * dz) <= ((cull_radius + 1.2) ** 2)
        s_tris = game.static_tris[in_range]
        s_cols = game.static_base_cols[in_range]
        s_norms = game.static_norms[in_range]
        s_centers = game.static_centers[in_range]
        s_uvs = game.static_uvs[in_range]
        s_tids = game.static_tex_ids[in_range]

    dyn_tris, dyn_cols, dyn_norms = build_dynamic_mesh(game, t_sec, cull_cx, cull_cz, cull_radius)
    dyn_centers = dyn_tris.mean(axis=1)
    n_dyn = len(dyn_tris)
    dyn_uvs = np.zeros((n_dyn, 3, 2), dtype=np.float32)
    dyn_tex_ids = np.zeros(n_dyn, dtype=np.int32)

    all_tris = np.concatenate([s_tris, dyn_tris], axis=0)
    all_base_cols = np.concatenate([s_cols, dyn_cols], axis=0)
    all_norms = np.concatenate([s_norms, dyn_norms], axis=0)
    all_centers = np.concatenate([s_centers, dyn_centers], axis=0)
    all_uvs = np.concatenate([s_uvs, dyn_uvs], axis=0)
    all_tex_ids = np.concatenate([s_tids, dyn_tex_ids], axis=0)

    if not wall_detail_enabled:
        all_tex_ids = np.where(all_tex_ids == 2, 0, all_tex_ids)

    is_ortho = (camera.projection_mode == "ORTHO")
    view = camera.get_view_matrix()

    # 背面剔除
    if is_ortho:
        view_dir = -view[2, :3]
        facing = (all_norms @ view_dir) > 0.0
    else:
        to_eye = camera.eye - all_centers
        facing = np.einsum("ij,ij->i", all_norms, to_eye) > 0.0

    vis_tris = all_tris[facing]
    vis_base_cols = all_base_cols[facing]
    vis_norms = all_norms[facing]
    vis_uvs = all_uvs[facing]
    vis_tex_ids = all_tex_ids[facing]

    cam_tris = np.einsum("ij,nkj->nki", view[:3, :3], vis_tris) + view[:3, 3]

    # 视锥体前后平面剔除
    z_vals = cam_tris[:, :, 2]
    in_frustum = (z_vals.min(axis=1) < -NEAR_PLANE) & (z_vals.max(axis=1) > -FAR_PLANE)
    cam_tris = cam_tris[in_frustum]
    vis_base_cols = vis_base_cols[in_frustum]
    vis_norms = vis_norms[in_frustum]
    vis_uvs = vis_uvs[in_frustum]
    vis_tex_ids = vis_tex_ids[in_frustum]

    ndotl = np.clip(vis_norms @ LIGHT_DIR, 0.0, 1.0)
    sun_intensity = AMBIENT_LIGHT + DIFFUSE_LIGHT * ndotl
    shade_bins = np.clip(
        np.rint((sun_intensity - SHADE_MIN) / (SHADE_MAX - SHADE_MIN) * (SHADE_BINS - 1)),
        0, SHADE_BINS - 1
    ).astype(np.int32)

    lit_base_cols_u8 = np.clip(
        vis_base_cols * (sun_intensity[:, None] * LIGHT_TINT[None, :]), 0, 255
    ).astype(np.uint8)
    norm_cols = np.clip((vis_norms + 1.0) * 127.5, 0, 255).astype(np.uint8)

    aspect = rw / max(1, rh)
    half_w, half_h = rw * 0.5, rh * 0.5

    no_clip = cam_tris[:, :, 2].max(axis=1) <= -NEAR_PLANE
    fast_tris = cam_tris[no_clip]
    fast_base_cols_u8 = lit_base_cols_u8[no_clip]
    fast_shade_bins = shade_bins[no_clip]
    fast_norm_cols = norm_cols[no_clip]
    fast_uvs = vis_uvs[no_clip]
    fast_tids = vis_tex_ids[no_clip]

    if is_ortho:
        ortho_h = camera.get_ortho_half_height()
        ortho_w = ortho_h * aspect
        sx = (fast_tris[:, :, 0] / ortho_w + 1.0) * half_w
        sy = (1.0 - fast_tris[:, :, 1] / ortho_h) * half_h
    else:
        f = 1.0 / math.tan(camera.fov * 0.5)
        inv_z = 1.0 / (-fast_tris[:, :, 2])
        sx = (fast_tris[:, :, 0] * (f / aspect) * inv_z + 1.0) * half_w
        sy = (1.0 - fast_tris[:, :, 1] * f * inv_z) * half_h

    pts_f = np.stack([sx, sy], axis=-1)

    min_x = pts_f[:, :, 0].min(axis=1)
    max_x = pts_f[:, :, 0].max(axis=1)
    min_y = pts_f[:, :, 1].min(axis=1)
    max_y = pts_f[:, :, 1].max(axis=1)
    on_screen = (max_x >= 0) & (min_x <= rw) & (max_y >= 0) & (min_y <= rh)

    pts_f = pts_f[on_screen]
    fast_cam_z = fast_tris[on_screen, :, 2]
    fast_uvs = fast_uvs[on_screen]
    fast_tids = fast_tids[on_screen]
    fast_base_cols_u8 = fast_base_cols_u8[on_screen]
    fast_shade_bins = fast_shade_bins[on_screen]
    fast_norm_cols = fast_norm_cols[on_screen]

    clip_tris = cam_tris[~no_clip]
    if len(clip_tris) > 0:
        c_uvs = vis_uvs[~no_clip]
        c_tids = vis_tex_ids[~no_clip]
        c_bcols = lit_base_cols_u8[~no_clip]
        c_sbins = shade_bins[~no_clip]
        c_ncols = norm_cols[~no_clip]

        if is_ortho:
            ortho_h = camera.get_ortho_half_height()
            ortho_w = ortho_h * aspect
        else:
            f = 1.0 / math.tan(camera.fov * 0.5)

        ex_pts, ex_cz, ex_uv, ex_tid, ex_bcol, ex_sbin, ex_nc = [], [], [], [], [], [], []
        for tri, uv_t, tid, bcol, sbin, ncol in zip(clip_tris, c_uvs, c_tids, c_bcols, c_sbins, c_ncols):
            for a, b, c, uva, uvb, uvc in clip_textured_triangle_near(
                tri[0], tri[1], tri[2], uv_t[0], uv_t[1], uv_t[2], NEAR_PLANE
            ):
                p2d = []
                for p in (a, b, c):
                    if is_ortho:
                        p2d.append([(p[0] / ortho_w + 1.0) * half_w, (1.0 - p[1] / ortho_h) * half_h])
                    else:
                        iz = 1.0 / (-p[2])
                        p2d.append([(p[0] * f / aspect * iz + 1.0) * half_w, (1.0 - p[1] * f * iz) * half_h])
                ex_pts.append(p2d)
                ex_cz.append([a[2], b[2], c[2]])
                ex_uv.append([uva, uvb, uvc])
                ex_tid.append(tid)
                ex_bcol.append(bcol)
                ex_sbin.append(sbin)
                ex_nc.append(ncol)

        if ex_pts:
            pts_f = np.concatenate([pts_f, np.array(ex_pts, dtype=np.float32)], axis=0)
            fast_cam_z = np.concatenate([fast_cam_z, np.array(ex_cz, dtype=np.float32)], axis=0)
            fast_uvs = np.concatenate([fast_uvs, np.array(ex_uv, dtype=np.float32)], axis=0)
            fast_tids = np.concatenate([fast_tids, np.array(ex_tid, dtype=np.int32)], axis=0)
            fast_base_cols_u8 = np.concatenate([fast_base_cols_u8, np.array(ex_bcol, dtype=np.uint8)], axis=0)
            fast_shade_bins = np.concatenate([fast_shade_bins, np.array(ex_sbin, dtype=np.int32)], axis=0)
            fast_norm_cols = np.concatenate([fast_norm_cols, np.array(ex_nc, dtype=np.uint8)], axis=0)

    tri_count = len(pts_f)

    if debug_mode == 1:
        wire_surf = pygame.Surface((rw, rh))
        wire_surf.fill(BLACK)
        pts_i = pts_f.astype(np.int32).tolist()
        cols_i = fast_base_cols_u8.tolist()
        for pts, col in zip(pts_i, cols_i):
            wire_col = (min(255, col[0] + 65), min(255, col[1] + 95), min(255, col[2] + 65))
            pygame.draw.polygon(wire_surf, wire_col, pts, 1)
        return wire_surf, tri_count, (time.perf_counter() - t_start) * 1000.0, cull_radius

    color_buf, zbuf = RENDER_BUFFERS.get_buffers(rw, rh)
    if debug_mode in (2, 3):
        color_buf.fill(12)
    else:
        bg_col = FOG_COL.astype(np.uint8) if fog_enabled else SKY_COL
        color_buf[:, :] = bg_col
    zbuf.fill(np.inf)

    if len(pts_f) > 0:
        rasterize_zbuffer_pipeline(
            color_buf, zbuf, pts_f, fast_cam_z, fast_uvs, fast_tids,
            fast_base_cols_u8, fast_shade_bins, fast_norm_cols,
            is_ortho, bilinear_enabled, fog_enabled, debug_mode
        )

    frame_surf = pygame.image.frombuffer(color_buf.data, (rw, rh), "RGB")
    return frame_surf, tri_count, (time.perf_counter() - t_start) * 1000.0, cull_radius


# =========================================================
# 7. 2D 迷你小地图
# =========================================================
def draw_minimap(screen, game):
    cell_px = 8
    mw, mh = COLS * cell_px, ROWS * cell_px
    ox = screen.get_width() - mw - 16
    oy = 68

    pygame.draw.rect(screen, (20, 45, 25), (ox - 4, oy - 4, mw + 8, mh + 8))
    pygame.draw.rect(screen, (90, 160, 85), (ox - 4, oy - 4, mw + 8, mh + 8), 1)
    for y in range(ROWS):
        for x in range(COLS):
            px, py = ox + x * cell_px, oy + y * cell_px
            w = game.maze[y][x]["walls"]
            if w["N"]:
                pygame.draw.line(screen, STONE_LIGHT, (px, py), (px + cell_px, py), 1)
            if w["W"]:
                pygame.draw.line(screen, STONE_LIGHT, (px, py), (px, py + cell_px), 1)

    for m in game.medals:
        if not m["collected"]:
            mx = ox + int((m["pos"][0] / CELL) * cell_px)
            my = oy + int((m["pos"][1] / CELL) * cell_px)
            pygame.draw.circle(screen, GOLD, (mx, my), 2)

    px = ox + int((game.position[0] / CELL) * cell_px)
    py = oy + int((game.position[1] / CELL) * cell_px)
    pygame.draw.circle(screen, START_GREEN, (px, py), 3)


# =========================================================
# 8. UI 界面与主循环 (防重叠自适应顶部状态栏)
# =========================================================
def draw_ui(
    screen, game, camera, fog_enabled, bilinear_enabled, wall_detail_enabled,
    debug_mode, minimap_enabled, fps_val, render_ms, tri_count,
    quality_name, render_size, cull_radius
):
    w, h = screen.get_size()

    pygame.draw.rect(screen, (20, 65, 32), (0, 0, w, 56))
    pygame.draw.line(screen, (80, 150, 75), (0, 56), (w, 56), 2)

    elapsed = time.time() - game.start_time
    mins, secs = int(elapsed // 60), int(elapsed % 60)

    # 左侧状态项按实际宽度依次排列，保证间距干净不挤占
    cur_x = 10
    left_items = [
        (f"LVL:{game.level}", WHITE),
        (f"SCORE:{game.score}", GOLD),
        (f"APPLES:{game.collected_medals}/{TOTAL_MEDALS}", (255, 130, 130)),
        (f"TIME:{mins:02}:{secs:02}", WHITE),
    ]
    for text, col in left_items:
        surf = font.render(text, True, col)
        screen.blit(surf, (cur_x, 18))
        cur_x += surf.get_width() + 14

    # 涡轮冲刺能量条 (SHIFT)
    bar_x, bar_y, bar_w, bar_h = cur_x + 2, 23, 48, 12
    pygame.draw.rect(screen, (15, 35, 20), (bar_x, bar_y, bar_w, bar_h))
    fill_w = int(bar_w * game.stamina)
    bar_col = (80, 235, 255) if game.is_dashing else (95, 225, 115)
    if fill_w > 0:
        pygame.draw.rect(screen, bar_col, (bar_x, bar_y, fill_w, bar_h))
    pygame.draw.rect(screen, WHITE, (bar_x, bar_y, bar_w, bar_h), 1)
    dash_lbl = small_font.render("DASH", True, (180, 240, 220))
    screen.blit(dash_lbl, (bar_x + (bar_w - dash_lbl.get_width()) // 2, 7))
    left_end_x = bar_x + bar_w

    # 右上角调试信息覆盖层 (防重叠自适应排布)
    rw, rh = render_size
    tex_mode = "BILIN" if bilinear_enabled else "NEAR"
    dbg_names = {0: "", 1: "|WIRE", 2: "|NORM", 3: "|ZBUF"}
    cam_str = f"CAM:({camera.eye[0]:.0f},{camera.eye[1]:.0f},{camera.eye[2]:.0f})"
    range_str = "FULL" if cull_radius is None else f"{cull_radius:.0f}m"
    jit_tag = "JIT:ON" if HAS_NUMBA else "JIT:OFF"

    part1 = f"FPS:{fps_val}({render_ms:.1f}ms) | TRIS:{tri_count} | {camera.projection_mode} | {cam_str}"
    part2 = f"MAP:{range_str} | {tex_mode} | {quality_name}({rw}x{rh}) | {jit_tag}{dbg_names[debug_mode]}"
    full_status = f"{part1} | {part2}"

    status_surf = small_font.render(full_status, True, (170, 235, 175))
    if w - status_surf.get_width() - 10 >= left_end_x + 16:
        screen.blit(status_surf, (w - status_surf.get_width() - 10, 21))
    else:
        s1 = small_font.render(part1, True, (170, 235, 175))
        s2 = small_font.render(part2, True, (170, 235, 175))
        screen.blit(s1, (w - s1.get_width() - 10, 9))
        screen.blit(s2, (w - s2.get_width() - 10, 31))

    if game.toast_timer > 0.0 and game.toast_msg:
        msg = small_font.render(game.toast_msg, True, (255, 240, 140))
    elif game.collected_medals < TOTAL_MEDALS:
        msg = small_font.render("Collect 4 apples to unlock the exit! (Wheel/-:Zoom, P:Proj, V:MapRange)", True, GOLD)
    else:
        msg = small_font.render("EXIT UNLOCKED! Reach the checkered flag to advance!", True, (100, 255, 130))
    screen.blit(msg, (w // 2 - msg.get_width() // 2, 63))

    pygame.draw.rect(screen, (20, 65, 32), (0, h - 32, w, 32))
    move_hint = "W/S:MOVE A/D:TURN" if camera.preset == 3 else "WASD:MOVE"
    inst = small_font.render(
        f"{move_hint} SPACE:JUMP SHIFT:DASH G:FIREWORK V:MAP L:WALL T:FILTER P:PROJ Q/E:ORBIT F1-F3:DBG F5:RES F:FOG M:MAP2D F12:SHOT R:RESET",
        True, WHITE
    )
    screen.blit(inst, (w // 2 - inst.get_width() // 2, h - 23))

    if minimap_enabled:
        draw_minimap(screen, game)


def main():
    game = WormGardenGame()
    camera = Camera()
    camera.update(pos2d_to_3d(game.position), game.worm_yaw, 0.0, snap=True, game=game)

    fog_enabled = False
    bilinear_enabled = False
    wall_detail_enabled = True
    debug_mode = 0
    minimap_enabled = False
    quality_idx = 1  # 默认 BALANCED (480p)
    cull_modes = ["FULL", "LOCAL"]
    cull_idx = 0     # 默认进局内即完整加载全图
    t_sec = 0.0

    def handle_toggle_char(ch):
        nonlocal fog_enabled, bilinear_enabled, wall_detail_enabled, minimap_enabled, cull_idx
        if ch == "p":
            mode = camera.toggle_projection()
            label = "Perspective" if mode == "PERSP" else "Orthographic"
            game.set_toast(f"Projection: {label} ({mode})", 1.4)
        elif ch == "v":
            cull_idx = (cull_idx + 1) % len(cull_modes)
            game.set_toast(f"Map Render Range: {cull_modes[cull_idx]}", 1.4)
        elif ch == "l":
            wall_detail_enabled = not wall_detail_enabled
            game.set_toast(f"Wall Brick Texture Detail: {'ON' if wall_detail_enabled else 'OFF'}", 1.5)
        elif ch == "t":
            bilinear_enabled = not bilinear_enabled
            game.set_toast(f"Texture Filter: {'Bilinear' if bilinear_enabled else 'Nearest'}", 1.4)
        elif ch == "f":
            fog_enabled = not fog_enabled
            game.set_toast(f"Depth Fog: {'ON' if fog_enabled else 'OFF'}", 1.2)
        elif ch == "g":
            worm_fw_pos = pos2d_to_3d(game.position, y=1.35 + game.get_jump_height())
            game.spawn_firework_at_3d(worm_fw_pos)
            game.set_toast("3D Firework launched!", 1.0)
        elif ch == "m":
            minimap_enabled = not minimap_enabled
            game.set_toast(f"2D Minimap: {'ON' if minimap_enabled else 'OFF'}", 1.2)
        elif ch == "r":
            game.score = 0
            game.level = 1
            camera.reset_orbit_zoom()
            game.generate_level()
            camera.update(pos2d_to_3d(game.position), game.worm_yaw, 0.0, snap=True, game=game)
            game.set_toast("Game Reset!", 1.2)

    running = True
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)
        t_sec += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEWHEEL:
                camera.adjust_zoom(-event.y * 0.14)
            elif event.type == pygame.TEXTINPUT:
                handle_toggle_char(event.text.lower())
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                w, h = screen.get_size()
                hit_3d = camera.screen_to_ground_3d(event.pos, w, h, target_y=1.1)
                game.spawn_firework_at_3d(hit_3d)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    game.start_jump()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    camera.adjust_zoom(-0.15)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    camera.adjust_zoom(0.15)
                elif event.key == pygame.K_F1:
                    debug_mode = 1 if debug_mode != 1 else 0
                    game.set_toast(f"F1 Wireframe Mode: {'ON' if debug_mode == 1 else 'OFF'}", 1.4)
                elif event.key == pygame.K_F2:
                    debug_mode = 2 if debug_mode != 2 else 0
                    game.set_toast(f"F2 Surface Normal View: {'ON' if debug_mode == 2 else 'OFF'}", 1.4)
                elif event.key == pygame.K_F3:
                    debug_mode = 3 if debug_mode != 3 else 0
                    game.set_toast(f"F3 Z-Buffer Depth View: {'ON' if debug_mode == 3 else 'OFF'}", 1.4)
                elif event.key == pygame.K_F5:
                    quality_idx = (quality_idx + 1) % len(QUALITY_PRESETS)
                    q_name, q_h = QUALITY_PRESETS[quality_idx]
                    rw, rh = compute_render_size(*screen.get_size(), q_h)
                    game.set_toast(f"Render Quality: {q_name} ({rw}x{rh})", 1.6)
                elif event.key == pygame.K_1:
                    camera.preset = 1
                    camera.reset_orbit_zoom()
                    game.set_toast("Camera 1: Elevated 3D View", 1.2)
                elif event.key == pygame.K_2:
                    camera.preset = 2
                    camera.reset_orbit_zoom()
                    game.set_toast("Camera 2: Angled Side View", 1.2)
                elif event.key == pygame.K_3:
                    camera.preset = 3
                    camera.reset_orbit_zoom()
                    game.set_toast("Camera 3: First-Person Follow (W/S: Move, A/D: Turn)", 2.2)
                elif event.key == pygame.K_F12:
                    fname = save_clean_screenshot(screen)
                    game.set_toast(f"Saved: {fname}", 2.2)
                else:
                    key_map = {
                        pygame.K_p: "p",
                        pygame.K_v: "v",
                        pygame.K_l: "l",
                        pygame.K_t: "t",
                        pygame.K_f: "f",
                        pygame.K_g: "g",
                        pygame.K_m: "m",
                        pygame.K_r: "r",
                    }
                    if event.key in key_map:
                        handle_toggle_char(key_map[event.key])

        keys = pygame.key.get_pressed()
        game.update(keys, dt, t_sec=t_sec, camera=camera)

        jump_y = game.get_jump_height()
        camera.update(pos2d_to_3d(game.position, y=jump_y), game.worm_yaw, dt, game=game, keys=keys)

        win_w, win_h = screen.get_size()
        q_name, q_h = QUALITY_PRESETS[quality_idx]
        rw, rh = compute_render_size(win_w, win_h, q_h)

        frame_surf, tri_count, render_ms, cull_radius = render_3d_scene(
            rw, rh, game, camera, fog_enabled, bilinear_enabled,
            wall_detail_enabled, debug_mode, t_sec, cull_mode=cull_modes[cull_idx]
        )

        if (rw, rh) != (win_w, win_h):
            screen.blit(pygame.transform.scale(frame_surf, (win_w, win_h)), (0, 0))
        else:
            screen.blit(frame_surf, (0, 0))

        draw_ui(
            screen, game, camera, fog_enabled, bilinear_enabled, wall_detail_enabled,
            debug_mode, minimap_enabled, int(clock.get_fps()),
            render_ms, tri_count, q_name, (rw, rh), cull_radius
        )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()