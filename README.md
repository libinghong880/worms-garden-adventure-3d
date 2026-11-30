# Worm's Garden Adventure 3D

**Course:** Computer Graphics Programming (`GEIAL31L-B2a`) — University of Miskolc  
**Instructor:** Dr. Jawad Alshboul  

A 2D-to-3D conversion of *Worm's Garden Adventure* built with **Python**, **NumPy**, **Pillow**, and **Pygame**, featuring a custom 3D software rasterizer with a per-pixel Z-buffer, perspective/orthographic projections, near-plane triangle clipping, Lambertian diffuse lighting, and procedural textures.

## 1. Repository Structure

```text
.
├── Start2Dto3D.py           # Original supplied 2D baseline game
├── gamefinal_3.py           # Main 3D game and software rasterizer
├── grass_tex.png            # Procedurally generated 128x128 grass texture (auto-created)
├── stone_tex.png            # Procedurally generated 128x128 brick wall texture (auto-created)
├── requirements.txt         # Python package dependencies
├── tests/
│   └── test_project.py      # Automated numerical and collision unit tests
└── screenshots/             # Captured comparison and debug screenshots
```

## 2. Environment Setup & Running Instructions

### Tested Environment
* **Python:** `3.13.3`
* **NumPy:** `2.5.5`
* **Pygame:** `2.6.1`
* **Pillow:** `13.0.0`
* **Numba:** `0.68.1` (optional JIT CPU acceleration; automatically falls back to vectorized NumPy if unavailable)

### Installation
```bash
python -m pip install -r requirements.txt
```

### Run the 3D Game
```bash
python gamefinal_3.py
```

### Run the Original 2D Reference Game
```bash
python Start2Dto3D.py
```

### Run Automated Unit Tests
```bash
python tests/test_project.py
```

## 3. Controls Reference

| Key / Input | Action |
| :--- | :--- |
| **`W` `A` `S` `D` / Arrow Keys** | Move worm in X/Z plane (`W/S` move and `A/D` turn in Camera Preset 3) |
| **`SPACE`** | Jump vertically along the Y axis (clears water hazards below `Y = 0.25`) |
| **`SHIFT` (Left / Right)** | Turbo dash sprint (consumes stamina bar; refills over time or on apple pickup) |
| **`1` / `2` / `3`** | Switch camera presets (1: Elevated View, 2: Angled Side View, 3: First-Person Follow) |
| **`Q` / `E`** | Orbit camera yaw in Presets 1 and 2 |
| **Mouse Wheel / `+` / `-`** | Zoom camera in and out |
| **`P`** | Toggle between **Perspective (`PERSP`)** and **Orthographic (`ORTHO`)** projection |
| **`T`** | Toggle texture filtering between **Nearest-Neighbor (`NEAR`)** and **Bilinear (`BILIN`)** |
| **`F`** | Toggle linear **Depth Fog** |
| **`L`** | Toggle stone brick wall texture detail |
| **`V`** | Toggle map render range between `FULL` maze and `LOCAL` (16.5m radius) |
| **`G` / Left Mouse Click** | Launch 3D fireworks at worm position (`G`) or at 3D ray-cast ground hit point (Left Click) |
| **`F1` / `F2` / `F3`** | Cycle renderer debug views (`F1`: Wireframe, `F2`: Surface Normals, `F3`: Z-Buffer Depth) |
| **`F5`** | Cycle internal render resolution presets (`FAST 360p`, `BALANCED 480p`, `SHARP 720p`, `NATIVE`) |
| **`M`** | Toggle 2D top-right maze minimap overlay |
| **`F12`** | Save lossless PNG screenshot (`screenshot_3d_<timestamp>.png`) |
| **`R` / `ESC`** | Reset game to Level 1 / Exit application |

## 4. Implemented Features Summary

### Part A: Core 3D Conversion
* **World Coordinate System:** Right-handed 3D coordinate system ($X$ = East, $Y$ = Up, $Z$ = South) mapped from the $23 \times 15$ procedural maze (`SCALE_2D_TO_3D = 2.0 / 50.0`).
* **3D Transformations & Camera:** $4 \times 4$ homogeneous matrices (`translation`, `rotation_x/y/z`, `scale`), dynamic view matrix construction, and switchable `PERSP` / `ORTHO` projection matrices.
* **Software Rasterizer:** Back-face culling, frustum culling, Sutherland-Hodgman near-plane triangle clipping with UV interpolation, barycentric rasterization, and float32 Z-buffer occlusion.
* **Lighting & Textures:** Ambient + Lambertian directional diffuse lighting with Pillow-generated $128 \times 128$ seamless textures and perspective-correct UV interpolation.
* **3D Gameplay & Collisions:** Height-aware jump physics over water hazards, 3D bird height bounds, bobbing apples, segmented worm animation, and 3D particle systems.

### Part B: Independent Extensions
1. **Bilinear Texture Filtering & Linear Depth Fog (`T` / `F` keys):** Real-time 4-texel bilinear UV blending in the rasterizer alongside depth-based atmospheric fog interpolation.
2. **Mouse Ray-Casting 3D Fireworks & Stamina Dash (`Left Click` / `SHIFT`):** Unprojects 2D screen clicks through the inverse view-projection ray onto the ground plane ($Y = 1.1$) to spawn 3D fireworks, paired with a stamina-managed dash mechanic.

## 5. External Code & Assets Statement

* **Base 2D Game Logic:** Maze generation (`generate_maze`), grid topology, and core scoring/level progression rules are adapted from the supplied course starter file `Start2Dto3D.py` (*Computer Graphics Programming GEIAL31L-B2a*, University of Miskolc).
* **Textures & 3D Assets:** All 3D meshes and texture images (`grass_tex.png`, `stone_tex.png`) are procedurally generated at runtime using Python, NumPy, and Pillow (`ImageDraw`). No external third-party 3D models, textures, or audio files are used.