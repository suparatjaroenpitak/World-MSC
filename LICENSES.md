# License Audit — MSC AI 3D Studio

> **ข้อควรระวังเชิงพาณิชย์**: ก่อนนำโมเดล AI หรือไลบรารีใดไปใช้งานเชิงพาณิชย์ ผู้ใช้งานต้องตรวจสอบเงื่อนไข License ล่าสุดจากต้นทางของแต่ละโปรเจกต์เสมอ

## 1. AI Models & Engines

| Model / Engine | Upstream Repository | License | Commercial Use | Notes / Restrictions |
|---|---|---|---|---|
| **TripoSR** (Default) | `VAST-AI-Research/TripoSR` & `stabilityai/TripoSR` | **MIT License** | อนุญาต (Permissive) | ต้องคงข้อความ Copyright และ MIT License notice ไว้ |
| **Hunyuan3D 2.0** | `Tencent-Hunyuan/Hunyuan3D-2` | **Tencent Hunyuan 3D 2.0 Community License** | มีเงื่อนไข (Restricted) | ห้ามใช้งานในบางเขตอำนาจศาล (เช่น EU/UK/South Korea ตามข้อกำหนดเดิมของ Tencent) และมีข้อจำกัดเรื่อง MAU > 100M / ต้องแสดง attribution — ตรวจสอบ LICENSE ล่าสุดก่อนใช้เชิงพาณิชย์ |
| **Hunyuan3D 2.1** | `Tencent-Hunyuan/Hunyuan3D-2.1` | **Tencent Hunyuan 3D Community License** | มีเงื่อนไข (Restricted) | เช่นเดียวกับ 2.0 ต้องตรวจสอบเงื่อนไขเชิงพาณิชย์ของ Tencent ก่อนใช้งานจริง |
| **Microsoft TRELLIS / TRELLIS.2** | `microsoft/TRELLIS` | **MIT License** (Code) + Model-specific weights | ตรวจสอบตามรุ่น | โค้ดหลักเป็น MIT แต่บาง dependency (เช่น DINOv2, spconv, flash-attn, kaolin) มี License แยกกัน |
| **rembg (U2-Net / IS-Net)** | `danielgatis/rembg` | **MIT License** (Code) / **Apache-2.0** (U2-Net) | อนุญาต | บางโมเดลเสริมใน rembg (เช่น BiRefNet) อาจมี License แตกต่างกัน โปรแกรมใช้ `u2net` (Apache-2.0) เป็นค่าเริ่มต้น |

## 2. Core Software & Python Dependencies

| Dependency | License | Commercial Use | Notes |
|---|---|---|---|
| **Python 3.12** | PSF License | อนุญาต | Permissive |
| **PyTorch** | BSD-3-Clause | อนุญาต | Permissive |
| **PySide6 (Qt for Python)** | **LGPL-3.0 / GPL-3.0 / Commercial** | อนุญาตภายใต้เงื่อนไข **LGPL-3.0** | หากแจกจ่ายเชิงพาณิชย์แบบ Closed-source ต้องใช้ Dynamic Linking (มาตรฐานของ PySide6 wheel) และไม่แก้ไขไฟล์ไลบรารี Qt โดยไม่เปิดเผยซอร์สของส่วน Qt |
| **Blender 5.x** | **GPL-3.0** | อนุญาต (แยก Process) | **สำคัญ**: โปรแกรมเรียก Blender แบบแยก Process ผ่าน CLI (`subprocess`) ไม่ได้ link `bpy` เข้าในโปรแกรมหลัก และไฟล์ 3D Output ที่ Blender สร้างขึ้นเป็นสิทธิ์ของผู้ใช้ 100% |
| **SQLite** | Public Domain | อนุญาต | ไม่มีข้อจำกัด |
| **NumPy / SciPy / Pillow** | BSD-3-Clause / MIT-CMU | อนุญาต | Permissive |
| **trimesh** | MIT License | อนุญาต | Permissive |
| **PyOpenGL** | BSD-3-Clause | อนุญาต | Permissive |
| **OpenCV (`opencv-python-headless`)** | Apache-2.0 | อนุญาต | Permissive |
| **Hugging Face Hub / Transformers / einops / omegaconf** | Apache-2.0 / MIT / BSD-3-Clause | อนุญาต | Permissive |
| **PyMCubes (`mcubes`)** | BSD-3-Clause | อนุญาต | ใช้สำหรับ Marching Cubes extraction ใน TripoSR |
| **nvidia-ml-py (`pynvml`)** | BSD-3-Clause | อนุญาต | ใช้สำหรับตรวจสอบ GPU/VRAM |
