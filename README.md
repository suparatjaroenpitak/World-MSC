# MSC AI 3D Studio

**MSC AI 3D Studio** คือโปรแกรม Desktop Application สำหรับสร้างโมเดล 3D จากรูปภาพ (Image-to-3D) บนเครื่อง Local Windows 11 ร่วมกับ **Blender 5.x Python API** (`bpy` / `bmesh`) โดยมี Workflow แบบ **Mesh First, Texture Second** คล้าย Meshy AI และ Tripo3D

---

## ความสามารถหลัก

1. **ตรวจสอบความเข้ากันได้ของระบบอัตโนมัติ** — ตรวจสอบ Python, PyTorch CUDA, GPU/VRAM, PySide6 และ Blender 5.x ก่อนติดตั้งและก่อนรันงาน
2. **Modular AI Generation Engine**
   - **TripoSR** (Default Local Engine, MIT License — รองรับ RTX 3060 6GB ด้วย Low VRAM Mode + OOM Recovery)
   - **Hunyuan3D 2.0** และ **Hunyuan3D 2.1** (Adapter รองรับ Single/Multi-View)
   - **Microsoft TRELLIS.2** (Adapter แนะนำ VRAM >= 12GB หรือ Remote GPU)
   - **Custom Model Adapter** (`adapter.py`) และ **Remote GPU Server** (HTTP API)
   - **กฎความปลอดภัยความถูกต้อง**: ห้ามเรียกใช้โมเดลที่ยังไม่ได้ติดตั้งแล้วแสดงว่าสร้างสำเร็จ และไม่ใช้ Primitive (กล่อง/ทรงกลม) แทนโมเดลจริง
3. **Image Processing**
   - รองรับ `PNG`, `JPG`, `JPEG`, `WebP`
   - Remove Background (`rembg` U2-Net พร้อม fallback `OpenCV GrabCut`), Object Segmentation, Image Enhancement
   - รองรับ Single View และ Multi-View (`Front`, `Back`, `Left`, `Right`, `Top`)
4. **Blender 5.x Background Automation Worker (แยก Process)**
   - Import, Apply Transform, Normalize Scale & Pivot
   - Mesh Repair (Remove Duplicate Vertices, ตรวจ Non-Manifold, Recalculate Normals, Selective Fill Holes โดยไม่ปิดช่องเปิดขนาดใหญ่)
   - Polygon Optimization (500 – 1,000,000 Triangles), Quad Retopology, Preserve Sharp Edges และวัด **Shape Deviation** หลังลด Polygon
   - สร้าง **LOD0, LOD1, LOD2, LOD3** และ **Collision Mesh (Convex Hull)**
   - Automatic UV Unwrap (`Smart UV Project` / `Seam Unwrap`), Pack Islands, ตรวจ UV Overlap และสร้าง UV Preview PNG
   - High-to-Low Poly Texture Baking (Cycles), **Principled BSDF** Auto-Wiring (Color Space ถูกต้องตามประเภท Texture) และระบบ **Estimated PBR** (ระบุชัดเจนเมื่อ Engine ไม่รองรับ PBR โดยตรง)
   - เรนเดอร์ภาพ **3D Preview จาก Mesh จริง** ด้วย Blender
5. **Game Ready Presets & Multi-Format Export**
   - Preset สำหรับ **Unity 6**, **Unreal Engine**, **Roblox Studio**, **Blender**
   - รองรับ Export: `GLB`, `GLTF`, `FBX`, `OBJ`, `BLEND`, `STL` และสร้าง **ZIP Package** พร้อม Metadata & QA Report
6. **PySide6 Dark Mode GUI + SQLite History**
   - Drag & Drop รูปภาพ, Interactive 3D Viewport (Orbit/Pan/Zoom, Clay/Wireframe/Material, Before/After), UV/PBR Preview, Job Queue, Cancel Job, GPU/VRAM Monitoring แบบ Real-time, Error Log และ Model History

---

## ความต้องการของระบบ (Target Environment)

- **OS**: Windows 11 (64-bit)
- **GPU**: NVIDIA RTX 3060 Laptop 6GB VRAM ขึ้นไป (เปิด Low VRAM Mode อัตโนมัติเมื่อ VRAM <= 6.5GB)
- **RAM**: 32 GB (แนะนำขั้นต่ำ 16 GB)
- **Python**: 3.10 – 3.12 (ทดสอบบน Python 3.12.10)
- **Blender**: 5.x (ทดสอบจริงบน Blender 5.2.2 LTS)

---

## การติดตั้งและใช้งาน

### 1. ติดตั้งอัตโนมัติ (แนะนำ)
ดับเบิลคลิกไฟล์ `Setup.bat` หรือรันใน PowerShell:
```powershell
.\Setup.bat
```
สคริปต์จะตรวจสอบความเข้ากันได้ของ Python และ Blender, สร้าง `.venv`, ติดตั้ง PyTorch CUDA 12.4, PySide6, Dependencies หลัก, และโคลนซอร์สโค้ด TripoSR (MIT)

### 2. ดาวน์โหลด Model Weights (TripoSR)
เปิดโปรแกรมผ่าน `Run.bat` แล้วกดปุ่ม **"ดาวน์โหลด Model Weights"** ในส่วน AI Generation Engine (จะดาวน์โหลดจาก `stabilityai/TripoSR` ลงใน `workspace_data/models_cache/triposr`)

### 3. เปิดใช้งานโปรแกรม
```powershell
.\Run.bat
```
หรือตรวจสอบความเข้ากันได้ของระบบผ่าน CLI:
```powershell
.venv\Scripts\python.exe main.py --check-env
```

---

## การตรวจสอบ License ก่อนใช้เชิงพาณิชย์
อ่านรายละเอียด License ของทุก AI Model และ Dependency ได้ที่ [LICENSES.md](LICENSES.md)

---

## สถานะการทดสอบและข้อจำกัดตามความจริง

- **ผ่านการทดสอบจริงบนเครื่องนี้แล้ว**:
  - Environment Compatibility Checker (Python 3.12.10, RTX 3060 Laptop 6GB, Blender 5.2.2 LTS)
  - SQLite Database (สร้าง/อัปเดต/ดึงประวัติ Job)
  - Image Processing (PNG/JPG/WebP validation, Enhancement, Segmentation)
  - Strict Uninstalled Model Protection (ยืนยันว่า TripoSR / Hunyuan3D / TRELLIS.2 ที่ยังไม่ติดตั้งจะ Raise `ModelNotInstalledError` และไม่สร้างไฟล์ปลอม)
  - Estimated PBR Generator, QA Validator, ZIP Packager
  - **Blender 5.2.2 LTS Headless Integration Test จริง**: Import Mesh -> Repair -> Decimate -> คำนวณ Shape Deviation -> Smart UV Project + UV Overlap + UV Preview -> Cycles Bake -> Principled BSDF -> Render 3D Preview จริง -> สร้าง LOD0-3 + Collision Convex Hull -> Export GLB/OBJ/STL -> ตรวจสอบความสมบูรณ์ไฟล์
- **ฟีเจอร์ที่ยังไม่ได้ทดสอบ Inference จริงบนเครื่องนี้ (ต้องติดตั้ง `.venv` + PyTorch CUDA + ดาวน์โหลด Weights ก่อน)**:
  - การรัน TripoSR Inference จริงบน PyTorch CUDA (เนื่องจาก Global Python ปัจจุบันเป็น `torch 2.6.0+cpu` และยังไม่ได้ดาวน์โหลด weights `stabilityai/TripoSR` — ต้องรัน `Setup.bat` ก่อน)
  - การรัน Hunyuan3D 2.0 / 2.1, Microsoft TRELLIS.2 และ Remote GPU Server Inference จริง
  - Auto Rigging สำหรับตัวละคร (เตรียมโครงสร้าง Flag ไว้แล้ว ยังไม่ได้เปิดใช้งานจริงใน MVP)
  - **หมายเหตุเรื่องคุณภาพ**: ยังไม่มีผล Benchmark เปรียบเทียบกับ Meshy AI หรือ Tripo3D จึงไม่อ้างว่าคุณภาพเทียบเท่าบริการเชิงพาณิชย์ดังกล่าว
