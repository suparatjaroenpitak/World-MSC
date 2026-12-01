# MSC AI 3D Studio — System Architecture & Phased Development Plan

## 1. Overview
**MSC AI 3D Studio** is a local-first Windows 11 Desktop Application for Image-to-3D Model Generation built with **Python 3.12**, **PyTorch CUDA**, **PySide6**, **Blender 5.x Python API (`bpy`/`bmesh`)**, and **SQLite**.

It strictly follows the **Mesh First, Texture Second** principle:
1. Validate environment (Python, PyTorch CUDA, GPU/VRAM, Blender 5.x) before running jobs.
2. Preprocess input image(s) (format check, background removal, object segmentation, enhancement).
3. Generate real 3D geometry via an installed AI engine (default: **TripoSR**; modular support for **Hunyuan3D 2.0/2.1**, **Microsoft TRELLIS.2**, **Custom Adapter**, and **Remote GPU Server**). Uninstalled engines explicitly fail with installation instructions—never returning fake or primitive placeholder meshes.
4. Process the generated mesh in an isolated **Blender 5.x Background Worker** (`blender --background --factory-startup --python ...`):
   - Import & Apply Transforms
   - Mesh Repair (remove duplicates, detect non-manifold, recalculate normals, selective hole fill)
   - Polygon Optimization (500 – 1,000,000 triangles) + Shape Deviation check
   - LOD0 / LOD1 / LOD2 / LOD3 generation
   - UV Mapping (Smart UV Project / Seam-based Unwrap, Island Packing, Overlap Detection, Texel Density)
   - PBR Material Assignment (Principled BSDF) & High-to-Low Poly Baking / Texture Reprojection
   - Collision Mesh (Convex Hull) & Game Engine Presets (Unity 6, Unreal Engine, Roblox Studio, Blender)
   - Real 3D Preview Render (rendered from actual mesh geometry via Blender Cycles/EEVEE/Workbench)
   - Multi-format Export (`GLB`, `GLTF`, `FBX`, `OBJ`, `BLEND`, `STL`) + ZIP Packaging
5. Run **Quality Assurance (QA)** checks before finalizing export.
6. Persist job history, mesh statistics, and QA reports in **SQLite**.

## 2. High-Level Architecture

```mermaid
flowchart TD
    GUI["PySide6 Dark Mode GUI\n(Drag&Drop, 3D Viewport, Job Queue, GPU/VRAM Monitor, History)"]
    ORCH["Pipeline Orchestrator & Job Queue Worker\n(Real Stage Progress, Cancellation, Error Handling)"]
    IMG["Image Processing Module\n(PNG/JPG/WebP, Remove BG, Segmentation, Enhancement, Multi-View)"]
    AI["Modular AI Engine Manager\n(TripoSR, Hunyuan3D 2.0/2.1, TRELLIS.2, Custom, Remote GPU)"]
    GPU["GPU & VRAM Monitor\n(CUDA Detection, Low VRAM Mode, OOM Recovery)"]
    PBR["PBR Texture & Estimator\n(BaseColor, Normal, Roughness, Metallic, AO, Height, Emission, Opacity)"]
    BL["Blender 5.x Background Worker\n(Isolated Subprocess: bpy/bmesh Repair, Retopo, UV, Bake, LOD, Export, Render)"]
    QA["QA Validator & ZIP Packager\n(Geometry, Normals, UV Overlap, Polygon Budget, File Integrity)"]
    DB[("SQLite Database\n(Jobs, Model History, QA Reports)")]

    GUI --> ORCH
    GUI --> GPU
    GUI --> DB
    ORCH --> IMG
    ORCH --> AI
    AI --> GPU
    ORCH --> PBR
    ORCH --> BL
    BL --> QA
    QA --> DB
    ORCH --> DB
```

## 3. Target Hardware Profile & Low-VRAM Strategy (RTX 3060 Laptop 6GB)
- **GPU**: NVIDIA GeForce RTX 3060 Laptop (6 GB VRAM)
- **System RAM**: 32 GB
- **OS**: Windows 11 (64-bit)
- **Blender**: 5.2.2 LTS (Headless Background Process)

### VRAM Protection Strategy
| Engine | Typical VRAM | 6GB RTX 3060 Strategy |
|---|---|---|
| **TripoSR (Default)** | ~4.5 – 6.0 GB | `chunk_size=4096` (Low VRAM: `2048`), `mc_resolution=256` (Low VRAM: `192`), `fp16` autocast, `torch.cuda.empty_cache()`, automatic OOM retry with reduced chunk/resolution, CPU fallback option. |
| **Hunyuan3D 2.0 / 2.1** | 6 – 16 GB | Requires quantized/offloaded mini or turbo weights + `enable_model_cpu_offload()`; warns if VRAM < 6GB; supports Remote GPU Server. |
| **Microsoft TRELLIS.2** | 12 – 24 GB | Explicitly warns on 6GB GPU; recommends Remote GPU Server or CPU-offloaded mode when installed. |
| **Remote GPU Server** | 0 GB Local | Streams preprocessed image(s) over HTTP/JSON to a remote inference endpoint. |

## 4. Phased Development Plan

| Phase | Scope | Verification Gate |
|---|---|---|
| **Phase 1: Core & Architecture** | Project structure, Compatibility Checker (Python/PyTorch/CUDA/Blender 5.x), GPU/VRAM Monitor, SQLite DB, Logging, License Audit. | Unit tests for compatibility, GPU monitor, SQLite CRUD. |
| **Phase 2: MVP Pipeline** | Image Processing (BG removal, segmentation, enhance), TripoSR Engine (real model loading, cache, OOM recovery), Blender 5.x Headless Worker (Repair, Decimate, UV, Preview Render, GLB Export), QA Validator, PySide6 Dark Mode GUI with 3D Viewport, Setup.bat / Run.bat. | Unit tests + Real Blender 5.2 Integration Test (Import -> Repair -> Decimate -> UV -> Render -> GLB Export -> QA pass). |
| **Phase 3: PBR & Game Ready** | Estimated PBR generator (explicitly labeled), Blender Principled BSDF auto-wiring, High-to-Low Poly Baking, LOD0-3, Collision Convex Hull, Unity/Unreal/Roblox/Blender Presets, Multi-format Export + ZIP Packager. | Blender 5.2 Integration Test verifying PBR maps, LOD counts, collision mesh, and ZIP integrity. |
| **Phase 4: Multi-Engine Expansion** | Modular adapters for Hunyuan3D 2.0/2.1, TRELLIS.2, Custom Adapter, Remote GPU Server, Multi-View input UI, Optional Auto-Rigging hook. | Unit tests verifying strict install detection, remote adapter contract, and multi-view validation. |
