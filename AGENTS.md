# Project Guidelines (`AGENTS.md`)

## Course Metadata
- **Course**: `[HKI2627] - [012012710504] - Học sâu - CNS_CS1` (Deep Learning)
- **University**: UTH - Trường Đại học Giao thông Vận tải TP.HCM
- **Instructor**: TS. Nguyễn Thị Khánh Tiên
- **Group**: Nhóm 09 (7 thành viên)

## Coding Philosophy: Code is Memory (Zero Comments)
- **Strict Zero-Comment Rule**: Never write any comments (`#`, `//`, `/* */`, or explanatory docstrings) in any source code, script, or config file.
- **Code is Memory**: Express intent solely through clear, self-documenting names, modular functions, and explicit type annotations.

## Environment & Package Management (`uv`)
- Always use **`uv`** for dependency management and running Python scripts/tools (`pyproject.toml` + `.python-version` pinned to Python `3.12` for PyTorch/CUDA compatibility):
  - Install / sync dependencies: `uv sync`
  - Add a new package: `uv add <package>`
  - Run scripts or tools: `uv run python <script.py>`, `uv run tensorboard --logdir=...`
- Do **not** use raw `pip install` or maintain a separate `requirements.txt`.

## Directory Structure & AI Assistance Rules

1. **`Lab/` (`lab1`, `lab2`, `lab3`) — STRICT GUIDANCE-ONLY MODE**
   - **Rule**: The user codes all Lab exercises **by hand** (`code tay`).
   - **Allowed**: Explaining concepts, pointing to PyTorch / Hugging Face documentation, reviewing user-written code, debugging errors by explaining the root cause, and providing high-level step-by-step checklists.
   - **Forbidden**: Do **NOT** write complete solution scripts, model classes, training loops, or copy-pasteable code implementations inside `Lab/` unless explicitly overridden by the user.

2. **`CourseWork/` — Topic 9: ViT Image Classification**
   - **Topic**: Classify images using Vision Transformer (`ViT`: patch embedding + Transformer encoder) on **Tiny ImageNet** or **CIFAR-100**.
   - **Extension**: Compare ViT vs. CNN (with the same parameter count) and visualize self-attention maps.
   - **Rule**: Full AI assistance (architecture implementation, training pipelines, evaluation, attention visualization, and report drafting) is permitted and encouraged.

3. **`Presentation/` — Vision Transformer (ViT)**
   - **Topic**: Vision Transformer seminar / presentation materials.
   - **Rule**: Full AI assistance (slide outlines, diagrams, speaker notes, visual assets, and literature summaries) is permitted.

4. **`Slide/` — Reference Materials**
   - Course lecture slides (Chapters 1–6). Keep read-only as theoretical reference.
