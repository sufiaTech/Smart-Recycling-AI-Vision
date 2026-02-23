# ♻️ RecycleVision

**RecycleVision** is a high-performance desktop application designed to modernize waste sorting through real-time AI object detection. Built with a focus on sustainability and user experience, it empowers users to correctly identify and categorize recyclables using their webcam.

---

## 🌟 Overview

RecycleVision provides a "Sustainable Tech" interface to assist in the sorting of common recyclables. It doesn't just find bottles; it understands the material science behind them. By leveraging specialized computer vision pipelines, it distinguishes between different types of plastics and identifies electronics and paper products with high precision.

### Key Features:
- **Material Specialization**: Distinguishes between **Clear PET** and **Opaque HDPE** plastics.
- **Advanced Paper Detection**: Specialized tuning for books and paper products.
- **Real-Time Performance**: Optimized inference pipeline with zero-lag video feed.
- **Detection History**: Persistent SQLite database to track recycling trends over time.
- **Modern UI**: A premium, dark-mode "Sustainable Tech" aesthetic built with CustomTkinter.

---

## 🛠 Tech Stack

- **Python 3.10+**: Core logic and application framework.
- **OpenCV**: Real-time video capture and image processing.
- **YOLOv8 (Ultralytics)**: State-of-the-art object detection engine.
- **SQLite3**: Local lightweight database for persistent history tracking.
- **CustomTkinter**: Modern, responsive GUI components.
- **Gemini 3 Pro**: Advanced agentic AI used for architectural design, performance tuning, and material classification logic.

---

## 🧠 How It Works

RecycleVision operates on a multi-stage AI pipeline to ensure both speed and accuracy:

### 1. Object Detection (YOLOv8)
The system uses a highly optimized YOLOv8n (Nano) model as its primary engine. It identifies candidate objects like "bottles," "electronics," and "books." 

### 2. Performance Optimization
To maintain a smooth 30+ FPS experience, the app implements:
- **Inference Resizing**: Internal downscaling to 640px (YOLO native resolution) for analysis while maintaining a high-res display for the user.
- **Frame Skipping**: Running the AI calculation every 2nd frame to reduce CPU/GPU overhead.

### 3. Material Classification (Two-Stage Logic)
When a "bottle" is detected, a secondary **Material Specialized** sub-routine activates:
- **Region of Interest (ROI) Analysis**: The app crops the detected bottle region.
- **Heuristic Material Analysis**: It calculates an "Opacity Index" using histogram variance, edge density (Laplacian variance), and average pixel intensity to distinguish between clear **PET** (Polyethylene Terephthalate) and opaque **HDPE** (High-Density Polyethylene).

### 4. Persistence & Logic
Detections with a confidence score exceeding **70%** are automatically sanitized and committed to the `recycling_history.db` database. A 5-second cooldown prevents duplicate entries for the same object, ensuring a clean and useful history log.

---

## 🚀 Getting Started

1. **Install Dependencies**:
   ```bash
   pip install opencv-python customtkinter ultralytics pillow
   ```
2. **Initialize Database**:
   ```bash
   python init_db.py
   ```
3. **Run Application**:
   ```bash
   python main.py
   ```

---

*Designed with 💚 for a Greener Planet.*
