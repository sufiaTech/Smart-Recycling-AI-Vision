import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading
import time
import sqlite3
import os
# --- Configuration ---
MODEL_NAME = "yolov8n.pt"
RECYCLE_CATEGORIES = {
    'Plastic (PET)': ['bottle_pet'], # Internal mapping
    'Plastic (HDPE)': ['bottle_hdpe'], # Internal mapping
    'Plastic (Other)': ['cup', 'bowl', 'spoon', 'fork', 'knife'], 
    'Electronics': ['laptop', 'cell phone', 'keyboard', 'mouse', 'tv', 'remote'],
    'Paper': ['book', 'paper']
}

# Material Specific Colors
PET_COLOR = (255, 255, 0) # Cyan (BGR: 255, 255, 0)
HDPE_COLOR = (255, 255, 255) # White
MINT_BGR = (152, 255, 152)

# Sustainable Tech Palette
DARK_FOREST = "#1E3F1A"
FOREST = "#2D5A27"
SOFT_WHITE = "#F5F5F5"
MINT = "#98FF98"
CYAN = "#00FFFF"
class RecycleVisionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("RecycleVision - Sustainable Tech Edition")
        self.geometry("1100x700")
        
        # Set appearance mode and custom colors
        ctk.set_appearance_mode("Dark")
        
        # Database Setup
        self.db_path = 'recycling_history.db'
        
        # UI Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        # Sidebar
        self.sidebar_frame = ctk.CTkFrame(self, width=250, corner_radius=0, fg_color=DARK_FOREST)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        
        # Stylized Text Logo Fallback
        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame, 
            text="♻️ RECYCLE\nVISION", 
            font=ctk.CTkFont(family="Inter", size=28, weight="bold"),
            text_color=MINT,
            justify="left"
        )
        self.logo_label.pack(padx=20, pady=(40, 20), anchor="w")
        self.detect_label = ctk.CTkLabel(
            self.sidebar_frame, 
            text="Real-time Analysis", 
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=SOFT_WHITE
        )
        self.detect_label.pack(padx=20, pady=(10, 5), anchor="w")
        self.history_scroll = ctk.CTkScrollableFrame(
            self.sidebar_frame, 
            label_text="Detection Stream",
            label_text_color=SOFT_WHITE,
            fg_color="transparent",
            label_fg_color=FOREST
        )
        self.history_scroll.pack(padx=10, pady=10, fill="both", expand=True)

        # View History Button
        self.view_history_btn = ctk.CTkButton(
            self.sidebar_frame, 
            text="View History",
            command=self.show_history_window,
            fg_color=FOREST,
            hover_color="#1a3617"
        )
        self.view_history_btn.pack(padx=20, pady=20)

        # Video Feed Frame
        self.main_frame = ctk.CTkFrame(self, fg_color=SOFT_WHITE)
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        self.video_label = ctk.CTkLabel(self.main_frame, text="Initializing Camera...", text_color=DARK_FOREST)
        self.video_label.pack(fill="both", expand=True)
        # Initialize YOLOv8
        self.model = YOLO(MODEL_NAME)
        # OpenCV Initialization
        self.cap = cv2.VideoCapture(0)
        self.running = True
        self.detected_items_today = set()
        self.save_cooldowns = {} # Track last saved time for item types

        # Start Video Thread
        self.thread = threading.Thread(target=self.video_loop, daemon=True)
        self.thread.start()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
    def classify_plastic(self, crop):
        """Heuristic to distinguish between PET (clear) and HDPE (opaque)."""
        if crop is None or crop.size == 0:
            return "PET"
            
        # Convert to grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Calculate intensity statistics
        mean_val = gray.mean()
        std_val = gray.std()
        
        # HDPE (Milk jugs/Detergent) are typically more opaque and solid
        # Logic: If high mean (white/light) and low-ish std (uniform) or very high opacity
        if mean_val > 160 and std_val < 50:
            return "HDPE"
        
        # Another check: Edge density (Laplacian variance)
        # Clear PET often has more sharp edges from background reflections/refraction
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 100: # Low edge density usually means opaque/smooth surface
             return "HDPE"
             
        return "PET"

    def map_class_to_category(self, class_name, crop=None):
        if class_name == 'bottle' and crop is not None:
            plastic_type = self.classify_plastic(crop)
            return f'Plastic ({plastic_type})'
            
        for category, labels in RECYCLE_CATEGORIES.items():
            if class_name in labels:
                return category
        return None
    def video_loop(self):
        frame_count = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # --- Advanced Detection Tuning ---
            # 1. Process every 2nd frame for inference to maintain high FPS
            # 2. Use 640px height for inference (YOLO standard) to catch small details like books
            if frame_count % 2 == 0:
                # Resize specifically for YOLO. 640 is the model's native resolution.
                # We maintain the original aspect ratio but set the larger dimension to 640.
                orig_h, orig_w = frame.shape[:2]
                inf_w, inf_h = (640, int(640 * (orig_h / orig_w)))
                inference_frame = cv2.resize(frame, (inf_w, inf_h))
                
                # YOLO Inference
                # We use a lower overall threshold, then filter strictly in the loop.
                results = self.model(inference_frame, verbose=False, conf=0.15)
                
                # Clear previous detections to avoid stale boxes on skipped frames
                self.current_results = results
                self.inf_size = (inf_w, inf_h)

            # Transfer results back to original frame scale
            if hasattr(self, 'current_results'):
                orig_h, orig_w = frame.shape[:2]
                inf_w, inf_h = self.inf_size
                
                for result in self.current_results:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        label = self.model.names[cls_id]
                        conf = float(box.conf[0])
                        
                        # --- Two-Stage Detection ---
                        crop = None
                        if label == 'bottle':
                            # Get ROI for classification
                            x1_c, y1_c, x2_c, y2_c = map(int, box.xyxy[0])
                            # Safety padding/clipping
                            x1_c, y1_c = max(0, x1_c), max(0, y1_c)
                            crop = inference_frame[y1_c:y2_c, x1_c:x2_c]
                        
                        category = self.map_class_to_category(label, crop)
                        
                        # --- Class-Specific Confidence Thresholding ---
                        # Lower thresholds for small/transparent items
                        small_items = ['fork', 'spoon', 'knife', 'cup', 'bowl']
                        if label in small_items:
                            threshold = 0.20
                        elif label == 'book':
                            threshold = 0.22
                        else:
                            threshold = 0.35
                        
                        if category and conf >= threshold:
                            # Rescale coordinates to original frame size
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            x1 = int(x1 * (orig_w / inf_w))
                            y1 = int(y1 * (orig_h / inf_h))
                            x2 = int(x2 * (orig_w / inf_w))
                            y2 = int(y2 * (orig_h / inf_h))

                            # Color based on category
                            color = MINT_BGR
                            if "PET" in category: color = PET_COLOR
                            if "HDPE" in category: color = HDPE_COLOR

                            # Draw bounding box (Thicker lines for visibility: 3)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                            
                            # Label (Larger font for visibility: 0.8)
                            text = f"{category} ({conf:.2f})"
                            cv2.putText(frame, text, (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                            
                            # Add to history if new
                            if category not in self.detected_items_today:
                                self.detected_items_today.add(category)
                                self.update_log(category)
                            
                            # Automatically save to DB if confidence > 70% and cooldown passed (5 seconds)
                            current_time = time.time()
                            last_save = self.save_cooldowns.get(category, 0)
                            if conf >= 0.70 and (current_time - last_save) > 5:
                                self.save_to_db(category, conf)
                                self.save_cooldowns[category] = current_time
            # Convert frame to PIL image for Tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            
            # Resize image to fit window while maintaining aspect ratio
            display_width = 800
            w, h = img.size
            aspect_ratio = h / w
            new_h = int(display_width * aspect_ratio)
            img = img.resize((display_width, new_h), Image.Resampling.LANCZOS)
            
            img_tk = ImageTk.PhotoImage(image=img)
            # Update Label in main thread
            self.after(0, self.update_video_label, img_tk)
    def update_video_label(self, img_tk):
        self.video_label.configure(image=img_tk, text="")
        self.video_label.image = img_tk
    def update_log(self, category):
        timestamp = time.strftime("%H:%M:%S")
        self.after(0, lambda: ctk.CTkLabel(
            self.history_scroll, 
            text=f"• {category} ({timestamp})",
            text_color=SOFT_WHITE,
            font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=10, pady=2))
    def save_to_db(self, category, conf):
        try:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("INSERT INTO detections (item_type, confidence_score, timestamp) VALUES (?, ?, ?)", 
                           (category, conf, timestamp))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Error saving to database: {e}")

    def show_history_window(self):
        # Create Toplevel window
        history_window = ctk.CTkToplevel(self)
        history_window.title("Recycling History - Last 10 Items")
        history_window.geometry("500x400")
        history_window.after(100, lambda: history_window.focus()) # Fix focus on Windows

        title_label = ctk.CTkLabel(history_window, text="Detection History", font=ctk.CTkFont(size=20, weight="bold"))
        title_label.pack(pady=20)

        history_scroll = ctk.CTkScrollableFrame(history_window, width=450, height=300)
        history_scroll.pack(padx=20, pady=10)

        # Header
        header_frame = ctk.CTkFrame(history_scroll, fg_color="transparent")
        header_frame.pack(fill="x", padx=10)
        ctk.CTkLabel(header_frame, text="Time", width=150, font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkLabel(header_frame, text="Item", width=200, font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkLabel(header_frame, text="Match %", width=80, font=ctk.CTkFont(weight="bold")).pack(side="left")

        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT timestamp, item_type, confidence_score FROM detections ORDER BY timestamp DESC LIMIT 10")
            rows = cursor.fetchall()
            conn.close()

            for ts, itype, conf in rows:
                # Format timestamp
                ts_short = ts.split(" ")[1] if " " in ts else ts
                
                row_frame = ctk.CTkFrame(history_scroll, fg_color="transparent")
                row_frame.pack(fill="x", padx=10, pady=2)
                
                ctk.CTkLabel(row_frame, text=ts_short, width=150).pack(side="left")
                ctk.CTkLabel(row_frame, text=itype, width=200).pack(side="left")
                ctk.CTkLabel(row_frame, text=f"{conf*100:.1f}%", width=80).pack(side="left")
                
        except Exception as e:
            ctk.CTkLabel(history_scroll, text=f"Error loading data: {e}").pack()

    def on_closing(self):
        self.running = False
        self.cap.release()
        self.destroy()
if __name__ == "__main__":
    app = RecycleVisionApp()
    app.mainloop()
