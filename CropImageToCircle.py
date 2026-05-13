"""
Face Circle Crop Tool
Chọn thư mục ảnh → crop tròn khuôn mặt, chuẩn hóa theo khoảng cách 2 mắt.
Requires: opencv-python, Pillow, tkinter
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import threading
from pathlib import Path


# ─── Cấu hình mặc định ───────────────────────────────────────────────────────
TARGET_EYE_DISTANCE = 80   # px khoảng cách 2 mắt sau khi chuẩn hóa
OUTPUT_SIZE         = 256  # px cạnh ảnh vuông đầu ra (crop tròn nội tiếp)
PADDING_RATIO       = 2.4  # bán kính crop = EYE_DIST * PADDING_RATIO
SUPPORTED_EXT       = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

# ─── Load cascades ────────────────────────────────────────────────────────────
DATA_DIR = cv2.data.haarcascades
FACE_CASCADE = cv2.CascadeClassifier(DATA_DIR + "haarcascade_frontalface_default.xml")
EYE_CASCADE  = cv2.CascadeClassifier(DATA_DIR + "haarcascade_eye.xml")


def detect_face_and_eyes(img_bgr):
    """
    Trả về (face_rect, left_eye_center, right_eye_center) hoặc None nếu không tìm thấy.
    face_rect = (x, y, w, h)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(40, 40), flags=cv2.CASCADE_SCALE_IMAGE
    )
    if len(faces) == 0:
        return None

    # Lấy khuôn mặt lớn nhất
    face = max(faces, key=lambda f: f[2] * f[3])
    fx, fy, fw, fh = face

    # Detect mắt trong vùng mặt (nửa trên)
    roi_gray = gray[fy: fy + fh // 2, fx: fx + fw]
    eyes = EYE_CASCADE.detectMultiScale(
        roi_gray, scaleFactor=1.1, minNeighbors=10,
        minSize=(15, 15)
    )

    if len(eyes) < 2:
        # Thử lại với minNeighbors thấp hơn
        eyes = EYE_CASCADE.detectMultiScale(
            roi_gray, scaleFactor=1.05, minNeighbors=4,
            minSize=(10, 10)
        )

    if len(eyes) < 2:
        # Fallback: ước tính vị trí mắt từ bounding box mặt
        eye_y = fy + int(fh * 0.35)
        left_eye  = (fx + int(fw * 0.30), eye_y)
        right_eye = (fx + int(fw * 0.70), eye_y)
        return face, left_eye, right_eye

    # Lấy 2 mắt có x khác nhau nhất
    eyes_sorted = sorted(eyes, key=lambda e: e[0])
    e1, e2 = eyes_sorted[0], eyes_sorted[-1]

    def eye_center(e, offset_x, offset_y):
        return (offset_x + e[0] + e[2] // 2,
                offset_y + e[1] + e[3] // 2)

    left_eye  = eye_center(e1, fx, fy)
    right_eye = eye_center(e2, fx, fy)

    return face, left_eye, right_eye


def crop_face_circle(img_pil, result, target_eye_dist, output_size, padding_ratio):
    """
    Crop tròn chuẩn hóa theo khoảng cách 2 mắt.
    Trả về PIL Image (RGBA) hoặc None.
    """
    _, left_eye, right_eye = result

    # Tính tâm giữa 2 mắt và khoảng cách
    cx = (left_eye[0] + right_eye[0]) / 2
    cy = (left_eye[1] + right_eye[1]) / 2
    eye_dist = np.hypot(right_eye[0] - left_eye[0],
                        right_eye[1] - left_eye[1])

    if eye_dist < 5:
        return None

    # Scale để khoảng cách mắt = target_eye_dist
    scale = target_eye_dist / eye_dist

    # Bán kính vùng crop (trong ảnh gốc)
    radius_orig = (output_size / 2) / scale

    # Kích thước cạnh hình vuông bao quanh tròn (trong ảnh gốc)
    side = int((output_size / scale) * padding_ratio)

    # Tâm hình vuông: mắt nằm ở 1/3 chiều dọc từ trên xuống
    # → tâm vòng tròn cần lùi xuống một đoạn = side/6 (= 1/3 - 1/2 = -1/6 tính từ giữa)
    circle_cy = cy + side / 6

    x1 = int(cx - side / 2)
    y1 = int(circle_cy - side / 2)
    x2 = x1 + side
    y2 = y1 + side

    # Pad nếu ra ngoài biên
    w, h = img_pil.size
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    if pad_l or pad_t or pad_r or pad_b:
        padded = Image.new("RGB", (w + pad_l + pad_r, h + pad_t + pad_b), (200, 200, 200))
        padded.paste(img_pil, (pad_l, pad_t))
        img_pil = padded
        x1 += pad_l; x2 += pad_l
        y1 += pad_t; y2 += pad_t

    cropped = img_pil.crop((x1, y1, x2, y2))
    cropped = cropped.resize((output_size, output_size), Image.LANCZOS)

    # Tạo mặt nạ tròn
    mask = Image.new("L", (output_size, output_size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((0, 0, output_size - 1, output_size - 1), fill=255)

    # Anti-alias mask
    mask_big = mask.resize((output_size * 4, output_size * 4), Image.LANCZOS)
    mask = mask_big.resize((output_size, output_size), Image.LANCZOS)

    result_img = Image.new("RGBA", (output_size, output_size), (0, 0, 0, 0))
    result_img.paste(cropped.convert("RGBA"), (0, 0))
    result_img.putalpha(mask)

    return result_img


def process_folder(input_dir, output_dir, target_eye_dist, output_size,
                   padding_ratio, log_fn, progress_fn, done_fn):
    """Xử lý toàn bộ thư mục trong thread riêng."""
    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in Path(input_dir).iterdir()
             if f.suffix.lower() in SUPPORTED_EXT]

    total = len(files)
    ok = skip = 0

    for i, fpath in enumerate(files):
        progress_fn(i + 1, total)
        try:
            img_bgr = cv2.imread(str(fpath))
            if img_bgr is None:
                log_fn(f"⚠ Không đọc được: {fpath.name}")
                skip += 1
                continue

            result = detect_face_and_eyes(img_bgr)
            if result is None:
                log_fn(f"⚠ Không tìm thấy mặt: {fpath.name}")
                skip += 1
                continue

            img_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            cropped = crop_face_circle(img_pil, result,
                                       target_eye_dist, output_size, padding_ratio)
            if cropped is None:
                log_fn(f"⚠ Crop thất bại: {fpath.name}")
                skip += 1
                continue

            out_name = fpath.stem + "_face.png"
            cropped.save(os.path.join(output_dir, out_name), "PNG")
            log_fn(f"✓ {fpath.name} → {out_name}")
            ok += 1

        except Exception as e:
            log_fn(f"✗ Lỗi {fpath.name}: {e}")
            skip += 1

    done_fn(ok, skip, total)


# ─── GUI ──────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🎭 Face Circle Crop — Chuẩn hóa khuôn mặt")
        self.geometry("680x560")
        self.resizable(True, True)
        self.configure(bg="#1e1e2e")
        self._build_ui()

    def _build_ui(self):
        BG   = "#1e1e2e"
        CARD = "#2a2a3e"
        ACC  = "#7c6af7"
        FG   = "#cdd6f4"
        FG2  = "#a6adc8"

        self.configure(bg=BG)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame",       background=CARD)
        style.configure("TLabel",       background=CARD, foreground=FG,  font=("Segoe UI", 10))
        style.configure("Header.TLabel",background=CARD, foreground=FG,  font=("Segoe UI", 11, "bold"))
        style.configure("Sub.TLabel",   background=CARD, foreground=FG2, font=("Segoe UI", 9))
        style.configure("TButton",      background=ACC,  foreground="white",
                        font=("Segoe UI", 10, "bold"), relief="flat", padding=6)
        style.map("TButton", background=[("active", "#6a58e0")])
        style.configure("TScale",       background=CARD, troughcolor="#3d3d5c")
        style.configure("TProgressbar", troughcolor="#3d3d5c", background=ACC)

        # ── Title ──
        tk.Label(self, text="Face Circle Crop", bg=BG, fg=FG,
                 font=("Segoe UI", 16, "bold")).pack(pady=(16, 2))
        tk.Label(self, text="Crop tròn chuẩn hóa theo khoảng cách 2 mắt",
                 bg=BG, fg=FG2, font=("Segoe UI", 9)).pack(pady=(0, 12))

        # ── Card: Thư mục ──
        card1 = ttk.Frame(self, padding=14)
        card1.pack(fill="x", padx=20, pady=4)

        ttk.Label(card1, text="📁  Thư mục nguồn", style="Header.TLabel").grid(
            row=0, column=0, sticky="w")
        self.var_input = tk.StringVar()
        tk.Entry(card1, textvariable=self.var_input, bg="#13131f", fg=FG,
                 insertbackground=FG, relief="flat", font=("Segoe UI", 9),
                 width=46).grid(row=1, column=0, padx=(0, 8), pady=4, sticky="ew")
        ttk.Button(card1, text="Chọn…", command=self._browse_input).grid(
            row=1, column=1)

        ttk.Label(card1, text="💾  Thư mục xuất", style="Header.TLabel").grid(
            row=2, column=0, sticky="w", pady=(8, 0))
        self.var_output = tk.StringVar()
        tk.Entry(card1, textvariable=self.var_output, bg="#13131f", fg=FG,
                 insertbackground=FG, relief="flat", font=("Segoe UI", 9),
                 width=46).grid(row=3, column=0, padx=(0, 8), pady=4, sticky="ew")
        ttk.Button(card1, text="Chọn…", command=self._browse_output).grid(
            row=3, column=1)
        card1.columnconfigure(0, weight=1)

        # ── Card: Tùy chỉnh ──
        card2 = ttk.Frame(self, padding=14)
        card2.pack(fill="x", padx=20, pady=4)

        def labeled_slider(parent, row, label, var, from_, to, resolution=1, unit="px"):
            ttk.Label(parent, text=label, style="Header.TLabel").grid(
                row=row*2, column=0, sticky="w")
            val_lbl = ttk.Label(parent, text=f"{var.get()}{unit}", style="Sub.TLabel", width=7)
            val_lbl.grid(row=row*2, column=1, sticky="e")
            sl = ttk.Scale(parent, from_=from_, to=to, variable=var, orient="horizontal",
                           command=lambda v: val_lbl.config(text=f"{round(float(v))}{unit}"))
            sl.grid(row=row*2+1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
            return sl

        self.var_eye  = tk.IntVar(value=TARGET_EYE_DISTANCE)
        self.var_size = tk.IntVar(value=OUTPUT_SIZE)
        self.var_pad  = tk.DoubleVar(value=PADDING_RATIO)

        labeled_slider(card2, 0, "Khoảng cách 2 mắt (chuẩn hóa)", self.var_eye, 40, 200)
        labeled_slider(card2, 1, "Kích thước ảnh xuất",            self.var_size, 64, 512)

        ttk.Label(card2, text="Padding xung quanh mặt", style="Header.TLabel").grid(
            row=4, column=0, sticky="w")
        pad_lbl = ttk.Label(card2, text=f"{PADDING_RATIO:.1f}×", style="Sub.TLabel", width=7)
        pad_lbl.grid(row=4, column=1, sticky="e")
        ttk.Scale(card2, from_=1.2, to=4.0, variable=self.var_pad, orient="horizontal",
                  command=lambda v: pad_lbl.config(text=f"{float(v):.1f}×")
                  ).grid(row=5, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        card2.columnconfigure(0, weight=1)

        # ── Nút xử lý ──
        self.btn_run = ttk.Button(self, text="▶  Bắt đầu xử lý", command=self._run)
        self.btn_run.pack(pady=10)

        # ── Progress ──
        self.progress = ttk.Progressbar(self, length=400, mode="determinate",
                                        style="TProgressbar")
        self.progress.pack(padx=20, fill="x")
        self.lbl_status = tk.Label(self, text="Sẵn sàng.", bg=BG, fg=FG2,
                                   font=("Segoe UI", 9))
        self.lbl_status.pack(pady=2)

        # ── Log ──
        log_frame = tk.Frame(self, bg=BG)
        log_frame.pack(fill="both", expand=True, padx=20, pady=(4, 14))
        self.log_box = tk.Text(log_frame, bg="#13131f", fg=FG2, relief="flat",
                               font=("Consolas", 8), height=7, wrap="none",
                               state="disabled", insertbackground=FG)
        sb_y = tk.Scrollbar(log_frame, command=self.log_box.yview, bg=CARD)
        self.log_box.configure(yscrollcommand=sb_y.set)
        sb_y.pack(side="right", fill="y")
        self.log_box.pack(fill="both", expand=True)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _browse_input(self):
        d = filedialog.askdirectory(title="Chọn thư mục ảnh nguồn")
        if d:
            self.var_input.set(d)
            if not self.var_output.get():
                self.var_output.set(os.path.join(d, "faces_cropped"))

    def _browse_output(self):
        d = filedialog.askdirectory(title="Chọn thư mục lưu kết quả")
        if d:
            self.var_output.set(d)

    def _log(self, msg):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _set_progress(self, done, total):
        self.progress["maximum"] = total
        self.progress["value"]   = done
        self.lbl_status.config(text=f"Đang xử lý: {done}/{total}…")
        self.update_idletasks()

    def _on_done(self, ok, skip, total):
        self.btn_run.configure(state="normal")
        self.lbl_status.config(
            text=f"Hoàn tất: {ok} thành công, {skip} bỏ qua / tổng {total} ảnh.")
        messagebox.showinfo(
            "Hoàn tất",
            f"✅ Đã crop {ok}/{total} ảnh thành công.\n"
            f"⚠ Bỏ qua {skip} ảnh (không tìm thấy mặt hoặc lỗi).\n\n"
            f"Kết quả lưu tại:\n{self.var_output.get()}"
        )

    def _run(self):
        input_dir  = self.var_input.get().strip()
        output_dir = self.var_output.get().strip()

        if not input_dir or not os.path.isdir(input_dir):
            messagebox.showerror("Lỗi", "Vui lòng chọn thư mục nguồn hợp lệ.")
            return
        if not output_dir:
            messagebox.showerror("Lỗi", "Vui lòng chọn thư mục lưu kết quả.")
            return

        self.btn_run.configure(state="disabled")
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")
        self.progress["value"] = 0

        t = threading.Thread(
            target=process_folder,
            args=(
                input_dir, output_dir,
                self.var_eye.get(), self.var_size.get(), self.var_pad.get(),
                lambda m: self.after(0, self._log, m),
                lambda d, t: self.after(0, self._set_progress, d, t),
                lambda ok, sk, tot: self.after(0, self._on_done, ok, sk, tot),
            ),
            daemon=True,
        )
        t.start()


if __name__ == "__main__":
    app = App()
    app.mainloop()
