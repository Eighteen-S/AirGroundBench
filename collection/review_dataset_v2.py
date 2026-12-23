import argparse
import csv
import os
import shutil
import sys
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path

try:
    from PIL import Image, ImageTk, ImageOps
    HAS_PIL = True
except Exception:
    HAS_PIL = False


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class SampleItem:
    parent: Path
    uav_rgb: Path
    ugv_rgb: Path
    uav_depth: Path | None
    ugv_depth: Path | None
    uav_seg: Path | None
    ugv_seg: Path | None

    def all_paths(self):
        paths = [self.uav_rgb, self.ugv_rgb, self.uav_depth, self.ugv_depth, self.uav_seg, self.ugv_seg]
        return [p for p in paths if p is not None]


def iter_pair_parents(root: Path, uav_name: str, ugv_name: str):
    for cur_dir, dirnames, _ in os.walk(root):
        cur = Path(cur_dir)
        if uav_name in dirnames and ugv_name in dirnames:
            yield cur, cur / uav_name, cur / ugv_name
            dirnames[:] = [d for d in dirnames if d not in (uav_name, ugv_name)]


def list_v7_items(root: Path, uav_name: str, ugv_name: str,
                  rgb_name: str, depth_name: str, seg_name: str):
    items = []
    missing = []
    for parent, uav_dir, ugv_dir in iter_pair_parents(root, uav_name, ugv_name):
        uav_rgb_dir = uav_dir / rgb_name
        ugv_rgb_dir = ugv_dir / rgb_name
        if not uav_rgb_dir.exists() or not ugv_rgb_dir.exists():
            continue

        uav_depth_dir = uav_dir / depth_name
        ugv_depth_dir = ugv_dir / depth_name
        uav_seg_dir = uav_dir / seg_name
        ugv_seg_dir = ugv_dir / seg_name

        uav_rgb = {p.name: p for p in uav_rgb_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        ugv_rgb = {p.name: p for p in ugv_rgb_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}

        for name, uav_rgb_path in sorted(uav_rgb.items()):
            ugv_rgb_path = ugv_rgb.get(name)
            if ugv_rgb_path is None:
                missing.append(uav_rgb_path)
                continue

            uav_depth_path = uav_depth_dir / name if uav_depth_dir.exists() else None
            ugv_depth_path = ugv_depth_dir / name if ugv_depth_dir.exists() else None
            uav_seg_path = uav_seg_dir / name if uav_seg_dir.exists() else None
            ugv_seg_path = ugv_seg_dir / name if ugv_seg_dir.exists() else None

            items.append(
                SampleItem(
                    parent=parent,
                    uav_rgb=uav_rgb_path,
                    ugv_rgb=ugv_rgb_path,
                    uav_depth=uav_depth_path,
                    ugv_depth=ugv_depth_path,
                    uav_seg=uav_seg_path,
                    ugv_seg=ugv_seg_path,
                )
            )
    return items, missing


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_image(path: Path | None, max_w: int, max_h: int):
    if path is None or not path.exists():
        img = tk.PhotoImage(width=8, height=8)
        img.put("gray", to=(0, 0, 8, 8))
        return img
    if HAS_PIL:
        img = Image.open(path)
        if img.mode in ("I;16", "I"):
            if img.mode == "I;16":
                img = img.convert("I")
            lut = [i // 256 for i in range(65536)]
            img = img.point(lut, mode="L")
            img = ImageOps.autocontrast(img)
        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGB")
        img.thumbnail((max_w, max_h))
        return ImageTk.PhotoImage(img)
    img = tk.PhotoImage(file=str(path))
    w, h = img.width(), img.height()
    scale = max(w / max_w, h / max_h, 1.0)
    subsample = int(scale + 0.999)
    if subsample > 1:
        img = img.subsample(subsample, subsample)
    return img


def open_log(path: Path):
    exists = path.exists()
    f = path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if not exists:
        writer.writerow([
            "time",
            "action",
            "uav_rgb",
            "ugv_rgb",
            "uav_depth",
            "ugv_depth",
            "uav_seg",
            "ugv_seg",
        ])
    return f, writer


def load_processed(log_path: Path):
    processed = set()
    if not log_path.exists():
        return processed
    with log_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pa = row.get("uav_rgb") or ""
            pb = row.get("ugv_rgb") or ""
            if pa:
                processed.add(pa)
            if pb:
                processed.add(pb)
    return processed


class ReviewApp:
    def __init__(self, root, items, log_writer, root_display, labels):
        self.root = root
        self.items = items
        self.log_writer = log_writer
        self.root_display = root_display
        self.labels = labels
        self.index = 0
        self.history = []

        self.title = tk.Label(root, text="", anchor="w")
        self.title.pack(fill="x")

        self.frame = tk.Frame(root)
        self.frame.pack(fill="both", expand=True)

        self.left_panel = tk.Frame(self.frame)
        self.left_panel.pack(side="left", expand=True, fill="both")
        self.right_panel = tk.Frame(self.frame)
        self.right_panel.pack(side="right", expand=True, fill="both")

        self.left_content = tk.Frame(self.left_panel)
        self.left_content.pack(expand=True, anchor="center")
        self.right_content = tk.Frame(self.right_panel)
        self.right_content.pack(expand=True, anchor="center")

        self.left_title = tk.Label(self.left_content, text=labels[0], font=("Microsoft YaHei", 20, "bold"))
        self.left_title.pack(side="top", pady=(4, 2))
        self.right_title = tk.Label(self.right_content, text=labels[1], font=("Microsoft YaHei", 20, "bold"))
        self.right_title.pack(side="top", pady=(4, 2))

        self.left_rgb = tk.Label(self.left_content)
        self.left_rgb.pack(side="top")
        self.right_rgb = tk.Label(self.right_content)
        self.right_rgb.pack(side="top")

        self.left_lower = tk.Frame(self.left_content)
        self.left_lower.pack(side="top", pady=(4, 8))
        self.left_depth = tk.Label(self.left_lower)
        self.left_depth.pack(side="left", padx=6)
        self.left_seg = tk.Label(self.left_lower)
        self.left_seg.pack(side="left", padx=6)

        self.right_lower = tk.Frame(self.right_content)
        self.right_lower.pack(side="top", pady=(4, 8))
        self.right_depth = tk.Label(self.right_lower)
        self.right_depth.pack(side="left", padx=6)
        self.right_seg = tk.Label(self.right_lower)
        self.right_seg.pack(side="left", padx=6)

        self.status_bar = tk.Frame(
            root,
            bg="#EEF3F9",
            highlightbackground="#C0CCDD",
            highlightthickness=1,
        )
        self.status_bar.pack(fill="x", padx=6, pady=8)
        for i in range(7):
            self.status_bar.grid_columnconfigure(i, weight=1)

        self.badges = []
        badge_specs = [
            ("1", "S级", "#2E7D32"),
            ("2", "A级", "#1976D2"),
            ("3", "B级", "#F57C00"),
            ("4", "C级", "#C62828"),
            ("U", "撤销", "#455A64"),
            ("← →", "上一张/下一张", "#5E35B1"),
            ("Q", "退出", "#455A64"),
        ]
        for idx, (key, label, color) in enumerate(badge_specs):
            holder = tk.Frame(self.status_bar, bg="#EEF3F9")
            holder.grid(row=0, column=idx, padx=6, pady=10, sticky="ew")
            badge = tk.Label(
                holder,
                text=key,
                bg=color,
                fg="white",
                font=("Microsoft YaHei", 11, "bold"),
                padx=10,
                pady=4,
            )
            badge.pack(side="top", pady=(0, 3))
            txt = tk.Label(
                holder,
                text=label,
                bg="#EEF3F9",
                fg="#1F2A44",
                font=("Microsoft YaHei", 10),
            )
            txt.pack(side="top")
            self.badges.append((badge, txt))

        self.status_text = tk.Label(
            self.status_bar,
            text="",
            anchor="w",
            bg="#EEF3F9",
            fg="#1F2A44",
            font=("Microsoft YaHei", 10),
            padx=6,
            pady=2,
        )
        self.status_text.grid(row=1, column=0, columnspan=7, sticky="ew", padx=6, pady=(0, 6))

        self._bind_keys()
        self._show_current()

    def _bind_keys(self):
        self.root.bind("1", lambda _e: self.rate("S"))
        self.root.bind("2", lambda _e: self.rate("A"))
        self.root.bind("3", lambda _e: self.rate("B"))
        self.root.bind("4", lambda _e: self.rate("C"))
        self.root.bind("u", lambda _e: self.undo())
        self.root.bind("<Left>", lambda _e: self.prev())
        self.root.bind("<Right>", lambda _e: self.next())
        self.root.bind("q", lambda _e: self.quit())

    def _set_title(self, text):
        self.title.config(text=text)

    def _set_status(self, text):
        self.status_text.config(text=text)

    def _item_exists(self, item):
        return item.uav_rgb.exists() and item.ugv_rgb.exists()

    def _visible_total(self):
        return sum(1 for it in self.items if self._item_exists(it))

    def _show_current(self):
        if not self.items:
            self._set_title("No images to review.")
            self._set_status("q to quit")
            return

        while self.index < len(self.items):
            item = self.items[self.index]
            if self._item_exists(item):
                break
            self.index += 1

        if self.index >= len(self.items):
            self._set_title("No images to review.")
            self._set_status("q to quit")
            return

        if self.index < 0:
            self.index = 0
        if self.index >= len(self.items):
            self.index = len(self.items) - 1
        item = self.items[self.index]

        w = max(self.root.winfo_width(), 1400)
        h = max(self.root.winfo_height(), 900)
        col_w = int(w * 0.48)
        rgb_h = int(h * 0.55)
        small_w = int(col_w * 0.48)
        small_h = int(h * 0.25)

        img_uav_rgb = load_image(item.uav_rgb, col_w, rgb_h)
        img_ugv_rgb = load_image(item.ugv_rgb, col_w, rgb_h)
        img_uav_depth = load_image(item.uav_depth, small_w, small_h)
        img_uav_seg = load_image(item.uav_seg, small_w, small_h)
        img_ugv_depth = load_image(item.ugv_depth, small_w, small_h)
        img_ugv_seg = load_image(item.ugv_seg, small_w, small_h)

        self.left_rgb.configure(image=img_uav_rgb, text="")
        self.right_rgb.configure(image=img_ugv_rgb, text="")
        self.left_depth.configure(image=img_uav_depth, text="")
        self.left_seg.configure(image=img_uav_seg, text="")
        self.right_depth.configure(image=img_ugv_depth, text="")
        self.right_seg.configure(image=img_ugv_seg, text="")

        self.left_rgb.image = img_uav_rgb
        self.right_rgb.image = img_ugv_rgb
        self.left_depth.image = img_uav_depth
        self.left_seg.image = img_uav_seg
        self.right_depth.image = img_ugv_depth
        self.right_seg.image = img_ugv_seg

        total = self._visible_total()
        title = f"{self.index + 1}/{total}  {self.root_display} | {item.uav_rgb.name}"
        self._set_title(title)
        self._set_status("提示：按键说明在上方彩色按钮中显示。")

    def _log(self, action, item):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        self.log_writer.writerow([
            ts,
            action,
            str(item.uav_rgb),
            str(item.ugv_rgb),
            str(item.uav_depth) if item.uav_depth else "",
            str(item.ugv_depth) if item.ugv_depth else "",
            str(item.uav_seg) if item.uav_seg else "",
            str(item.ugv_seg) if item.ugv_seg else "",
        ])

    def rate(self, grade):
        item = self.items[self.index]
        moved = self._rate_item(item, grade)
        self._log(f"rate_{grade}", item)
        self.history.append(("rate", item, moved))
        self.next()

    def _rate_item(self, item, grade):
        moved = []
        for p in item.all_paths():
            if p is None or not p.exists():
                continue
            base_dir = p.parent.parent
            dest_root = base_dir.parent / f"{base_dir.name}_{grade}"
            dest = dest_root / p.parent.name
            ensure_dir(dest)
            new_p = dest / p.name
            shutil.move(str(p), str(new_p))
            moved.append((new_p, p))
        return moved

    def undo(self):
        if not self.history:
            return
        action, _item, moved = self.history.pop()
        if action != "rate":
            self._set_status("上一次操作不可撤销。")
            return
        if moved:
            for new_p, old_p in moved:
                if new_p.exists():
                    shutil.move(str(new_p), str(old_p))
        if self.index > 0:
            self.index -= 1
        self._set_status("撤销成功。")
        self._show_current()

    def next(self):
        if self.index < len(self.items) - 1:
            self.index += 1
        self._show_current()

    def prev(self):
        if self.index <= 0:
            self._show_current()
            return
        idx = self.index - 1
        while idx >= 0:
            item = self.items[idx]
            if self._item_exists(item):
                self.index = idx
                break
            idx -= 1
        self._show_current()

    def quit(self):
        self.root.quit()


def main():
    parser = argparse.ArgumentParser(description="Review tool for v7 dataset layout.")
    parser.add_argument("--root", default="data/collection/CityEnviron", help="Dataset root to scan.")
    parser.add_argument("--pair-dirs", default="UAV,UGV", help="Vehicle folders, comma-separated.")
    parser.add_argument("--rgb-dir", default="rgb", help="RGB subfolder name.")
    parser.add_argument("--depth-dir", default="depth", help="Depth subfolder name.")
    parser.add_argument("--seg-dir", default="seg", help="Segmentation subfolder name.")
    parser.add_argument("--resume", action="store_true", help="Skip already-logged items.")
    parser.add_argument("--log", default="logs/collection/review.csv", help="CSV log path.")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[ERROR] root not found: {root}")
        return 1

    uav_name, ugv_name = [s.strip() for s in args.pair_dirs.split(",")]
    items, missing = list_v7_items(root, uav_name, ugv_name, args.rgb_dir, args.depth_dir, args.seg_dir)
    if not items:
        print("[ERROR] No paired samples found.")
        return 1

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    processed = load_processed(log_path) if args.resume else set()
    if processed:
        items = [i for i in items if str(i.uav_rgb) not in processed]

    log_file, writer = open_log(log_path)

    root_tk = tk.Tk()
    root_tk.geometry("1500x980")
    app = ReviewApp(root_tk, items, writer, str(root), (uav_name, ugv_name))

    def on_close():
        root_tk.quit()

    root_tk.protocol("WM_DELETE_WINDOW", on_close)
    root_tk.mainloop()
    log_file.close()
    if missing:
        print(f"[WARN] Missing pairs: {len(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
