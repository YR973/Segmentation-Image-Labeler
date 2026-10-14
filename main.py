import sys
import os
import json
from dataclasses import dataclass
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import (
    QImage, QPixmap, QPainter, QColor, QPen, QAction
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QToolBar,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QSlider, QComboBox,
    QMessageBox, QCheckBox
)

# ---------------------- Label configuration ---------------------- #

@dataclass
class ClassLabel:
    id: int
    name: str
    color: QColor  # for overlay / preview


CLASS_MAP = {
    0:  ClassLabel(0,  "background",               QColor(0,   0,   0,   0)),
    1:  ClassLabel(1,  "tooth",                    QColor(220, 20,  60,  120)),  # crimson
    2:  ClassLabel(2,  "canal",                    QColor(0,   180, 0,   120)),  # green
    3:  ClassLabel(3,  "caries",                   QColor(30,  144, 255, 120)),  # blue
    4:  ClassLabel(4,  "periapical lesion",        QColor(255, 215, 0,   120)),  # gold
    5:  ClassLabel(5,  "gutta-percha",             QColor(138, 43,  226, 120)),  # violet
    6:  ClassLabel(6,  "lamina dura change",       QColor(0,   206, 209, 120)),  # turquoise
    7:  ClassLabel(7,  "crown",                    QColor(245, 245, 245, 120)),  # off-white
    8:  ClassLabel(8,  "filling",                  QColor(255, 140, 0,   120)),  # orange
    9:  ClassLabel(9,  "secondary caries",         QColor(199, 21,  133, 120)),  # magenta-red
    10: ClassLabel(10, "impacted",                 QColor(85,  107, 47,  120)),  # olive
    11: ClassLabel(11, "fracture",                 QColor(0,   0,   0,   200)),  # black (edge contrast)
    12: ClassLabel(12, "mental foramen",           QColor(0,   191, 255, 120)),  # sky blue
    13: ClassLabel(13, "sinus",                    QColor(64,  224, 208, 120)),  # aqua
    14: ClassLabel(14, "inferior alveolar nerve",  QColor(255, 0,   255, 120)),  # pure magenta
    15: ClassLabel(15, "recession",                QColor(160, 82,  45,  120)),  # brown
    16: ClassLabel(16, "fiber post",               QColor(72,  61,  139, 120)),  # slate blue
    17: ClassLabel(17, "metal post",               QColor(192, 192, 192, 120)),  # silver
    18: ClassLabel(18, "open margin",              QColor(255, 20,  147, 120)),  # deep pink
    19: ClassLabel(19, "broken file",              QColor(0,   255, 255, 180)),  # neon cyan
}

VALID_IDS = set(CLASS_MAP.keys())


# ---------------------- UNet Model for Pseudo Labeling ---------------------- #

class SMP_UNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.model = smp.Unet(
            encoder_name="efficientnet-b2",  # must match training
            encoder_weights=None,            # None for inference
            in_channels=1,
            classes=num_classes,
        )

    def forward(self, x):
        return self.model(x)

class PseudoLabeler:
    """Helper class to generate pseudo labels using a PyTorch UNet model."""

    def __init__(self):
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = None

    def load_model(self, path: str, num_classes: int = 20):
        """Load a PyTorch model from file."""
        try:
            self.model = smp.Unet(
                encoder_name="efficientnet-b2",   # MUST match training
                encoder_weights=None,
                in_channels=1,
                classes=num_classes,
            ).to(self.device)

            state_dict = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state_dict)

            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            self.model_path = None
            return False

    def generate_pseudo_mask(self, gray_img: np.ndarray, confidence_threshold: float = 0.5):
        """
        Generate pseudo mask from grayscale image.

        Args:
            gray_img: grayscale image (H, W) uint8
            confidence_threshold: minimum confidence for predictions (0.0-1.0)

        Returns:
            mask: predicted mask (H, W) uint8, or None if model not loaded
            confidences: confidence map (H, W) float32, or None
        """
        if self.model is None:
            return None, None

        try:
            # Prepare input
            img_normalized = gray_img.astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_normalized).unsqueeze(0).unsqueeze(0).to(self.device)

            # Inference
            with torch.no_grad():
                logits = self.model(img_tensor)  # (1, num_classes, H, W)
                probs = torch.softmax(logits, dim=1)  # Convert to probabilities
                confidences, predictions = torch.max(probs, dim=1)  # Get max prob and class

            # Convert to numpy
            mask = predictions.squeeze().cpu().numpy().astype(np.uint8)
            confidence_map = confidences.squeeze().cpu().numpy().astype(np.float32)

            # Apply confidence threshold
            mask[confidence_map < confidence_threshold] = 0

            return mask, confidence_map

        except Exception as e:
            print(f"Error generating pseudo mask: {e}")
            return None, None

    def is_loaded(self):
        """Check if model is loaded."""
        return self.model is not None


# ---------------------- Canvas widget ---------------------- #

class LabelCanvas(QWidget):

    def get_per_class_masks(self):
        """Return dict of class_id -> binary mask (uint8, 0 or 255) for all classes."""
        h, w = self.mask.shape
        out = {}
        for cid in sorted(CLASS_MAP.keys()):
            layer = np.zeros((h, w), dtype=np.uint8)
            layer[self.mask == cid] = 255
            out[cid] = layer
        return out

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setMinimumSize(512, 512)

        self.image = None          # QImage 512x512
        self.gray_img = None       # numpy grayscale 512x512
        self.mask = None           # numpy uint8 512x512

        self.current_class_id = 1
        self.current_tool = "polygon"   # polygon, brush, pan

        self.mask_opacity = 0.5

        # polygon
        self.current_polygon = []       # list[QPointF]
        self.polygons = []              # polygons for JSON

        # undo / redo (for mask)
        self.undo_stack = []
        self.redo_stack = []
        self._operation_active = False
        self._mask_before_operation = None

        # brush
        self.brush_radius = 6
        self.brush_drawing = False
        self.brush_erasing = False

        # pan / zoom
        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.panning = False
        self._last_mouse_pos = None

        # edge detection
        self.edge_snap_enabled = False
        self.edge_map = None           # pre-computed edge map
        self.edge_strength = 30        # sensitivity (lower = stronger edges)

    # ---------------------- Image loading ---------------------- #

    def load_image(self, path: str):
        """Load base image (and reset mask/polygons)."""
        pil_img = Image.open(path).convert("RGB")
        pil_img = pil_img.resize((512, 512), Image.BILINEAR)

        self.image = self.pil_to_qimage(pil_img)
        self.gray_img = np.array(pil_img.convert("L"), dtype=np.uint8)
        self.mask = np.zeros((512, 512), dtype=np.uint8)

        self.polygons = []
        self.current_polygon = []

        self.undo_stack.clear()
        self.redo_stack.clear()

        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0

        # compute edge map for edge snapping
        self.compute_edge_map()

        self.update()

    def pil_to_qimage(self, img: Image.Image) -> QImage:
        arr = np.array(img)
        h, w, ch = arr.shape
        bytes_per_line = ch * w
        return QImage(arr.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()

    # allow main window to inject an existing mask & polygons
    def set_mask_and_polygons(self, mask: np.ndarray | None, polygons: list | None):
        if mask is not None:
            if mask.shape != (512, 512):
                mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
            self.mask = mask.astype(np.uint8)
        else:
            self.mask = np.zeros((512, 512), dtype=np.uint8)

        self.polygons = polygons if polygons is not None else []
        self.current_polygon = []
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.update()

    # ---------------------- Undo / redo ---------------------- #

    def push_undo(self):
        if self.mask is not None:
            self.undo_stack.append(self.mask.copy())
            self.redo_stack.clear()

    def undo(self):
        """Undo for mask; polygon points are handled in MainWindow."""
        if not self.undo_stack:
            return
        self.redo_stack.append(self.mask.copy())
        self.mask = self.undo_stack.pop()
        self.update()

    def redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append(self.mask.copy())
        self.mask = self.redo_stack.pop()
        self.update()

    # ---------------------- Painting ---------------------- #

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(25, 25, 25))

        if self.image is None:
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "Open an image…")
            return

        painter.setRenderHint(QPainter.Antialiasing, True)

        # pan / zoom
        painter.translate(self.offset_x, self.offset_y)
        painter.scale(self.scale, self.scale)

        # base image
        painter.drawPixmap(0, 0, QPixmap.fromImage(self.image))

        # overlay mask
        if self.mask is not None and self.mask_opacity > 0:
            h, w = self.mask.shape
            overlay_np = np.zeros((h, w, 4), dtype=np.uint8)

            for cid, label in CLASS_MAP.items():
                if cid == 0:
                    continue
                mask_bits = (self.mask == cid)
                if not np.any(mask_bits):
                    continue

                col = QColor(label.color)
                col.setAlpha(int(col.alpha() * self.mask_opacity))

                overlay_np[mask_bits, 0] = col.red()
                overlay_np[mask_bits, 1] = col.green()
                overlay_np[mask_bits, 2] = col.blue()
                overlay_np[mask_bits, 3] = col.alpha()

            overlay = QImage(
                overlay_np.data,
                w, h,
                overlay_np.strides[0],
                QImage.Format_RGBA8888,
            )
            painter.drawImage(0, 0, overlay)

        # current polygon
        if self.current_polygon:
            pen = QPen(Qt.white)
            pen.setWidth(2)
            painter.setPen(pen)
            for i in range(len(self.current_polygon) - 1):
                painter.drawLine(self.current_polygon[i], self.current_polygon[i + 1])
            for p in self.current_polygon:
                painter.drawEllipse(p, 3, 3)

    # ---------------------- Tool helpers ---------------------- #

    def set_tool(self, tool: str):
        self.current_tool = tool

    def set_class_id(self, cid: int):
        if cid in VALID_IDS:
            self.current_class_id = cid

    def set_mask_opacity(self, value: int):
        self.mask_opacity = value / 100.0
        self.update()

    def set_brush_radius(self, value: int):
        self.brush_radius = int(max(1, value))

    def set_zoom_percent(self, value: int):
        # value is 20..500 (%)
        self.scale = float(np.clip(value / 100.0, 0.2, 5.0))
        self.update()

    # ---------------------- Edge detection ---------------------- #

    def compute_edge_map(self):
        """Compute edge map using Canny edge detection."""
        if self.gray_img is None:
            self.edge_map = None
            return

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(self.gray_img, (5, 5), 1.0)

        # Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)

        # Dilate edges slightly to make them easier to snap to
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        self.edge_map = edges

    def set_edge_snap_enabled(self, enabled: bool):
        """Enable or disable edge snapping."""
        self.edge_snap_enabled = enabled

    def snap_to_edge(self, x: float, y: float, search_radius: int = 10) -> tuple:
        """
        Snap a point to the nearest edge if edge snapping is enabled.
        Returns the snapped (x, y) coordinates.
        """
        if not self.edge_snap_enabled or self.edge_map is None:
            return x, y

        cx, cy = int(x), int(y)

        # Check if point is already on or near an edge
        if 0 <= cx < 512 and 0 <= cy < 512:
            # Define search region
            x_min = max(0, cx - search_radius)
            x_max = min(511, cx + search_radius)
            y_min = max(0, cy - search_radius)
            y_max = min(511, cy + search_radius)

            # Extract region
            region = self.edge_map[y_min:y_max+1, x_min:x_max+1]

            # Find edge pixels in the region
            edge_pixels = np.argwhere(region > 0)

            if len(edge_pixels) > 0:
                # Calculate distances to all edge pixels
                distances = np.sqrt(
                    (edge_pixels[:, 1] + x_min - cx) ** 2 +
                    (edge_pixels[:, 0] + y_min - cy) ** 2
                )

                # Find closest edge pixel
                min_idx = np.argmin(distances)
                min_dist = distances[min_idx]

                # Only snap if edge is within the search radius
                if min_dist <= search_radius:
                    edge_y, edge_x = edge_pixels[min_idx]
                    return float(edge_x + x_min), float(edge_y + y_min)

        return x, y

    def snap_polygon_to_edges(self):
        """Snap all vertices of the current polygon to nearby edges."""
        if not self.current_polygon or not self.edge_snap_enabled or self.edge_map is None:
            return

        snapped_polygon = []
        for point in self.current_polygon:
            snapped_x, snapped_y = self.snap_to_edge(point.x(), point.y(), search_radius=15)
            snapped_polygon.append(QPointF(snapped_x, snapped_y))

        self.current_polygon = snapped_polygon

    def refine_mask_edges(self):
        """
        Refine the edges of the mask by aligning them with detected edges.
        This is applied after brush strokes are complete.
        """
        if self.mask is None or self.edge_map is None or not self.edge_snap_enabled:
            return

        if self._mask_before_operation is None:
            return

        # Find the newly painted regions (difference between current and before)
        diff = (self.mask != self._mask_before_operation)

        if not np.any(diff):
            return

        # Get the boundary of the newly painted regions
        # Find contours of the changed regions
        changed_mask = np.array(diff, dtype=np.uint8) * 255
        contours, _ = cv2.findContours(changed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            return

        # For each contour, snap boundary points to edges
        for contour in contours:
            if len(contour) < 3:
                continue

            # Get the class ID for this region (from current mask)
            points = contour.reshape(-1, 2)
            if len(points) == 0:
                continue

            # Sample a point to get the class ID
            sample_point = points[0]
            px, py = int(sample_point[0]), int(sample_point[1])
            if 0 <= px < 512 and 0 <= py < 512:
                class_id = self.mask[py, px]

                # Snap contour points to edges
                snapped_points = []
                for point in points:
                    x, y = float(point[0]), float(point[1])
                    snapped_x, snapped_y = self.snap_to_edge(x, y, search_radius=10)
                    snapped_points.append([int(snapped_x), int(snapped_y)])

                # Redraw the refined contour
                if len(snapped_points) >= 3:
                    snapped_points = np.array(snapped_points, dtype=np.int32)
                    # Clear the old region first
                    cv2.fillPoly(self.mask, [contour], 0)
                    # Fill with the refined contour
                    cv2.fillPoly(self.mask, [snapped_points.reshape((-1, 1, 2))], int(class_id))

    # ---------------------- Coordinate mapping ---------------------- #

    def screen_to_image(self, pos):
        x = (pos.x() - self.offset_x) / self.scale
        y = (pos.y() - self.offset_y) / self.scale
        return x, y

    # ---------------------- Mouse events ---------------------- #

    def mousePressEvent(self, event):
        if self.image is None:
            return

        pos = event.position().toPoint()

        # panning
        if self.current_tool == "pan" or event.button() == Qt.MiddleButton:
            self.panning = True
            self._last_mouse_pos = pos
            return

        x, y = self.screen_to_image(pos)
        if not (0 <= x < 512 and 0 <= y < 512):
            return

        # polygon: left click = add point, right click = close polygon
        if self.current_tool == "polygon":
            if event.button() == Qt.LeftButton:
                self.current_polygon.append(QPointF(x, y))
                self.update()
            elif event.button() == Qt.RightButton:
                if len(self.current_polygon) >= 3:
                    self._operation_active = True
                    self._mask_before_operation = self.mask.copy()
                    # Apply edge snapping to polygon vertices if enabled
                    if self.edge_snap_enabled:
                        self.snap_polygon_to_edges()
                    self.commit_polygon()
                    self.finish_operation()
                self.current_polygon = []
                self.update()
            return

        # brush
        if self.current_tool == "brush" and event.button() in (Qt.LeftButton, Qt.RightButton):
            self._operation_active = True
            self._mask_before_operation = self.mask.copy()
            self.brush_drawing = True
            self.brush_erasing = (event.button() == Qt.RightButton)
            self.apply_brush(x, y)
            self.update()
            return

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()

        if self.panning and self._last_mouse_pos is not None:
            delta = pos - self._last_mouse_pos
            self.offset_x += delta.x()
            self.offset_y += delta.y()
            self._last_mouse_pos = pos
            self.update()
            return

        if self.current_tool == "brush" and self.brush_drawing:
            x, y = self.screen_to_image(pos)
            if 0 <= x < 512 and 0 <= y < 512:
                self.apply_brush(x, y)
                self.update()

    def mouseReleaseEvent(self, event):
        if self.current_tool == "pan":
            self.panning = False
            self._last_mouse_pos = None

        if self.current_tool == "brush" and self.brush_drawing:
            self.brush_drawing = False
            # Apply edge snapping to brush strokes if enabled
            if self.edge_snap_enabled:
                self.refine_mask_edges()
            self.finish_operation()
            self.update()

        if event.button() == Qt.MiddleButton:
            self.panning = False
            self._last_mouse_pos = None

    def mouseDoubleClickEvent(self, event):
        pass

    def wheelEvent(self, event):
        # Disable scroll zoom completely (zoom is controlled by slider)
        event.ignore()
        return

    # ---------------------- Drawing ops ---------------------- #

    def finish_operation(self):
        if self._operation_active and self._mask_before_operation is not None:
            self.undo_stack.append(self._mask_before_operation.copy())
            self.redo_stack.clear()
        self._operation_active = False
        self._mask_before_operation = None

    def apply_brush(self, x, y):
        if self.mask is None:
            return

        cx, cy = int(x), int(y)
        r = int(self.brush_radius)

        yy, xx = np.ogrid[-r:r+1, -r:r+1]
        circle = (xx * xx + yy * yy) <= r * r

        x_min = max(0, cx - r)
        x_max = min(511, cx + r)
        y_min = max(0, cy - r)
        y_max = min(511, cy + r)

        region = self.mask[y_min:y_max+1, x_min:x_max+1]
        sub = circle[
            (y_min - cy + r):(y_max - cy + r + 1),
            (x_min - cx + r):(x_max - cx + r + 1),
        ]

        if self.brush_erasing:
            region[sub] = 0
        else:
            region[sub] = self.current_class_id

    def commit_polygon(self):
        if self.mask is None or not self.current_polygon:
            return

        pts = np.array([[p.x(), p.y()] for p in self.current_polygon], dtype=np.int32)
        pts = np.clip(pts, 0, 511)
        cv2.fillPoly(self.mask, [pts.reshape((-1, 1, 2))], int(self.current_class_id))

        class_label = CLASS_MAP[self.current_class_id]
        self.polygons.append({
            "class_id": int(self.current_class_id),
            "label": class_label.name,
            "points": pts.tolist()
        })

    # ---------------------- Mask operations ---------------------- #

    def reset_mask(self):
        """Reset the current mask to all zeros."""
        if self.mask is not None:
            self.push_undo()
            self.mask = np.zeros((512, 512), dtype=np.uint8)
            self.update()

    # ---------------------- Export helpers ---------------------- #

    def get_mask_uint8(self):
        m = self.mask.copy().astype(np.uint8)
        m[~np.isin(m, list(VALID_IDS))] = 0
        return m

    def get_json(self, image_filename: str):
        return {
            "image": image_filename,
            "width": 512,
            "height": 512,
            "polygons": self.polygons,
        }

    def get_colored_mask(self):
        """Return RGB preview mask with class colors."""
        h, w = self.mask.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)

        for cid, label in CLASS_MAP.items():
            if cid == 0:
                continue
            rgb[self.mask == cid] = (
                label.color.red(),
                label.color.green(),
                label.color.blue(),
            )

        return rgb


# ---------------------- Main window ---------------------- #

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Dental Mask Labeler (PySide6)")
        self.canvas = LabelCanvas(self)

        # Use the program/script directory, not the image directory
        self.base_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
        self.current_base_name = None

        # folder / image list for navigation
        self.image_folder = None
        self.image_files = []   # list of filenames in folder
        self.current_index = -1

        # Pseudo labeler
        self.pseudo_labeler = PseudoLabeler()
        self.auto_generate_pseudo = False
        self.pseudo_confidence_threshold = 0.5

        # UI refs
        self.zoom_slider = None
        self.zoom_label = None
        self.brush_slider = None
        self.brush_label = None
        self.confidence_slider = None
        self.confidence_label = None

        self.init_ui()

    def init_ui(self):
        central = QWidget()
        main_layout = QHBoxLayout(central)  # Changed to horizontal
        self.setCentralWidget(central)

        # toolbar
        tb = QToolBar()
        self.addToolBar(tb)

        act_open_folder = QAction("Open Folder", self)
        act_open_folder.triggered.connect(self.open_folder)
        tb.addAction(act_open_folder)

        act_open_image = QAction("Open Image", self)
        act_open_image.triggered.connect(self.open_single_image)
        tb.addAction(act_open_image)

        act_save = QAction("Save", self)
        act_save.triggered.connect(lambda: self.save_all(show_message=True))
        tb.addAction(act_save)

        act_undo = QAction("Undo", self)
        act_undo.setShortcut("Ctrl+Z")
        act_undo.triggered.connect(self.handle_undo)
        tb.addAction(act_undo)

        act_redo = QAction("Redo", self)
        act_redo.setShortcut("Ctrl+Y")
        act_redo.triggered.connect(self.canvas.redo)
        tb.addAction(act_redo)

        # Left side: controls panel
        controls_panel = QWidget()
        controls_panel.setMaximumWidth(350)
        controls_layout = QVBoxLayout(controls_panel)
        main_layout.addWidget(controls_panel)

        # tool buttons
        controls_layout.addWidget(QLabel("<b>Tools</b>"))
        for name, tool in [
            ("Polygon (P)", "polygon"),
            ("Brush (B)", "brush"),
            ("Pan (Space)", "pan"),
        ]:
            btn = QPushButton(name)
            btn.clicked.connect(lambda _, t=tool: self.canvas.set_tool(t))
            controls_layout.addWidget(btn)

        # navigation buttons
        controls_layout.addWidget(QLabel("<b>Navigation</b>"))
        btn_prev = QPushButton("Previous")
        btn_prev.clicked.connect(self.prev_image)
        controls_layout.addWidget(btn_prev)

        btn_next = QPushButton("Next")
        btn_next.clicked.connect(self.next_image)
        controls_layout.addWidget(btn_next)

        # class selector
        controls_layout.addWidget(QLabel("<b>Class Selection</b>"))
        self.class_combo = QComboBox()
        for cid in sorted(CLASS_MAP.keys()):
            label = CLASS_MAP[cid]
            self.class_combo.addItem(f"{cid} - {label.name}", cid)
        self.class_combo.currentIndexChanged.connect(
            lambda i: self.canvas.set_class_id(self.class_combo.itemData(i))
        )
        controls_layout.addWidget(self.class_combo)

        # opacity slider
        controls_layout.addWidget(QLabel("<b>Mask Opacity</b>"))
        op_slider = QSlider(Qt.Horizontal)
        op_slider.setRange(0, 100)
        op_slider.setValue(int(self.canvas.mask_opacity * 100))
        op_slider.valueChanged.connect(self.canvas.set_mask_opacity)
        controls_layout.addWidget(op_slider)

        # edge snapping checkbox
        controls_layout.addWidget(QLabel("<b>Edge Snapping</b>"))
        self.edge_snap_checkbox = QCheckBox("Enable Edge Snapping")
        self.edge_snap_checkbox.setChecked(False)
        self.edge_snap_checkbox.toggled.connect(self.canvas.set_edge_snap_enabled)
        controls_layout.addWidget(self.edge_snap_checkbox)

        # Pseudo labeling section
        controls_layout.addWidget(QLabel("<b>Pseudo Labeling</b>"))

        btn_load_model = QPushButton("Load UNet Model")
        btn_load_model.clicked.connect(self.load_pseudo_model)
        controls_layout.addWidget(btn_load_model)

        self.model_status_label = QLabel("No model loaded")
        self.model_status_label.setWordWrap(True)
        controls_layout.addWidget(self.model_status_label)

        btn_generate_pseudo = QPushButton("Generate Pseudo Mask")
        btn_generate_pseudo.clicked.connect(self.generate_pseudo_mask_manual)
        controls_layout.addWidget(btn_generate_pseudo)

        self.auto_pseudo_checkbox = QCheckBox("Auto-generate on Next")
        self.auto_pseudo_checkbox.setChecked(False)
        self.auto_pseudo_checkbox.toggled.connect(self.on_auto_pseudo_toggled)
        controls_layout.addWidget(self.auto_pseudo_checkbox)

        # Confidence threshold slider
        self.confidence_label = QLabel(f"Confidence threshold: {self.pseudo_confidence_threshold:.2f}")
        controls_layout.addWidget(self.confidence_label)

        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(0, 100)
        self.confidence_slider.setValue(int(self.pseudo_confidence_threshold * 100))
        self.confidence_slider.valueChanged.connect(self.on_confidence_changed)
        controls_layout.addWidget(self.confidence_slider)

        # Reset mask button
        controls_layout.addWidget(QLabel("<b>Mask Operations</b>"))
        btn_reset_mask = QPushButton("Reset Mask")
        btn_reset_mask.clicked.connect(self.reset_mask)
        controls_layout.addWidget(btn_reset_mask)

        # brush thickness slider (radius)
        controls_layout.addWidget(QLabel("<b>Brush Settings</b>"))
        self.brush_label = QLabel(f"Brush radius: {self.canvas.brush_radius}")
        controls_layout.addWidget(self.brush_label)

        self.brush_slider = QSlider(Qt.Horizontal)
        self.brush_slider.setRange(1, 50)
        self.brush_slider.setValue(self.canvas.brush_radius)
        self.brush_slider.valueChanged.connect(self.on_brush_radius_changed)
        controls_layout.addWidget(self.brush_slider)

        # zoom slider (replaces scroll zoom)
        controls_layout.addWidget(QLabel("<b>Zoom</b>"))
        self.zoom_label = QLabel("Zoom: 100%")
        controls_layout.addWidget(self.zoom_label)

        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(20, 500)  # percent
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.on_zoom_changed)
        controls_layout.addWidget(self.zoom_slider)

        # Add stretch to push everything to the top
        controls_layout.addStretch()

        # Right side: canvas
        main_layout.addWidget(self.canvas, stretch=1)

        self.resize(1200, 700)

    def on_brush_radius_changed(self, value: int):
        self.canvas.set_brush_radius(value)
        if self.brush_label is not None:
            self.brush_label.setText(f"Brush radius: {int(value)}")

    def on_zoom_changed(self, value: int):
        self.canvas.set_zoom_percent(value)
        if self.zoom_label is not None:
            self.zoom_label.setText(f"Zoom: {int(value)}%")

    # shortcuts for tools / classes
    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_P:
            self.canvas.set_tool("polygon")
        elif key == Qt.Key_B:
            self.canvas.set_tool("brush")
        elif key == Qt.Key_Space:
            self.canvas.set_tool("pan")
        elif key == Qt.Key_Left:
            self.prev_image()
        elif key == Qt.Key_Right:
            self.next_image()
        elif Qt.Key_0 <= key <= Qt.Key_9:
            cid = key - Qt.Key_0
            if cid in VALID_IDS:
                self.canvas.set_class_id(cid)
                for i in range(self.class_combo.count()):
                    if self.class_combo.itemData(i) == cid:
                        self.class_combo.setCurrentIndex(i)
                        break

    # ---------------------- Undo handler (including polygon points) ---------------------- #

    def handle_undo(self):
        if self.canvas.current_tool == "polygon" and self.canvas.current_polygon:
            self.canvas.current_polygon.pop()
            self.canvas.update()
        else:
            self.canvas.undo()

    def reset_mask(self):
        """Reset the current image mask to zeros."""
        if self.canvas.mask is not None:
            reply = QMessageBox.question(
                self,
                "Reset Mask?",
                "Are you sure you want to reset the mask? This action can be undone with Ctrl+Z.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.canvas.reset_mask()

    # ---------------------- Open single image ---------------------- #

    def open_single_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open image",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff)"
        )
        if not path:
            return

        # treat as a "single-item folder" for navigation convenience
        folder = os.path.dirname(path)
        filename = os.path.basename(path)

        self.image_folder = folder
        self.image_files = [filename]
        self.current_index = 0

        self.load_current_image()

    # ---------------------- Folder + image navigation ---------------------- #

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select image folder")
        if not folder:
            return

        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        files = [f for f in os.listdir(folder) if f.lower().endswith(exts)]
        files.sort()

        if not files:
            QMessageBox.warning(self, "No images", "No image files found in this folder.")
            return

        self.image_folder = folder
        self.image_files = files
        self.current_index = 0

        self.load_current_image()

    def load_current_image(self):
        if self.image_folder is None or self.current_index < 0 or self.current_index >= len(self.image_files):
            return

        filename = self.image_files[self.current_index]
        full_path = os.path.join(self.image_folder, filename)

        base = os.path.splitext(filename)[0]
        if base.endswith("_original"):
            base = base[:-9]
        self.current_base_name = base

        # load base image
        self.canvas.load_image(full_path)

        # sync zoom slider to reset zoom=100%
        if self.zoom_slider is not None:
            self.zoom_slider.blockSignals(True)
            self.zoom_slider.setValue(100)
            self.zoom_slider.blockSignals(False)
        if self.zoom_label is not None:
            self.zoom_label.setText("Zoom: 100%")

        # try to load existing mask / polygons
        images_dir = os.path.join(self.base_dir, "images_512")
        masks_dir = os.path.join(self.base_dir, "masks_512_cleaned")
        json_dir = os.path.join(self.base_dir, "labeled_data")

        mask = None
        polygons = None

        mask_path = os.path.join(masks_dir, f"{base}_mask.png")
        if os.path.exists(mask_path):
            try:
                m = np.array(Image.open(mask_path))
                if m.ndim == 2:
                    mask = m.astype(np.uint8)
            except Exception:
                mask = None

        json_path = os.path.join(json_dir, f"{base}.json")
        if os.path.exists(json_path):
            try:
                with open(json_path, "r") as f:
                    data = json.load(f)
                polygons = data.get("polygons", [])
            except Exception:
                polygons = None

        self.canvas.set_mask_and_polygons(mask, polygons)

        self.setWindowTitle(
            f"Dental Mask Labeler – {base} ({self.current_index + 1}/{len(self.image_files)})"
        )

    def autosave_current(self):
        if self.canvas.image is not None and self.current_base_name is not None:
            self.save_all(show_message=False)

    def next_image(self):
        if not self.image_files:
            return
        self.autosave_current()
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.load_current_image()
            # Auto-generate pseudo mask if enabled
            if self.auto_generate_pseudo:
                self.generate_pseudo_mask_auto()
        else:
            QMessageBox.information(self, "End", "This is the last image.")

    def prev_image(self):
        if not self.image_files:
            return
        self.autosave_current()
        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_image()
            # No auto-generate on prev
        else:
            QMessageBox.information(self, "Start", "This is the first image.")

    # ---------------------- Saving (with overwrite & optional popup) ---------------------- #

    # language: python
    def save_all(self, show_message: bool = True):
        if self.canvas.image is None or self.current_base_name is None:
            if show_message:
                QMessageBox.warning(self, "Nothing to save", "Load an image first.")
            return

        base = self.current_base_name

        images_dir = os.path.join(self.base_dir, "images_512")
        masks_dir = os.path.join(self.base_dir, "masks_512_cleaned")
        json_dir = os.path.join(self.base_dir, "labeled_data")
        layers_dir = os.path.join(self.base_dir, "layers_512")  # per-class layers
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(masks_dir, exist_ok=True)
        os.makedirs(json_dir, exist_ok=True)
        os.makedirs(layers_dir, exist_ok=True)

        # 1) original image 512x512 (saved as grayscale)
        img_filename = f"{base}_original.png"
        img_path = os.path.join(images_dir, img_filename)

        gray_np = np.array(self.canvas.gray_img, dtype=np.uint8)
        gray_img = Image.fromarray(gray_np, mode="L")
        gray_img.save(img_path)

        # 2) true label mask (uint8, grayscale)
        mask_uint8 = self.canvas.get_mask_uint8()
        mask_img = Image.fromarray(mask_uint8, mode="L")
        mask_filename = f"{base}_mask.png"
        mask_path = os.path.join(masks_dir, mask_filename)
        mask_img.save(mask_path)

        # 3) colored preview mask (RGB)
        preview_rgb = self.canvas.get_colored_mask()
        preview_img = Image.fromarray(preview_rgb, mode="RGB")
        preview_filename = f"{base}_mask_preview.png"
        preview_path = os.path.join(masks_dir, preview_filename)
        preview_img.save(preview_path)

        # 4) JSON metadata
        json_data = self.canvas.get_json(img_filename)
        json_filename = f"{base}.json"
        json_path = os.path.join(json_dir, json_filename)
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)

        # 5) per-class layer images (binary masks), saved even if empty
        per_class = self.canvas.get_per_class_masks()
        saved_layer_paths = []
        for cid, layer in per_class.items():
            label_name = CLASS_MAP[cid].name.replace(" ", "_")
            layer_filename = f"{base}_layer_{cid}_{label_name}.png"
            layer_path = os.path.join(layers_dir, layer_filename)
            Image.fromarray(layer, mode="L").save(layer_path)
            saved_layer_paths.append(layer_path)

        # Replace the blocking popup with a short status bar message and console log
        if show_message:
            self.statusBar().showMessage("Saved files", 3000)
            print("Saved:", img_path, mask_path, preview_path, json_path, *saved_layer_paths)


    # ---------------------- Pseudo labeling methods ---------------------- #

    def load_pseudo_model(self):
        """Load a PyTorch UNet model for pseudo labeling."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load PyTorch Model",
            "",
            "PyTorch Models (*.pt *.pth);;All Files (*.*)"
        )
        if not path:
            return

        num_classes = len(CLASS_MAP)
        success = self.pseudo_labeler.load_model(path, num_classes)

        if success:
            model_name = os.path.basename(path)
            self.model_status_label.setText(f"Model: {model_name}")
            QMessageBox.information(self, "Model Loaded", f"Successfully loaded model:\n{path}")
        else:
            self.model_status_label.setText("Model load failed")
            QMessageBox.warning(self, "Error", f"Failed to load model:\n{path}")

    def on_auto_pseudo_toggled(self, checked: bool):
        """Toggle auto-generation of pseudo masks."""
        self.auto_generate_pseudo = checked

    def on_confidence_changed(self, value: int):
        """Update confidence threshold."""
        self.pseudo_confidence_threshold = value / 100.0
        if self.confidence_label is not None:
            self.confidence_label.setText(f"Confidence threshold: {self.pseudo_confidence_threshold:.2f}")

    def generate_pseudo_mask_manual(self):
        """Generate pseudo mask manually (with overwrite check)."""
        if not self.pseudo_labeler.is_loaded():
            QMessageBox.warning(self, "No Model", "Please load a UNet model first.")
            return

        if self.canvas.gray_img is None:
            QMessageBox.warning(self, "No Image", "Please load an image first.")
            return

        # Check if mask already exists and is not empty
        if self.canvas.mask is not None and np.any(self.canvas.mask > 0):
            reply = QMessageBox.question(
                self,
                "Overwrite Mask?",
                "A mask already exists. Do you want to overwrite it with a pseudo mask?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        self._generate_pseudo_mask()

    def generate_pseudo_mask_auto(self):
        """Generate pseudo mask automatically (without overwrite check)."""
        if not self.pseudo_labeler.is_loaded():
            return

        if self.canvas.gray_img is None:
            return

        # Only generate if no mask exists or mask is empty
        if self.canvas.mask is None or not np.any(self.canvas.mask > 0):
            self._generate_pseudo_mask()

    def _generate_pseudo_mask(self):
        """Internal method to generate pseudo mask."""
        try:
            # Save current mask for undo
            self.canvas.push_undo()

            # Generate pseudo mask
            mask, confidences = self.pseudo_labeler.generate_pseudo_mask(
                self.canvas.gray_img,
                self.pseudo_confidence_threshold
            )

            if mask is not None:
                # Ensure mask is correct size
                if mask.shape != (512, 512):
                    mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

                # Set the mask
                self.canvas.mask = mask.astype(np.uint8)
                self.canvas.update()

                # Show statistics
                unique_classes = np.unique(mask)
                class_names = [CLASS_MAP[c].name for c in unique_classes if c in CLASS_MAP]
                QMessageBox.information(
                    self,
                    "Pseudo Mask Generated",
                    f"Generated pseudo mask with classes:\n" + "\n".join(class_names)
                )
            else:
                QMessageBox.warning(self, "Error", "Failed to generate pseudo mask.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error generating pseudo mask:\n{str(e)}")


# ---------------------- Main entry ---------------------- #

def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
