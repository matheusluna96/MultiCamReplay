import sys
import os
import time
import threading
import shutil
import tempfile
from dataclasses import dataclass
from typing import Optional, Tuple, List

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

# =========================
#     Estruturas disco
# =========================

@dataclass
class DiskFrameRef:
    ts: float
    path: str
    size: Tuple[int, int]  # (w, h)


class DiskRingBuffer:
    """
    Buffer circular em disco para frames JPEG por câmera.
    'capacity' = número máximo de arquivos; sobrescreve os mais antigos.
    """
    def __init__(self, root_dir: str, cam_label: str, capacity: int, jpeg_quality: int = 90):
        self.capacity = max(2, capacity)
        self.root = os.path.join(root_dir, f"cam_{cam_label}")
        os.makedirs(self.root, exist_ok=True)

        self.paths = [os.path.join(self.root, f"f_{i:07d}.jpg") for i in range(self.capacity)]
        self.ts = [0.0] * self.capacity
        self.size = [(0, 0)] * self.capacity
        self.write_pos = 0
        self.count = 0
        self.lock = threading.Lock()
        self._jpeg_quality = int(jpeg_quality)

    @property
    def jpeg_quality(self) -> int:
        return self._jpeg_quality

    @jpeg_quality.setter
    def jpeg_quality(self, q: int):
        self._jpeg_quality = int(max(30, min(100, q)))

    def __len__(self):
        with self.lock:
            return self.count

    def _oldest_pos(self) -> int:
        if self.count < self.capacity:
            return 0
        return self.write_pos

    def _logical_to_physical(self, idx_from_start: int) -> int:
        if self.count == 0:
            return 0
        oldest = self._oldest_pos()
        return (oldest + idx_from_start) % self.capacity

    def push_bgr(self, frame_bgr: np.ndarray):
        """Codifica como JPEG com a qualidade atual e grava no slot."""
        h, w = frame_bgr.shape[:2]
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(self._jpeg_quality)]
        ok, buf = cv2.imencode(".jpg", frame_bgr, encode_params)
        if not ok:
            return
        data = buf.tobytes()
        ts_now = time.time()

        with self.lock:
            path = self.paths[self.write_pos]
            tmp_path = path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(data)
            os.replace(tmp_path, path)

            self.ts[self.write_pos] = ts_now
            self.size[self.write_pos] = (w, h)
            self.write_pos = (self.write_pos + 1) % self.capacity
            if self.count < self.capacity:
                self.count += 1

    def get_by_index(self, idx_from_start: int) -> Optional[DiskFrameRef]:
        with self.lock:
            if idx_from_start < 0 or idx_from_start >= self.count:
                return None
            phys = self._logical_to_physical(idx_from_start)
            path = self.paths[phys]
            if not os.path.exists(path):
                return None
            return DiskFrameRef(self.ts[phys], path, self.size[phys])

    def get_latest_index(self) -> int:
        with self.lock:
            return max(0, self.count - 1)

    def cleanup(self):
        try:
            shutil.rmtree(self.root, ignore_errors=True)
        except Exception:
            pass


# =========================
#   Utilidades de imagem
# =========================

def decode_jpeg_file(path: str) -> Optional[np.ndarray]:
    try:
        with open(path, "rb") as f:
            data = f.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None

def to_qimage_bgr(bgr: np.ndarray) -> QtGui.QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)

def put_badge(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    pad = 8
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = 10, 10 + th
    cv2.rectangle(out, (x - pad, y - th - pad), (x - pad + tw + 2*pad, y + pad), (0, 0, 0), -1)
    cv2.putText(out, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out

# Busca binária por timestamp (agora - delay_s)
def index_by_delay_seconds(buf, delay_s: float) -> int:
    n = len(buf)
    if n <= 1:
        return max(0, n - 1)
    target_ts = time.time() - max(0.0, float(delay_s))
    lo, hi, ans = 0, n - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        ref = buf.get_by_index(mid)
        if ref is None:
            hi = mid - 1
            continue
        if ref.ts <= target_ts:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return ans


# =========================
#   Realce de Imagem (leve)
# =========================

class ImageEnhancer:
    """
    Pipeline leve de melhoria visual:
    - White Balance Gray-World (mistura controlada)
    - Denoise rápido (fastNlMeans)
    - Gamma
    - Boost leve de saturação
    - Unsharp Mask (nitidez)
    """
    def __init__(self, denoise=True, sharp=0.6, gamma=1.06, wb_strength=0.7, color_boost=1.08):
        self.denoise = bool(denoise)
        self.sharp = float(sharp)            # 0..1.5
        self.gamma = float(gamma)            # ~0.8..1.3
        self.wb_strength = float(wb_strength)# 0..1
        self.color_boost = float(color_boost)# 1.0..1.5

        # LUT gamma cache
        self._lut_gamma = None
        self._lut_gamma_key = None

    @staticmethod
    def _gray_world_wb(bgr):
        b, g, r = cv2.split(bgr.astype(np.float32) + 1e-6)
        mb, mg, mr = np.mean(b), np.mean(g), np.mean(r)
        mean_gray = (mb + mg + mr) / 3.0
        b *= (mean_gray / mb)
        g *= (mean_gray / mg)
        r *= (mean_gray / mr)
        out = cv2.merge([b, g, r])
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _unsharp_mask(bgr, amount=0.6, radius=1.2):
        blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=radius, sigmaY=radius)
        out = cv2.addWeighted(bgr, 1 + amount, blurred, -amount, 0)
        return out

    def _apply_gamma(self, bgr, gamma=1.06):
        key = round(float(gamma), 3)
        if self._lut_gamma_key != key:
            inv = 1.0 / gamma
            lut = (np.arange(256) / 255.0) ** inv
            lut = np.clip((lut * 255.0).round(), 0, 255).astype(np.uint8)
            self._lut_gamma = lut
            self._lut_gamma_key = key
        return cv2.LUT(bgr, self._lut_gamma)

    def enhance(self, frame_bgr: np.ndarray) -> np.ndarray:
        img = frame_bgr

        if self.wb_strength > 0:
            wb = self._gray_world_wb(img)
            img = cv2.addWeighted(img, 1 - self.wb_strength, wb, self.wb_strength, 0)

        if self.denoise:
            img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 15)

        if abs(self.gamma - 1.0) > 1e-3:
            img = self._apply_gamma(img, self.gamma)

        if abs(self.color_boost - 1.0) > 1e-3:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] *= self.color_boost
            hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        if self.sharp > 0:
            img = self._unsharp_mask(img, amount=self.sharp, radius=1.2)

        return img


# =========================
#     Captura em thread
# =========================

class CameraWorker(QtCore.QObject):
    error = QtCore.Signal(int, str)
    started = QtCore.Signal(int, float)
    stopped = QtCore.Signal(int)

    def __init__(self, camera_id: int, buffer: DiskRingBuffer, target_fps: float = 30.0,
                 target_resolution: Optional[Tuple[int, int]] = None,
                 enhancer: Optional[ImageEnhancer] = None):
        super().__init__()
        self.camera_id = camera_id
        self.buffer = buffer
        self.target_fps = target_fps
        self.target_resolution = target_resolution  # (w,h) ou None
        self.enhancer = enhancer or ImageEnhancer()
        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None

    def _apply_camera_props(self):
        if self._cap is None:
            return
        # Preferir MJPG quando disponível (baixa latência)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # Resolução alvo
        if self.target_resolution:
            w, h = self.target_resolution
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))
        # Auto WB (se suportado)
        self._cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        # Auto exposure (0.75 costuma ser 'auto' no DShow; pode variar)
        self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

    @QtCore.Slot()
    def start(self):
        self._running = True
        # CAP_DSHOW ajuda no Windows; remova em Linux/macOS se precisar
        self._cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self.error.emit(self.camera_id, f"Não foi possível abrir a câmera {self.camera_id}")
            self._running = False
            self.stopped.emit(self.camera_id)
            return

        self._apply_camera_props()

        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1 or fps > 120:
            fps = self.target_fps
        period = 1.0 / float(fps)
        self.started.emit(self.camera_id, fps)

        while self._running:
            t0 = time.time()
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self.error.emit(self.camera_id, f"Falha ao ler da câmera {self.camera_id}")
                time.sleep(0.2)
                continue

            try:
                frame = self.enhancer.enhance(frame)
            except Exception:
                pass

            self.buffer.push_bgr(frame)

            elapsed = time.time() - t0
            to_sleep = max(0.0, period - elapsed)
            if to_sleep > 0:
                time.sleep(to_sleep)

        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.stopped.emit(self.camera_id)

    @QtCore.Slot()
    def stop(self):
        self._running = False

    def set_target_resolution(self, res: Optional[Tuple[int, int]]):
        self.target_resolution = res
        if self._cap is not None and res is not None:
            w, h = res
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))

    def set_enhancer(self, enh: ImageEnhancer):
        self.enhancer = enh


# =========================
#   App principal (UI)
# =========================

class VideoReplayApp(QtWidgets.QMainWindow):
    VIEW_CAM0 = 0
    VIEW_CAM1 = 1
    VIEW_BOTH = 2

    def __init__(self, cam_ids=(0, 1), minutes_buffer=5, default_fps=30.0, jpeg_quality=90,
                 target_resolution: Optional[Tuple[int, int]] = (1920, 1080)):
        super().__init__()
        self.setWindowTitle("Replay – Disco (5 min) + Delay 5s + Toolbar")
        self.resize(1380, 780)

        # Estado
        self.view_mode = self.VIEW_BOTH
        self.default_fps = default_fps
        self.target_resolution = target_resolution

        # Replay único com delay fixo
        self.replay_playing = True            # começa tocando
        self._last_tick_ts = time.time()
        self.live_delay_s = 5.0               # alvo (agora - 5s)

        # Pasta temporária
        self.temp_root = tempfile.mkdtemp(prefix="replay_disk_")

        # Capacidade por câmera
        approx_fps = int(default_fps)
        self.capacity = max(2, minutes_buffer * 60 * approx_fps)

        # Buffers e captura
        self.cam_ids = list(cam_ids)
        self.buffers: List[DiskRingBuffer] = []
        self.workers: List[CameraWorker] = []
        self.threads: List[threading.Thread] = []
        self.current_indices: List[int] = []
        self.fps_by_cam: List[float] = []

        # Enhancer compartilhado (ajustável via UI)
        self.enhancer = ImageEnhancer(
            denoise=False,
            sharp=0,
            gamma=0.8,
            wb_strength=0,
            color_boost=1.0
        )

        for cam in self.cam_ids:
            buf = DiskRingBuffer(self.temp_root, str(cam), self.capacity, jpeg_quality=jpeg_quality)
            self.buffers.append(buf)
            self.current_indices.append(0)
            self.fps_by_cam.append(default_fps)

        # UI central (vídeo + slider + info)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        self.label_video = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
        self.label_video.setMinimumSize(640, 360)
        self.label_video.setStyleSheet("background: #111; color:#ddd;")

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(1)
        self.slider.setValue(1)
        self.slider.setEnabled(True)
        self.slider.sliderPressed.connect(self.on_slider_pressed)
        self.slider.sliderReleased.connect(self.on_slider_released)
        self.slider.valueChanged.connect(self.on_slider_changed)

        self.lbl_info = QtWidgets.QLabel("Inicializando...", alignment=QtCore.Qt.AlignCenter)

        lay = QtWidgets.QVBoxLayout(central)
        lay.addWidget(self.label_video, 1)
        lay.addWidget(self.slider)
        lay.addWidget(self.lbl_info)

        # Painel lateral de controles
        self._build_controls_dock()

        # Timer de render
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start()

        # Captura
        self.start_captures()

        # Toolbar com ícones
        self._build_toolbar()
        self._refresh_toolbar_icons()

    # ----- Toolbar e ações

    def _build_toolbar(self):
        tb = QtWidgets.QToolBar("Controles de Replay", self)
        tb.setIconSize(QtCore.QSize(20, 20))
        self.addToolBar(QtCore.Qt.TopToolBarArea, tb)

        style = self.style()

        # Play/Pause
        self.act_play = QtGui.QAction(style.standardIcon(QtWidgets.QStyle.SP_MediaPlay), "Reproduzir/Pausar (Espaço)", self)
        self.act_play.triggered.connect(self._toggle_play_pause)
        tb.addAction(self.act_play)

        # Voltar para o ponto (t-5s)
        self.act_back_to_delay = QtGui.QAction(style.standardIcon(QtWidgets.QStyle.SP_ArrowBack), "Ir para (t-5s) (Backspace)", self)
        self.act_back_to_delay.triggered.connect(self._jump_to_delay)
        tb.addAction(self.act_back_to_delay)

        tb.addSeparator()

        # Passo atrás / frente
        self.act_step_back = QtGui.QAction(style.standardIcon(QtWidgets.QStyle.SP_MediaSeekBackward), "Passo para trás (←)", self)
        self.act_step_back.triggered.connect(self._step_left)
        tb.addAction(self.act_step_back)

        self.act_step_fwd = QtGui.QAction(style.standardIcon(QtWidgets.QStyle.SP_MediaSeekForward), "Passo para frente (→)", self)
        self.act_step_fwd.triggered.connect(self._step_right)
        tb.addAction(self.act_step_fwd)

        tb.addSeparator()

        # Seleção de câmeras
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)

        self.act_cam0 = QtGui.QAction("Cam 0", self, checkable=True)
        self.act_cam1 = QtGui.QAction("Cam 1", self, checkable=True)
        self.act_both = QtGui.QAction("Ambas", self, checkable=True)

        group.addAction(self.act_cam0)
        group.addAction(self.act_cam1)
        group.addAction(self.act_both)

        if self.view_mode == self.VIEW_CAM0:
            self.act_cam0.setChecked(True)
        elif self.view_mode == self.VIEW_CAM1:
            self.act_cam1.setChecked(True)
        else:
            self.act_both.setChecked(True)

        self.act_cam0.triggered.connect(lambda: self._set_view(self.VIEW_CAM0))
        self.act_cam1.triggered.connect(lambda: self._set_view(self.VIEW_CAM1))
        self.act_both.triggered.connect(lambda: self._set_view(self.VIEW_BOTH))

        tb.addActions([self.act_cam0, self.act_cam1, self.act_both])

        self.toolbar = tb

    def _refresh_toolbar_icons(self):
        style = self.style()
        icon = style.standardIcon(QtWidgets.QStyle.SP_MediaPause) if self.replay_playing \
               else style.standardIcon(QtWidgets.QStyle.SP_MediaPlay)
        self.act_play.setIcon(icon)

        # Atualiza checks das câmeras
        if hasattr(self, "act_cam0"):
            if self.view_mode == self.VIEW_CAM0:
                self.act_cam0.setChecked(True)
            elif self.view_mode == self.VIEW_CAM1:
                self.act_cam1.setChecked(True)
            else:
                self.act_both.setChecked(True)

    # Ações chamadas pela toolbar/atalhos

    def _toggle_play_pause(self):
        self.replay_playing = not self.replay_playing
        self._last_tick_ts = time.time()
        self._refresh_toolbar_icons()

    def _jump_to_delay(self):
        for i, buf in enumerate(self.buffers):
            if len(buf) > 0:
                self.current_indices[i] = index_by_delay_seconds(buf, self.live_delay_s)
        self.sync_slider_to_indices()

    def _step_left(self):
        self.replay_playing = False
        for i, buf in enumerate(self.buffers):
            if len(buf) > 0:
                self.current_indices[i] = max(0, self.current_indices[i] - 1)
        self.sync_slider_to_indices()
        self._refresh_toolbar_icons()

    def _step_right(self):
        self.replay_playing = False
        for i, buf in enumerate(self.buffers):
            if len(buf) > 0:
                self.current_indices[i] = min(len(buf) - 1, self.current_indices[i] + 1)
        self.sync_slider_to_indices()
        self._refresh_toolbar_icons()

    # ----- Painel de controles
    def _build_controls_dock(self):
        dock = QtWidgets.QDockWidget("Controles de Qualidade / Buffer", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        panel = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(panel)

        # Denoise (checkbox)
        self.chk_denoise = QtWidgets.QCheckBox("Ativo")
        self.chk_denoise.setChecked(self.enhancer.denoise)
        self.chk_denoise.stateChanged.connect(self.on_ui_changed)

        # Sharpness (0..150 -> 0..1.5)
        self.sld_sharp = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_sharp.setRange(0, 150)
        self.sld_sharp.setValue(int(self.enhancer.sharp * 100))
        self.sld_sharp.valueChanged.connect(self.on_ui_changed)

        # Gamma (80..130 -> 0.80..1.30)
        self.sld_gamma = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_gamma.setRange(80, 130)
        self.sld_gamma.setValue(int(self.enhancer.gamma * 100))
        self.sld_gamma.valueChanged.connect(self.on_ui_changed)

        # Color boost (100..150 -> 1.00..1.50)
        self.sld_color = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_color.setRange(100, 150)
        self.sld_color.setValue(int(self.enhancer.color_boost * 100))
        self.sld_color.valueChanged.connect(self.on_ui_changed)

        # WB Strength (0..100 -> 0..1.0)
        self.sld_wb = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_wb.setRange(0, 100)
        self.sld_wb.setValue(int(self.enhancer.wb_strength * 100))
        self.sld_wb.valueChanged.connect(self.on_ui_changed)

        # JPEG quality (50..100)
        self.spn_jpeg = QtWidgets.QSpinBox()
        self.spn_jpeg.setRange(50, 100)
        self.spn_jpeg.setValue(self.buffers[0].jpeg_quality if self.buffers else 90)
        self.spn_jpeg.valueChanged.connect(self.on_ui_changed)

        # Resolução alvo
        self.cmb_res = QtWidgets.QComboBox()
        self.cmb_res.addItems(["Auto", "1280x720", "1920x1080", "2560x1440"])
        if self.target_resolution == (1280, 720):
            self.cmb_res.setCurrentIndex(1)
        elif self.target_resolution == (1920, 1080):
            self.cmb_res.setCurrentIndex(2)
        elif self.target_resolution == (2560, 1440):
            self.cmb_res.setCurrentIndex(3)
        else:
            self.cmb_res.setCurrentIndex(0)
        self.cmb_res.currentIndexChanged.connect(self.on_resolution_changed)

        # Botões de view (também na toolbar — mantemos aqui por praticidade)
        btns = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Ver Cam 0 (1)")
        b2 = QtWidgets.QPushButton("Ver Cam 1 (2)")
        b3 = QtWidgets.QPushButton("Ver Ambas (3)")
        b1.clicked.connect(lambda: self._set_view(self.VIEW_CAM0))
        b2.clicked.connect(lambda: self._set_view(self.VIEW_CAM1))
        b3.clicked.connect(lambda: self._set_view(self.VIEW_BOTH))
        for b in (b1, b2, b3):
            btns.addWidget(b)

        form.addRow(QtWidgets.QLabel("<b>Melhoria de Imagem</b>"))
        form.addRow("Denoise:", self.chk_denoise)
        form.addRow("Nitidez (Unsharp):", self.sld_sharp)
        form.addRow("Gamma:", self.sld_gamma)
        form.addRow("Saturação:", self.sld_color)
        form.addRow("White Balance:", self.sld_wb)
        form.addRow(QtWidgets.QLabel("<b>Compressão / Resolução</b>"))
        form.addRow("Qualidade JPEG:", self.spn_jpeg)
        form.addRow("Resolução alvo:", self.cmb_res)
        form.addRow(QtWidgets.QLabel("<b>Visualização</b>"))
        form.addRow(btns)

        dock.setWidget(panel)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

    # ----- Interações de UI

    def _set_view(self, v):
        self.view_mode = v
        self._refresh_toolbar_icons()

    @QtCore.Slot()
    def on_ui_changed(self):
        # Atualiza enhancer
        self.enhancer.denoise = self.chk_denoise.isChecked()
        self.enhancer.sharp = self.sld_sharp.value() / 100.0      # 0..1.5
        self.enhancer.gamma = self.sld_gamma.value() / 100.0      # 0.8..1.3
        self.enhancer.color_boost = self.sld_color.value() / 100.0# 1.0..1.5
        self.enhancer.wb_strength = self.sld_wb.value() / 100.0   # 0..1

        # Qualidade JPEG em todos buffers
        q = int(self.spn_jpeg.value())
        for buf in self.buffers:
            buf.jpeg_quality = q

        # Repassa enhancer atualizado aos workers
        for w in self.workers:
            w.set_enhancer(self.enhancer)

    @QtCore.Slot()
    def on_resolution_changed(self):
        txt = self.cmb_res.currentText()
        if txt == "Auto":
            res = None
        else:
            w, h = map(int, txt.split("x"))
            res = (w, h)
        self.target_resolution = res
        for w in self.workers:
            w.set_target_resolution(res)

    # ----- Captura

    def start_captures(self):
        for i, cam in enumerate(self.cam_ids):
            worker = CameraWorker(
                cam,
                self.buffers[i],
                target_fps=self.default_fps,
                target_resolution=self.target_resolution,
                enhancer=self.enhancer
            )
            thread = threading.Thread(target=worker.start, daemon=True)
            worker.started.connect(self.on_cam_started)
            worker.error.connect(self.on_cam_error)
            worker.stopped.connect(self.on_cam_stopped)
            self.workers.append(worker)
            self.threads.append(thread)
            thread.start()

    @QtCore.Slot(int, float)
    def on_cam_started(self, cam_id: int, fps: float):
        idx = self.cam_ids.index(cam_id)
        self.fps_by_cam[idx] = fps
        self.statusBar().showMessage(f"Câmera {cam_id} iniciada com {fps:.1f} FPS")

    @QtCore.Slot(int, str)
    def on_cam_error(self, cam_id: int, message: str):
        self.statusBar().showMessage(message)

    @QtCore.Slot(int)
    def on_cam_stopped(self, cam_id: int):
        self.statusBar().showMessage(f"Câmera {cam_id} parada")

    # ----- Slider / Replay

    def on_slider_pressed(self):
        # Pausa enquanto arrasta
        self.replay_playing = False
        self._refresh_toolbar_icons()

    def on_slider_released(self):
        # Apenas refletir ícone se usuário quiser continuar pausado
        self._refresh_toolbar_icons()

    def on_slider_changed(self, value: int):
        for i, buf in enumerate(self.buffers):
            n = len(buf)
            if n == 0:
                continue
            maxv = max(1, self.slider.maximum())
            idx = int((value / maxv) * (n - 1))
            self.current_indices[i] = idx

    # ----- Teclado

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        key = event.key()

        if key == QtCore.Qt.Key_Space:
            self._toggle_play_pause()

        elif key == QtCore.Qt.Key_Backspace:
            self._jump_to_delay()

        elif key == QtCore.Qt.Key_1:
            self._set_view(self.VIEW_CAM0)

        elif key == QtCore.Qt.Key_2:
            self._set_view(self.VIEW_CAM1)

        elif key == QtCore.Qt.Key_3:
            self._set_view(self.VIEW_BOTH)

        elif key == QtCore.Qt.Key_Left:
            self._step_left()

        elif key == QtCore.Qt.Key_Right:
            self._step_right()

        event.accept()

    def sync_slider_to_indices(self):
        main_idx = 0 if self.view_mode in (self.VIEW_CAM0, self.VIEW_BOTH) else 1
        if main_idx >= len(self.buffers):
            return
        buf = self.buffers[main_idx]
        n = len(buf)
        if n <= 1:
            return
        idx = self.current_indices[main_idx]
        maxv = max(1, self.slider.maximum())
        slider_val = int((idx / (n - 1)) * maxv)
        old_block = self.slider.blockSignals(True)
        self.slider.setValue(slider_val)
        self.slider.blockSignals(old_block)

    # ----- Renderização

    def update_frame(self):
        # Ajusta máximo do slider pela câmera "principal" atual
        main_idx = 0 if self.view_mode in (self.VIEW_CAM0, self.VIEW_BOTH) else 1
        if main_idx < len(self.buffers):
            n_main = len(self.buffers[main_idx])
            self.slider.setMaximum(max(1, n_main - 1))

        # Avanço automático perseguindo (agora - delay)
        now = time.time()
        if self.replay_playing:
            dt = now - self._last_tick_ts
            self._last_tick_ts = now

            fps = self.fps_by_cam[main_idx] if 0 <= main_idx < len(self.fps_by_cam) else self.default_fps
            fps = max(1.0, min(120.0, float(fps)))
            steps = max(1, int(dt * fps))

            for i, buf in enumerate(self.buffers):
                n = len(buf)
                if n > 0:
                    target = index_by_delay_seconds(buf, self.live_delay_s)
                    cur = self.current_indices[i]
                    if cur < target:
                        self.current_indices[i] = min(target, cur + steps)
                    elif cur > target:
                        self.current_indices[i] = max(target, cur - steps)
            self.sync_slider_to_indices()

        # Monta frames
        frames_to_show: List[np.ndarray] = []
        for i, buf in enumerate(self.buffers):
            n = len(buf)
            if n == 0:
                frames_to_show.append(self.placeholder_frame((640, 360), f"Sem sinal – Cam {self.cam_ids[i]}"))
                continue

            idx = int(np.clip(self.current_indices[i], 0, n - 1))
            ref = buf.get_by_index(idx)
            if ref is None:
                frames_to_show.append(self.placeholder_frame((640, 360), f"Sem quadro – Cam {self.cam_ids[i]}"))
            else:
                img = decode_jpeg_file(ref.path)
                if img is None:
                    frames_to_show.append(self.placeholder_frame((640, 360), f"Falha leitura – Cam {self.cam_ids[i]}"))
                else:
                    frames_to_show.append(img)

        # Composição
        if self.view_mode == self.VIEW_CAM0:
            composed = self.render_single(frames_to_show[0], label="Cam 0")
        elif self.view_mode == self.VIEW_CAM1 and len(frames_to_show) > 1:
            composed = self.render_single(frames_to_show[1], label="Cam 1")
        else:
            left = frames_to_show[0]
            right = frames_to_show[1] if len(frames_to_show) > 1 else self.placeholder_frame(left.shape[1::-1], "Sem Cam 1")
            composed = self.render_grid(left, right)

        # Badge e texto
        main_buf = self.buffers[main_idx]
        cur_ref = main_buf.get_by_index(self.current_indices[main_idx]) if len(main_buf) > 0 else None
        latest_ref = main_buf.get_by_index(len(main_buf) - 1) if len(main_buf) > 0 else None
        delay_cur = 0.0
        if cur_ref is not None and latest_ref is not None:
            delay_cur = max(0.0, latest_ref.ts - cur_ref.ts)
        mm = int(delay_cur // 60); ss = int(delay_cur % 60)

        badge = f"REPLAY {'▶' if self.replay_playing else '⏸'} – delay alvo 00:05 | atual {mm:02d}:{ss:02d}"
        composed = put_badge(composed, badge)

        info = ("Espaço: Pausar | Backspace: Ir para (t-5s) | 1/2/3: Câmeras | ← Retrocede  → Avança | Slider: navegar"
                if self.replay_playing else
                "Espaço: Reproduzir | Backspace: Ir para (t-5s) | 1/2/3: Câmeras | ← Retrocede  → Avança | Slider: navegar")

        composed_disp = self.fit_to_label(composed, self.label_video.size())
        qimg = to_qimage_bgr(composed_disp)
        self.label_video.setPixmap(QtGui.QPixmap.fromImage(qimg))
        self.lbl_info.setText(info)

    def fit_to_label(self, bgr: np.ndarray, size: QtCore.QSize) -> np.ndarray:
        if bgr is None:
            return self.placeholder_frame((size.width(), size.height()), "Sem imagem")
        h, w = bgr.shape[:2]
        if w == 0 or h == 0 or size.width() <= 0 or size.height() <= 0:
            return bgr
        scale = min(size.width() / w, size.height() / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((size.height(), size.width(), 3), dtype=np.uint8)
        y0 = (canvas.shape[0] - nh) // 2
        x0 = (canvas.shape[1] - nw) // 2
        canvas[y0:y0+nh, x0:x0+nw] = resized
        return canvas

    def render_single(self, img: np.ndarray, label: str) -> np.ndarray:
        if img is None:
            img = self.placeholder_frame((640, 360), f"Sem quadro – {label}")
        return put_badge(img, label)

    def render_grid(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        h = 520
        left_r = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h), interpolation=cv2.INTER_AREA)
        right_r = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h), interpolation=cv2.INTER_AREA)
        left_r = put_badge(left_r, "Cam 0")
        right_r = put_badge(right_r, "Cam 1")
        gap = 8
        canvas = np.zeros((h, left_r.shape[1] + right_r.shape[1] + gap, 3), dtype=np.uint8)
        canvas[:, :left_r.shape[1]] = left_r
        canvas[:, left_r.shape[1]+gap:] = right_r
        return canvas

    @staticmethod
    def placeholder_frame(size: Tuple[int, int], text: str) -> np.ndarray:
        w, h = size
        if w <= 0 or h <= 0:
            w, h = 640, 360
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(img, text, (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
        return img

    def closeEvent(self, event: QtGui.QCloseEvent):
        for w in self.workers:
            w.stop()
        time.sleep(0.2)
        try:
            shutil.rmtree(self.temp_root, ignore_errors=True)
        except Exception:
            pass
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = VideoReplayApp(
        cam_ids=(0, 2),
        minutes_buffer=180,       # mantém 5 minutos por câmera
        default_fps=30.0,
        jpeg_quality=60,
        target_resolution=(1920, 1080)  # mude no painel para Auto/720p se preferir
    )
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
