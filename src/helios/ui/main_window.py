"""Main desktop studio window for Helios."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QColor, QDragEnterEvent, QDropEvent, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from helios.engine.align_stack import (
    AlignmentPoint,
    CombineMethod,
    StackConfig,
    StackResult,
    generate_ap_grid,
    stack_sequence,
)
from helios.engine.calibration import (
    CalibratedCaptureSequence,
    CalibrationMasters,
    build_master_bias,
    build_master_dark,
    build_master_flat,
)
from helios.engine.channels import compose_lrgb
from helios.engine.detect import (
    CenterMethod,
    CropPreset,
    DetectionResult,
    StabilizeMode,
    detect_target,
    stabilize_sequence,
    to_luminance,
)
from helios.engine.identify import TargetIdentification, _banding_anisotropy, _subtract_radial_limb, identify_target
from helios.engine.postprocess import (
    DarkroomSettings,
    apply_geometry,
    apply_wavelet_scheme_dict,
    compute_rgb_balance,
    estimate_auto_ghs,
    estimate_seeing_psf_sigma,
    measure_rgb_dispersion,
    process_darkroom,
    process_darkroom_stage3,
    process_darkroom_stage4,
    settings_from_dict,
    settings_to_dict,
    wavelet_scheme_to_dict,
)
from helios.engine.quality import QualityMetric, QualityReport, analyze_sequence_quality, estimate_fwhm_and_snr
from helios.io.media import (
    IMAGE_EXTENSIONS,
    RAW_EXTENSIONS,
    CaptureMetadata,
    CaptureSequence,
    ConcatenatedCaptureSequence,
    MemorySequence,
    export_image,
    export_preprocessed_sequence,
    open_capture,
)
from helios.io.ser import DebayerAlgorithm, SerColorID, write_ser
from helios.ui.icons import make_brand_pixmap, make_icon
from helios.ui.theme import DARKROOM_QSS, PALETTE, build_qss
from helios.ui.widgets.color_wheel import ColorBalanceWheel
from helios.ui.widgets.controls import CollapsibleSection, SegmentedControl
from helios.ui.widgets.histogram import HistogramWidget
from helios.ui.widgets.quality_graph import QualityGraphWidget
from helios.ui.widgets.sliders import ArrowStepper, DarkroomSlider, WaveletLayerControl
from helios.ui.widgets.stage_stepper import StageStepperWidget
from helios.ui.widgets.timeline import TimelineScrubber
from helios.ui.widgets.toggle import ToggleSwitch
from helios.ui.widgets.tone_curve import DEFAULT_CURVE_POINTS, GhsCurvePreview, ToneCurveWidget
from helios.ui.widgets.viewport import DarkroomViewport, ViewportTool
from helios.ui.widgets.wavelet_eq import WaveletEqWidget


def _make_thumbnail_icon(rgb_frame: np.ndarray, size: int = 38) -> QIcon:
    px = size * 2
    thumb = cv2.resize(np.clip(rgb_frame, 0.0, 1.0), (px, px), interpolation=cv2.INTER_AREA)
    arr = np.round(thumb * 255.0).astype(np.uint8)
    rgba = np.empty((px, px, 4), dtype=np.uint8)
    rgba[..., :3] = arr
    rgba[..., 3] = 255
    raw_pm = QPixmap.fromImage(QImage(rgba.data, px, px, px * 4, QImage.Format.Format_RGBA8888).copy())

    out_pm = QPixmap(px, px)
    out_pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(out_pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    clip = QPainterPath()
    clip.addRoundedRect(0, 0, px, px, 12, 12)
    p.setClipPath(clip)
    p.drawPixmap(0, 0, raw_pm)
    p.setClipping(False)
    p.setPen(QColor(255, 255, 255, 28))
    p.drawRoundedRect(1, 1, px - 2, px - 2, 12, 12)
    p.end()
    out_pm.setDevicePixelRatio(2.0)
    return QIcon(out_pm)


class _TaskWorker(QThread):
    progress = Signal(int, int, str)
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[..., object]) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn(self._emit_progress)
            self.finished_result.emit(res)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))

    def _emit_progress(self, step: int, total: int, msg: str = "") -> None:
        self.progress.emit(step, total, msg)


class _DarkroomWorker(QThread):
    finished_darkroom = Signal(int, object, object, object, object)  # gen_id, key3, stage3_img, stage4_img, src_tag
    failed_darkroom = Signal(int, str)

    def __init__(
        self,
        gen_id: int,
        base: np.ndarray,
        src_tag: tuple,
        key3: tuple,
        cached_stage3: Optional[np.ndarray],
        settings: DarkroomSettings,
    ) -> None:
        super().__init__()
        self.gen_id = gen_id
        self._base = base
        self._src_tag = src_tag
        self._key3 = key3
        self._cached_stage3 = cached_stage3
        self._settings = settings

    def run(self) -> None:
        try:
            s3 = self._cached_stage3
            if s3 is None:
                s3 = process_darkroom_stage3(self._base, self._settings)
            s4 = process_darkroom_stage4(s3, self._settings)
            self.finished_darkroom.emit(self.gen_id, self._key3, s3, s4, self._src_tag)
        except Exception as exc:  # noqa: BLE001
            self.failed_darkroom.emit(self.gen_id, str(exc))


class HeliosMainWindow(QMainWindow):
    """Unified velvety slate planetary, lunar, and solar darkroom studio."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Helios")
        self.resize(1460, 930)
        self.setMinimumSize(1140, 740)
        self.setAcceptDrops(True)
        self.setStyleSheet(build_qss())

        self._captures: list[tuple[str, CaptureSequence]] = []
        self._raw_capture: Optional[CaptureSequence] = None
        self._active_capture: Optional[CaptureSequence] = None
        self._current_frame_idx: int = 0
        self._detection: Optional[DetectionResult] = None
        self._target_id: Optional[TargetIdentification] = None
        self._quality_report: Optional[QualityReport] = None
        self._stack_result: Optional[StackResult] = None
        self._processed_rgb: Optional[np.ndarray] = None
        self._snapshot_a: Optional[np.ndarray] = None
        self._aps: list[AlignmentPoint] = []
        self._custom_ap_mode: bool = False
        self._anchor_box: Optional[tuple[int, int, int, int]] = None
        self._roi_box: Optional[tuple[int, int, int, int]] = None
        self._output_crop_rect: Optional[tuple[int, int, int, int]] = None
        self._calibration = CalibrationMasters()
        self._source_path_map: dict[int, Path] = {}

        self._darkroom = DarkroomSettings()
        self._stage3_cache_key: Optional[tuple] = None
        self._stage3_cache_img: Optional[np.ndarray] = None
        self._processed_source_key: Optional[tuple] = None
        self._before_geom_cache_key: Optional[tuple] = None
        self._before_geom_cache_img: Optional[np.ndarray] = None
        self._undo_stack: list[DarkroomSettings] = []
        self._redo_stack: list[DarkroomSettings] = []
        self._restoring_history = False
        self._worker: Optional[_TaskWorker] = None
        self._darkroom_worker: Optional[_DarkroomWorker] = None
        self._darkroom_gen_id: int = 0
        self._darkroom_pending: bool = False
        self._pro_mode: bool = False
        self._pro_sections: list[QWidget] = []
        self._all_sections: list[CollapsibleSection] = []
        self._syncing_wav_eq = False
        self._syncing_color_wheel = False
        self._flash_before_on = False

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(42)
        self._play_timer.timeout.connect(self._step_playback)

        self._darkroom_debounce = QTimer(self)
        self._darkroom_debounce.setSingleShot(True)
        self._darkroom_debounce.setInterval(45)
        self._darkroom_debounce.timeout.connect(self._start_async_darkroom)

        self._build_menu_bar()
        self._build_ui()
        for sec in self._pro_sections:
            sec.setVisible(False)
        self._bind_shortcuts()

    # ------------------------------------------------------------------ Menu Bar
    def _build_menu_bar(self) -> None:
        mb = self.menuBar()

        # File
        m_file = mb.addMenu("File")
        a_open = m_file.addAction("Open Light Capture (SER / Video / FITS)...")
        a_open.setShortcut(QKeySequence("Ctrl+O"))
        a_open.triggered.connect(self._open_file_dialog)

        a_dir = m_file.addAction("Open Light Image Sequence Folder...")
        a_dir.setShortcut(QKeySequence("Ctrl+Shift+O"))
        a_dir.triggered.connect(self._open_folder_dialog)

        m_file.addSeparator()
        a_proj_open = m_file.addAction("Open Darkroom Project (.helios.json)...")
        a_proj_open.triggered.connect(self._load_project_dialog)
        a_proj_save = m_file.addAction("Save Darkroom Project (.helios.json)...")
        a_proj_save.setShortcut(QKeySequence("Ctrl+S"))
        a_proj_save.triggered.connect(self._save_project_dialog)

        m_file.addSeparator()
        a_exp_ser = m_file.addAction("Export Stabilized SER v3...")
        a_exp_ser.triggered.connect(self._export_stabilized_ser)
        a_exp_seq = m_file.addAction("Export Pre-Processed Sequence (SER / AVI / TIFF / PNG)...")
        a_exp_seq.triggered.connect(lambda: self._export_pipp_sequence_dialog(boomerang=False))
        a_exp_boom = m_file.addAction("Export Ping-Pong Animation...")
        a_exp_boom.triggered.connect(lambda: self._export_pipp_sequence_dialog(boomerang=True))

        a_exp = m_file.addAction("Export 16-bit Master Image...")
        a_exp.setShortcut(QKeySequence("Ctrl+E"))
        a_exp.triggered.connect(self._export_dialog)

        # Edit
        m_edit = mb.addMenu("Edit")
        self._act_undo = m_edit.addAction("Undo Darkroom Adjustment")
        self._act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        self._act_undo.triggered.connect(self.undo_darkroom)

        self._act_redo = m_edit.addAction("Redo Darkroom Adjustment")
        self._act_redo.setShortcut(QKeySequence("Ctrl+Shift+Z"))
        self._act_redo.triggered.connect(self.redo_darkroom)

        m_edit.addSeparator()
        a_crop = m_edit.addAction("Crop Sequence to Drawn ROI")
        a_crop.triggered.connect(self._apply_roi_crop)
        a_dyn_crop = m_edit.addAction("DynamicCrop Processed Output to ROI")
        a_dyn_crop.triggered.connect(self._apply_output_dynamic_crop)
        a_clr = m_edit.addAction("Clear Ruler & ROI Overlays")
        a_clr.triggered.connect(self._clear_overlays)
        a_rst = m_edit.addAction("Reset All Darkroom Edits")
        a_rst.triggered.connect(self._reset_all_darkroom)

        # Calibration
        m_cal = mb.addMenu("Calibration")
        m_cal.addAction("Load Dark Frames (Master Dark)...").triggered.connect(lambda: self._load_calibration_dialog("dark"))
        m_cal.addAction("Load Bias Frames (Master Bias)...").triggered.connect(lambda: self._load_calibration_dialog("bias"))
        m_cal.addAction("Load Flat Frames (Master Flat)...").triggered.connect(lambda: self._load_calibration_dialog("flat"))
        m_cal.addSeparator()
        m_cal.addAction("Clear All Calibration Masters").triggered.connect(self._clear_calibration_masters)

        # Process
        m_proc = mb.addMenu("Process")
        m_proc.addAction("Auto-Center & Crop ROI").triggered.connect(self._run_stabilize)
        m_proc.addAction("Re-Identify Target").triggered.connect(self._run_target_identification)
        m_proc.addAction("Analyze Frame Quality").triggered.connect(self._run_analyze_quality)
        m_proc.addAction("Stack Frames").triggered.connect(self._run_stack)
        m_proc.addAction("Batch Stack All Captures to Folder...").triggered.connect(self._run_batch_stack)
        m_proc.addSeparator()
        m_proc.addAction("Combine Mono Filter Channels (L+R+G+B / IR)...").triggered.connect(self._open_lrgb_dialog)

        # View
        m_view = mb.addMenu("View")
        for idx, name in enumerate(("Stage 1: Ingest", "Stage 2: Stack", "Stage 3: Sharpen", "Stage 4: Color")):
            act = m_view.addAction(name)
            act.setShortcut(QKeySequence(f"Ctrl+{idx + 1}"))
            act.triggered.connect(lambda _=False, i=idx: self._switch_stage(i))
        m_view.addSeparator()
        m_view.addAction("Toggle Standard / Pro Studio Mode").triggered.connect(
            lambda: self._seg_ux_mode._group.button(0 if self._seg_ux_mode.currentIndex() == 1 else 1).click()
        )
        m_view.addSeparator()
        m_view.addAction("Toggle Before/After Split (S)").triggered.connect(lambda: self._btn_split.toggle())
        m_view.addAction("Toggle Side-by-Side 2-Up Compare").triggered.connect(lambda: self._btn_hud_2up.toggle())
        m_view.addAction("Toggle Optical 3.5× Loupe (L)").triggered.connect(lambda: self._btn_hud_loupe.toggle())
        m_view.addAction("Flash Before / Raw (\\)").triggered.connect(self._toggle_flash_before)
        m_view.addAction("Toggle AP Mesh (G)").triggered.connect(lambda: self._btn_ap_grid.toggle())
        m_view.addAction("Fit to Viewport (F)").triggered.connect(lambda: self._viewport.fit_to_view())
        m_view.addAction("Zoom 100% (1)").triggered.connect(lambda: self._viewport.set_zoom_100())

        # Help
        m_help = mb.addMenu("Help")
        m_help.addAction("Processing Reference").triggered.connect(self._show_migration_guide)
        m_help.addAction("Keyboard Shortcuts & Calibration Guide").triggered.connect(self._show_help_dialog)
        # Keep Python wrapper references alive so PySide6 never disposes QMenu children early
        self._menu_refs = [m_file, m_edit, m_cal, m_proc, m_view, m_help]

    # ------------------------------------------------------------------ UI Build
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_top_bar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_tool_rail())

        self._main_split = QSplitter(Qt.Orientation.Horizontal)
        self._main_split.setHandleWidth(1)
        self._left_dock = self._build_left_dock()
        self._right_dock = self._build_right_inspector()
        self._main_split.addWidget(self._left_dock)
        self._main_split.addWidget(self._build_center_workspace())
        self._main_split.addWidget(self._right_dock)
        self._main_split.setStretchFactor(0, 0)
        self._main_split.setStretchFactor(1, 1)
        self._main_split.setStretchFactor(2, 0)
        self._main_split.setSizes([248, 812, 400])

        body.addWidget(self._main_split, 1)
        root.addLayout(body, 1)
        root.addWidget(self._build_status_bar())

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(48)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(8)

        # Pure transparent minimalist Saturn emblem ONLY (no 'Helios' text, no black box)
        logo = QLabel()
        logo.setStyleSheet("background: transparent;")
        logo.setPixmap(make_brand_pixmap(32))
        logo.setToolTip("Helios")
        lay.addWidget(logo)
        lay.addSpacing(8)

        self._btn_open = QPushButton("Open")
        self._btn_open.setIcon(make_icon("open", PALETTE["text_primary"], 14))
        open_menu = QMenu(self._btn_open)
        open_menu.addAction("Open Light Capture (SER / AVI / FITS)...").triggered.connect(self._open_file_dialog)
        open_menu.addAction("Open Light Image Sequence Folder...").triggered.connect(self._open_folder_dialog)
        open_menu.addSeparator()
        open_menu.addAction("Open Darkroom Project (.helios.json)...").triggered.connect(self._load_project_dialog)
        open_menu.addAction("Save Darkroom Project (.helios.json)...").triggered.connect(self._save_project_dialog)
        open_menu.addSeparator()
        open_menu.addAction("Load Dark Frames...").triggered.connect(lambda: self._load_calibration_dialog("dark"))
        open_menu.addAction("Load Bias Frames...").triggered.connect(lambda: self._load_calibration_dialog("bias"))
        open_menu.addAction("Load Flat Frames...").triggered.connect(lambda: self._load_calibration_dialog("flat"))
        self._btn_open.setMenu(open_menu)
        lay.addWidget(self._btn_open)

        lay.addStretch(1)

        self._stepper = StageStepperWidget(["Ingest", "Stack", "Process", "Color"])
        self._stepper.stageChanged.connect(self._switch_stage)
        lay.addWidget(self._stepper)

        lay.addStretch(1)

        self._seg_ux_mode = SegmentedControl(["Std", "Pro"], default_index=0)
        self._seg_ux_mode.setFixedWidth(92)
        self._seg_ux_mode.setToolTip("Std: streamlined workflow  |  Pro: full deconvolution, masking, multi-scale & calibration controls")
        self._seg_ux_mode.currentIndexChanged.connect(self._on_ux_mode_changed)
        lay.addWidget(self._seg_ux_mode)

        self._btn_undo = QToolButton()
        self._btn_undo.setIcon(make_icon("undo", PALETTE["text_secondary"], 15))
        self._btn_undo.setToolTip("Undo Darkroom Edit (⌘Z)")
        self._btn_undo.setEnabled(False)
        self._btn_undo.clicked.connect(self.undo_darkroom)
        lay.addWidget(self._btn_undo)

        self._btn_redo = QToolButton()
        self._btn_redo.setIcon(make_icon("redo", PALETTE["text_secondary"], 15))
        self._btn_redo.setToolTip("Redo Darkroom Edit (⌘⇧Z)")
        self._btn_redo.setEnabled(False)
        self._btn_redo.clicked.connect(self.redo_darkroom)
        lay.addWidget(self._btn_redo)

        self._btn_snap = QPushButton("Snap A")
        self._btn_snap.setIcon(make_icon("snapshot", PALETTE["text_secondary"], 14))
        self._btn_snap.setToolTip("Store current result as Snapshot A for A/B compare")
        self._btn_snap.clicked.connect(self._save_snapshot_a)
        lay.addWidget(self._btn_snap)

        self._btn_cmp_a = QPushButton("A/B")
        self._btn_cmp_a.setCheckable(True)
        self._btn_cmp_a.setEnabled(False)
        self._btn_cmp_a.setToolTip("Compare Snapshot A vs Current")
        self._btn_cmp_a.toggled.connect(self._on_compare_a_toggled)
        lay.addWidget(self._btn_cmp_a)

        self._btn_split = QPushButton("Split")
        self._btn_split.setCheckable(True)
        self._btn_split.setIcon(make_icon("split", PALETTE["text_primary"], 14))
        self._btn_split.setToolTip("Toggle Before / After Split Curtain (S)")
        self._btn_split.toggled.connect(self._on_split_toggled)
        lay.addWidget(self._btn_split)

        self._btn_ap_grid = QPushButton("AP Grid")
        self._btn_ap_grid.setCheckable(True)
        self._btn_ap_grid.setChecked(True)
        self._btn_ap_grid.setIcon(make_icon("grid", PALETTE["accent_green"], 14))
        self._btn_ap_grid.setToolTip("Toggle Alignment Point Mesh (G)")
        self._btn_ap_grid.toggled.connect(lambda on: self._viewport.set_show_ap_grid(on))
        lay.addWidget(self._btn_ap_grid)

        self._btn_inspector = QPushButton()
        self._btn_inspector.setCheckable(True)
        self._btn_inspector.setChecked(True)
        self._btn_inspector.setIcon(make_icon("sidebar", PALETTE["text_primary"], 15))
        self._btn_inspector.setToolTip("Show / Hide Inspector Panel")
        self._btn_inspector.setFixedWidth(34)
        self._btn_inspector.toggled.connect(lambda on: self._right_dock.setVisible(on))
        lay.addWidget(self._btn_inspector)

        self._btn_export = QPushButton("Export")
        self._btn_export.setObjectName("PrimaryAction")
        self._btn_export.setIcon(make_icon("export", "#FFFFFF", 14))
        self._btn_export.setToolTip("Export 16-bit Master TIFF / PNG / FITS (⌘E)")
        self._btn_export.clicked.connect(self._export_dialog)
        lay.addWidget(self._btn_export)
        return bar

    def _build_tool_rail(self) -> QFrame:
        rail = QFrame()
        rail.setObjectName("ToolRail")
        rail.setFixedWidth(42)
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(5, 10, 5, 10)
        lay.setSpacing(6)

        self._rail_group = QButtonGroup(self)
        self._rail_group.setExclusive(True)

        tools = [
            ("pan", "Pan / Inspect Image", ViewportTool.PAN),
            ("roi", "Draw ROI Crop Rectangle", ViewportTool.ROI),
            ("anchor", "Draw Surface Anchor Box", ViewportTool.ANCHOR),
            ("ap_edit", "Manual AP Place / Remove (Left-click Add, Right-click Remove)", ViewportTool.AP_EDIT),
            ("measure", "Measure Distance & Angle (px)", ViewportTool.MEASURE),
        ]
        rail_btns: list[tuple[QToolButton, str]] = []
        for idx, (icon_name, tip, tool_enum) in enumerate(tools):
            tb = QToolButton()
            tb.setObjectName("RailButton")
            tb.setCheckable(True)
            tb.setIcon(make_icon(icon_name, PALETTE["text_primary"], 17))
            tb.setToolTip(tip)
            tb.setFixedSize(30, 30)
            if idx == 0:
                tb.setChecked(True)
            tb.clicked.connect(lambda _=False, t=tool_enum: self._viewport.set_tool(t))
            self._rail_group.addButton(tb, idx)
            lay.addWidget(tb)
            rail_btns.append((tb, icon_name))

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background-color: {PALETTE['border']}; max-height: 1px;")
        lay.addWidget(sep)

        btn_grid = QToolButton()
        btn_grid.setObjectName("RailButton")
        btn_grid.setCheckable(True)
        btn_grid.setIcon(make_icon("grid", PALETTE["text_secondary"], 17))
        btn_grid.setToolTip("Toggle Measurement Reticle Grid")
        btn_grid.setFixedSize(30, 30)
        btn_grid.toggled.connect(lambda on: self._viewport.set_show_measure_grid(on))
        lay.addWidget(btn_grid)

        btn_fit = QToolButton()
        btn_fit.setObjectName("RailButton")
        btn_fit.setIcon(make_icon("zoom_fit", PALETTE["text_primary"], 17))
        btn_fit.setToolTip("Fit Image to Viewport (F)")
        btn_fit.setFixedSize(30, 30)
        btn_fit.clicked.connect(lambda: self._viewport.fit_to_view())
        lay.addWidget(btn_fit)

        btn_100 = QToolButton()
        btn_100.setObjectName("RailButton")
        btn_100.setIcon(make_icon("zoom_100", PALETTE["text_primary"], 17))
        btn_100.setToolTip("Zoom 100% Native Pixels (1)")
        btn_100.setFixedSize(30, 30)
        btn_100.clicked.connect(lambda: self._viewport.set_zoom_100())
        lay.addWidget(btn_100)

        btn_clr = QToolButton()
        btn_clr.setObjectName("RailButton")
        btn_clr.setIcon(make_icon("clear", PALETTE["text_secondary"], 16))
        btn_clr.setToolTip("Clear Ruler & ROI Overlays")
        btn_clr.setFixedSize(30, 30)
        btn_clr.clicked.connect(self._clear_overlays)
        lay.addWidget(btn_clr)
        lay.addStretch(1)
        return rail

    def _build_left_dock(self) -> QFrame:
        dock = QFrame()
        dock.setObjectName("DockPanel")
        dock.setMinimumWidth(238)
        dock.setMaximumWidth(300)
        lay = QVBoxLayout(dock)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        cap_wrap = QWidget()
        qlay = QVBoxLayout(cap_wrap)
        qlay.setContentsMargins(10, 10, 10, 8)
        qlay.setSpacing(6)

        q_top = QHBoxLayout()
        q_hdr = QLabel("CAPTURES")
        q_hdr.setObjectName("SectionTitle")
        self._queue_count_lbl = QLabel("0 clips")
        self._queue_count_lbl.setStyleSheet(f"color: {PALETTE['text_muted']}; font-size: 10px;")
        q_top.addWidget(q_hdr)
        q_top.addStretch(1)
        q_top.addWidget(self._queue_count_lbl)
        qlay.addLayout(q_top)

        self._cap_stack = QStackedWidget()
        cap_empty = QFrame()
        cap_empty.setStyleSheet(
            f"QFrame {{ background-color: {PALETTE['bg_input']}; border: 1px dashed rgba(128,174,245,0.24); border-radius: 8px; }}"
        )
        ce_l = QVBoxLayout(cap_empty)
        ce_l.setContentsMargins(12, 18, 12, 18)
        ce_l.setSpacing(6)
        ce_l.addStretch(1)
        ce_icon = QLabel()
        ce_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ce_icon.setStyleSheet("border: none; background: transparent;")
        ce_icon.setPixmap(make_brand_pixmap(32))
        ce_title = QLabel("No clips loaded")
        ce_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ce_title.setStyleSheet(f"border: none; background: transparent; color: {PALETTE['text_primary']}; font-size: 11.5px; font-weight: 600;")
        ce_sub = QLabel("Drop SER, MP4, AVI, FITS,\nRAW, TIFF, PNG, or JPG here")
        ce_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ce_sub.setStyleSheet(f"border: none; background: transparent; color: {PALETTE['text_muted']}; font-size: 10px;")
        ce_l.addWidget(ce_icon)
        ce_l.addWidget(ce_title)
        ce_l.addWidget(ce_sub)
        ce_l.addStretch(1)

        self._capture_list = QListWidget()
        self._capture_list.setIconSize(QSize(38, 38))
        self._capture_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._capture_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._capture_list.customContextMenuRequested.connect(self._on_capture_context_menu)
        self._capture_list.currentRowChanged.connect(self._on_capture_selected)
        self._cap_stack.addWidget(cap_empty)
        self._cap_stack.addWidget(self._capture_list)
        qlay.addWidget(self._cap_stack, 1)

        cap_btn_row = QHBoxLayout()
        cap_btn_row.setSpacing(4)
        btn_add_cap = QPushButton("+ Import Clip")
        btn_add_cap.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {PALETTE['bg_input']};
                border: 1px dashed {PALETTE['border_strong']};
                border-radius: 6px;
                color: {PALETTE['text_secondary']};
                padding: 7px 6px;
                font-size: 10.5px;
            }}
            QPushButton:hover {{
                border-color: {PALETTE['accent_blue']};
                color: {PALETTE['text_primary']};
            }}
            """
        )
        btn_add_cap.setToolTip("Open SER, MP4/MOV/AVI, FITS, RAW/DNG/CR2/CR3/NEF/ARW, TIFF, PNG, or JPG")
        btn_add_cap.clicked.connect(self._open_file_dialog)
        self._btn_join_clips = QPushButton("Join")
        self._btn_join_clips.setObjectName("MiniPill")
        self._btn_join_clips.setToolTip("Concatenate queued capture clips into one continuous stream")
        self._btn_join_clips.clicked.connect(self._join_queued_captures)
        self._btn_lrgb = QPushButton("LRGB")
        self._btn_lrgb.setObjectName("MiniPill")
        self._btn_lrgb.setToolTip("Combine mono L/R/G/B/IR/CH4 filter stacks with sub-pixel auto-alignment")
        self._btn_lrgb.clicked.connect(self._open_lrgb_dialog)
        cap_btn_row.addWidget(btn_add_cap, 2)
        cap_btn_row.addWidget(self._btn_join_clips, 1)
        cap_btn_row.addWidget(self._btn_lrgb, 1)
        qlay.addLayout(cap_btn_row)
        lay.addWidget(cap_wrap, 1)

        # Compact Observatory Session Telemetry Card (fills empty left bay with live D/B/F, FWHM, SNR & Target state)
        tel_wrap = QWidget()
        tel_lay = QVBoxLayout(tel_wrap)
        tel_lay.setContentsMargins(10, 0, 10, 8)
        tel_lay.setSpacing(5)
        tel_card = QFrame()
        tel_card.setObjectName("Card")
        tc_lay = QVBoxLayout(tel_card)
        tc_lay.setContentsMargins(9, 7, 9, 7)
        tc_lay.setSpacing(5)
        tc_hdr = QLabel("SESSION TELEMETRY")
        tc_hdr.setObjectName("SectionTitle")
        tc_lay.addWidget(tc_hdr)

        tg = QGridLayout()
        tg.setHorizontalSpacing(6)
        tg.setVerticalSpacing(3)
        self._tel_labels: dict[str, QLabel] = {}
        for r_i, (cap_t, k_t) in enumerate((("Target", "target"), ("Seeing", "fwhm"), ("SNR", "snr"), ("Stack", "stack"))):
            kl = QLabel(cap_t)
            kl.setObjectName("MutedLabel")
            vl = QLabel("—")
            vl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            vl.setStyleSheet(f"font-family: Menlo, 'SF Mono', monospace; font-size: 10px; color: {PALETTE['text_primary']};")
            tg.addWidget(kl, r_i, 0)
            tg.addWidget(vl, r_i, 1)
            self._tel_labels[k_t] = vl
        tc_lay.addLayout(tg)

        cal_pill_row = QHBoxLayout()
        cal_pill_row.setSpacing(4)
        self._tel_cal_pills: dict[str, QLabel] = {}
        for kind, lbl_t in (("dark", "DARK"), ("bias", "BIAS"), ("flat", "FLAT")):
            cp = QLabel(f"● {lbl_t}")
            cp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cp.setStyleSheet(
                f"background-color: transparent; color: {PALETTE['text_muted']}; "
                f"border: none; padding: 2px 3px; "
                f"font-family: Menlo, 'SF Mono', monospace; font-size: 9px; font-weight: 600;"
            )
            cal_pill_row.addWidget(cp, 1)
            self._tel_cal_pills[kind] = cp
        tc_lay.addLayout(cal_pill_row)
        tel_lay.addWidget(tel_card)
        lay.addWidget(tel_wrap)

        meta_sec = CollapsibleSection("Capture Metadata", expanded=True)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        self._meta_labels: dict[str, QLabel] = {}
        fields = [
            ("Format", "format"),
            ("Resolution", "resolution"),
            ("Frames", "frames"),
            ("FPS", "fps"),
            ("Duration", "duration"),
            ("Sensor", "sensor"),
            ("Optics", "optics"),
        ]
        for row, (caption, key) in enumerate(fields):
            k_lbl = QLabel(caption)
            k_lbl.setObjectName("MutedLabel")
            v_lbl = QLabel("—")
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            v_lbl.setMinimumWidth(0)
            v_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            v_lbl.setStyleSheet(f"font-family: Menlo, 'SF Mono', monospace; font-size: 10px; color: {PALETTE['text_primary']};")
            grid.addWidget(k_lbl, row, 0)
            grid.addWidget(v_lbl, row, 1)
            self._meta_labels[key] = v_lbl
        meta_sec.body_layout().addLayout(grid)
        lay.addWidget(meta_sec)
        return dock

    def _build_center_workspace(self) -> QWidget:
        center = QWidget()
        lay = QVBoxLayout(center)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        bay = QFrame()
        bay.setObjectName("ViewportBay")
        bay_lay = QVBoxLayout(bay)
        bay_lay.setContentsMargins(10, 10, 10, 8)
        bay_lay.setSpacing(6)

        well = QFrame()
        well.setObjectName("ViewportWell")
        well_lay = QVBoxLayout(well)
        well_lay.setContentsMargins(2, 2, 2, 2)
        self._viewport = DarkroomViewport()
        self._viewport.cursorMoved.connect(self._on_cursor_moved)
        self._viewport.zoomChanged.connect(self._on_zoom_changed)
        self._viewport.anchorChanged.connect(self._on_anchor_drawn)
        self._viewport.roiChanged.connect(self._on_roi_drawn)
        self._viewport.apPointAdded.connect(self._on_manual_ap_added)
        self._viewport.apPointRemoved.connect(self._on_manual_ap_removed)
        well_lay.addWidget(self._viewport)
        bay_lay.addWidget(well, 1)

        scrub_bar = QFrame()
        scrub_bar.setObjectName("Card")
        scrub_bar.setFixedHeight(34)
        scrub = QHBoxLayout(scrub_bar)
        scrub.setContentsMargins(8, 3, 8, 3)
        scrub.setSpacing(6)

        self._btn_prev = QToolButton()
        self._btn_prev.setIcon(make_icon("prev", PALETTE["text_primary"], 13))
        self._btn_prev.clicked.connect(lambda: self._seek_frame(self._current_frame_idx - 1))

        self._btn_play = QToolButton()
        self._btn_play.setCheckable(True)
        self._btn_play.setIcon(make_icon("play", PALETTE["text_primary"], 13))
        self._btn_play.setToolTip("Play / Pause (Space)")
        self._btn_play.toggled.connect(self._on_play_toggled)

        self._btn_next = QToolButton()
        self._btn_next.setIcon(make_icon("next", PALETTE["text_primary"], 13))
        self._btn_next.clicked.connect(lambda: self._seek_frame(self._current_frame_idx + 1))

        self._frame_slider = TimelineScrubber()
        self._frame_slider.valueChanged.connect(self._seek_frame)

        self._frame_counter_lbl = QLabel("Frame 0 / 0")
        self._frame_counter_lbl.setObjectName("ValueBadge")

        self._btn_qual_dock = QPushButton("Seeing")
        self._btn_qual_dock.setObjectName("MiniPill")
        self._btn_qual_dock.setCheckable(True)
        self._btn_qual_dock.setChecked(True)
        self._btn_qual_dock.setToolTip("Show / hide the Frame Quality seeing graph (auto-compacts during editing)")
        self._btn_qual_dock.toggled.connect(lambda on: self._quality_dock_frame.setVisible(on))

        hud = QFrame()
        hud.setObjectName("ViewportHud")
        hud_l = QHBoxLayout(hud)
        hud_l.setContentsMargins(3, 1, 3, 1)
        hud_l.setSpacing(1)
        for h_txt, h_tip, h_fn in (
            ("−", "Zoom Out", lambda: self._viewport.zoom_by(1.0 / 1.25)),
            ("Fit", "Fit to Viewport (F)", lambda: self._viewport.fit_to_view()),
            ("1:1", "Zoom 100% (1)", lambda: self._viewport.set_zoom_100()),
            ("+", "Zoom In", lambda: self._viewport.zoom_by(1.25)),
        ):
            hb = QPushButton(h_txt)
            hb.setObjectName("HudBtn")
            hb.setToolTip(h_tip)
            hb.clicked.connect(h_fn)
            hud_l.addWidget(hb)
        self._btn_hud_loupe = QPushButton("Loupe")
        self._btn_hud_loupe.setObjectName("HudBtn")
        self._btn_hud_loupe.setCheckable(True)
        self._btn_hud_loupe.setToolTip("Toggle 3.5× Optical Pixel Inspection Loupe (L)")
        self._btn_hud_loupe.toggled.connect(lambda on: self._viewport.set_show_loupe(on))
        hud_l.addWidget(self._btn_hud_loupe)
        self._btn_hud_2up = QPushButton("2-Up")
        self._btn_hud_2up.setObjectName("HudBtn")
        self._btn_hud_2up.setCheckable(True)
        self._btn_hud_2up.setToolTip("Toggle Side-by-Side Before | After Compare")
        self._btn_hud_2up.toggled.connect(self._on_2up_toggled)
        hud_l.addWidget(self._btn_hud_2up)
        self._btn_hud_clip = QPushButton("Clip")
        self._btn_hud_clip.setObjectName("HudBtn")
        self._btn_hud_clip.setCheckable(True)
        self._btn_hud_clip.setToolTip("Toggle Highlight Clipping Blinkies (>99.5% red zebra overlay)")
        self._btn_hud_clip.toggled.connect(lambda on: self._viewport.set_show_clipping(on))
        hud_l.addWidget(self._btn_hud_clip)

        scrub.addWidget(self._btn_prev)
        scrub.addWidget(self._btn_play)
        scrub.addWidget(self._btn_next)
        scrub.addWidget(self._frame_slider, 1)
        scrub.addWidget(self._frame_counter_lbl)
        scrub.addWidget(hud)
        scrub.addWidget(self._btn_qual_dock)
        bay_lay.addWidget(scrub_bar)

        lay.addWidget(bay, 1)

        self._quality_dock_frame = QFrame()
        self._quality_dock_frame.setStyleSheet(f"background-color: {PALETTE['bg_panel']}; border-top: 1px solid {PALETTE['border']};")
        self._quality_dock_frame.setFixedHeight(140)
        q_lay = QVBoxLayout(self._quality_dock_frame)
        q_lay.setContentsMargins(0, 0, 0, 0)
        self._quality_graph = QualityGraphWidget()
        self._quality_graph.cutoffChanged.connect(self._on_graph_cutoff_changed)
        q_lay.addWidget(self._quality_graph)
        lay.addWidget(self._quality_dock_frame)
        return center

    def _build_right_inspector(self) -> QFrame:
        dock = QFrame()
        dock.setObjectName("InspectorDock")
        dock.setMinimumWidth(368)
        dock.setMaximumWidth(450)
        lay = QVBoxLayout(dock)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self._histogram = HistogramWidget()
        self._histogram.levelsChanged.connect(self._on_histogram_levels_changed)
        self._histogram.autoStretchRequested.connect(self._auto_stretch_histogram)
        h_wrap = QFrame()
        h_wrap.setObjectName("PanelSection")
        hw_lay = QVBoxLayout(h_wrap)
        hw_lay.setContentsMargins(0, 0, 0, 0)
        hw_lay.setSpacing(0)
        hw_lay.addWidget(self._histogram)
        self._advisor_lbl = QLabel("Tip: Open or drop a .SER, .MP4, .AVI, .FITS, .JPG, or .PNG to begin.")
        self._advisor_lbl.setWordWrap(True)
        self._advisor_lbl.setStyleSheet(
            f"background-color: {PALETTE['bg_input']}; color: {PALETTE['text_secondary']}; "
            f"border-top: 1px solid {PALETTE['border']}; padding: 5px 10px; font-size: 10.5px;"
        )
        hw_lay.addWidget(self._advisor_lbl)
        lay.addWidget(h_wrap)

        self._inspector_scrolls: list[QScrollArea] = []
        self._inspector_stack = QStackedWidget()
        for panel in (
            self._build_stage1_ingest_panel(),
            self._build_stage2_stack_panel(),
            self._build_stage3_sharpen_panel(),
            self._build_stage4_color_panel(),
        ):
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            sc.setWidget(panel)
            self._inspector_scrolls.append(sc)
            sticky_hdr = getattr(panel, "_sticky_header", None)
            if sticky_hdr is not None:
                wrap = QWidget()
                wl = QVBoxLayout(wrap)
                wl.setContentsMargins(0, 0, 0, 0)
                wl.setSpacing(0)
                wl.addWidget(sticky_hdr)
                wl.addWidget(sc, 1)
                self._inspector_stack.addWidget(wrap)
            else:
                self._inspector_stack.addWidget(sc)
        self._inspector_scroll = self._inspector_scrolls[0]
        lay.addWidget(self._inspector_stack, 1)
        # Prevent long combo item strings from forcing horizontal overflow across OS font metrics
        for cb in dock.findChildren(QComboBox):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(10)
            cb.setMinimumWidth(0)

        # Pinned sticky stage action footer (primary CTA always reachable without scrolling!)
        footer = QFrame()
        footer.setObjectName("StageFooter")
        footer.setFixedHeight(42)
        f_lay = QVBoxLayout(footer)
        f_lay.setContentsMargins(10, 6, 10, 6)
        self._stage_footer_stack = QStackedWidget()

        def _make_footer(btns: list[tuple[str, bool, Callable[[], None]]]) -> QWidget:
            fw = QWidget()
            fl = QHBoxLayout(fw)
            fl.setContentsMargins(0, 0, 0, 0)
            fl.setSpacing(6)
            for txt, primary, fn in btns:
                b = QPushButton(txt)
                if primary:
                    b.setObjectName("PrimaryAction")
                b.clicked.connect(fn)
                fl.addWidget(b, 2 if primary else 1)
            return fw

        self._stage_footer_stack.addWidget(_make_footer([
            ("Auto-Center && Crop →", True, self._run_stabilize),
            ("Skip to Stack", False, lambda: self._switch_stage(1)),
        ]))
        self._stage_footer_stack.addWidget(_make_footer([
            ("Analyze Quality", False, self._run_analyze_quality),
            ("Stack Frames →", True, self._run_stack),
        ]))
        self._stage_footer_stack.addWidget(_make_footer([
            ("Reset Wavelets", False, self._reset_wavelets),
            ("Color && Tone →", True, lambda: self._switch_stage(3)),
        ]))
        self._stage_footer_stack.addWidget(_make_footer([
            ("Auto RGB + Bal", False, lambda: (self._apply_auto_rgb_to_sliders(), self._apply_auto_rgb_balance())),
            ("Export 16-bit Master", True, self._export_dialog),
        ]))
        f_lay.addWidget(self._stage_footer_stack)
        lay.addWidget(footer)
        return dock

    def _build_stage1_ingest_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Calibration Frames (Dark / Bias / Flat)
        s_cal = CollapsibleSection("Calibration Frames", expanded=False, show_reset=True)
        s_cal.resetClicked.connect(self._clear_calibration_masters)
        lc = s_cal.body_layout()

        self._chk_cal_enable = ToggleSwitch("Apply Master Calibration", checked=True, bold=True)
        self._chk_cal_enable.toggled.connect(self._on_calibration_toggled)
        lc.addWidget(self._chk_cal_enable)

        self._cal_status_lbls: dict[str, QLabel] = {}
        for kind, caption in (("dark", "Dark"), ("bias", "Bias"), ("flat", "Flat")):
            row = QHBoxLayout()
            row.setSpacing(5)
            cap_lbl = QLabel(caption)
            cap_lbl.setFixedWidth(34)
            cap_lbl.setObjectName("MutedLabel")
            st_lbl = QLabel("None")
            st_lbl.setStyleSheet(f"font-family: Menlo, 'SF Mono', monospace; font-size: 10px; color: {PALETTE['text_muted']};")
            btn_load = QPushButton("Load…")
            btn_load.setStyleSheet("padding: 2px 8px; font-size: 10px;")
            btn_load.clicked.connect(lambda _=False, k=kind: self._load_calibration_dialog(k))
            btn_clr = QToolButton()
            btn_clr.setIcon(make_icon("clear", PALETTE["text_muted"], 12))
            btn_clr.setFixedSize(20, 20)
            btn_clr.setToolTip(f"Clear Master {caption}")
            btn_clr.clicked.connect(lambda _=False, k=kind: self._clear_single_calibration(k))
            row.addWidget(cap_lbl)
            row.addWidget(st_lbl, 1)
            row.addWidget(btn_load)
            row.addWidget(btn_clr)
            lc.addLayout(row)
            self._cal_status_lbls[kind] = st_lbl

        lay.addWidget(s_cal)

        # Pre-Process & Stabilize
        s1 = CollapsibleSection("Pre-Process & Stabilize", expanded=True)
        l1 = s1.body_layout()
        l1.addWidget(QLabel("Pre-Process Profile"))
        self._combo_pipp_preset = QComboBox()
        self._combo_pipp_preset.addItems([
            "Custom",
            "Planetary (Center & Crop)",
            "Solar / Lunar Full Disc",
            "Solar / Lunar Close-Up",
            "Solar / Lunar Cut-Off",
        ])
        self._combo_pipp_preset.setCurrentIndex(1)
        self._combo_pipp_preset.currentIndexChanged.connect(self._on_pipp_preset_changed)
        l1.addWidget(self._combo_pipp_preset)

        l1.addWidget(QLabel("Bayer Matrix Pattern"))
        self._combo_bayer = QComboBox()
        self._combo_bayer.addItems(["Auto (Header)", "MONO", "BAYER_RGGB", "BAYER_GRBG", "BAYER_GBRG", "BAYER_BGGR"])
        self._combo_bayer.currentIndexChanged.connect(self._on_bayer_changed)
        l1.addWidget(self._combo_bayer)

        l1.addWidget(QLabel("Color Interpolation"))
        self._combo_debayer_algo = QComboBox()
        self._combo_debayer_algo.addItems([d.value for d in DebayerAlgorithm])
        self._combo_debayer_algo.currentIndexChanged.connect(self._on_debayer_algo_changed)
        l1.addWidget(self._combo_debayer_algo)

        l1.addWidget(QLabel("Mono Conversion"))
        self._combo_pipp_mono = QComboBox()
        self._combo_pipp_mono.addItems(["Color (RGB)", "Mono (Luminance)", "Mono (Red)", "Mono (Green)", "Mono (Blue)"])
        l1.addWidget(self._combo_pipp_mono)

        l1.addWidget(QLabel("Stabilization Mode"))
        self._seg_stab_mode = SegmentedControl(["Auto", "Planet (COG)", "Surface"], default_index=0)
        l1.addWidget(self._seg_stab_mode)

        l1.addWidget(QLabel("Centering Algorithm"))
        self._combo_center_method = QComboBox()
        self._combo_center_method.addItems([m.value for m in CenterMethod])
        l1.addWidget(self._combo_center_method)

        l1.addWidget(QLabel("Auto-Frame & Crop"))
        self._combo_crop_preset = QComboBox()
        self._combo_crop_preset.addItems([c.value for c in CropPreset])
        self._combo_crop_preset.setCurrentText(CropPreset.AUTO_AOI.value)
        self._combo_crop_preset.currentIndexChanged.connect(self._on_crop_preset_changed)
        l1.addWidget(self._combo_crop_preset)

        self._sl_crop_padding = DarkroomSlider("Sky Margin (Less Crop →)", 1.15, 3.50, 1.75, step=0.05, decimals=2, suffix="×")
        self._sl_crop_padding.setToolTip("Higher values keep more surrounding dark sky & moons around the planet (less cropping)")
        l1.addWidget(self._sl_crop_padding)

        self._chk_auto_detect_thresh = ToggleSwitch("Auto Target Threshold", checked=True)
        self._chk_auto_detect_thresh.setToolTip("Automatically choose background threshold unless a dim target fails detection")
        self._sl_detect_thresh = DarkroomSlider("Object Detect Threshold (1–255)", 1, 255, 24, step=1, decimals=0)
        self._sl_detect_thresh.setEnabled(False)
        self._chk_auto_detect_thresh.toggled.connect(lambda on: self._sl_detect_thresh.setEnabled(not on))
        l1.addWidget(self._chk_auto_detect_thresh)
        l1.addWidget(self._sl_detect_thresh)

        self._btn_test_detect = QPushButton("Test Target Threshold")
        self._btn_test_detect.setObjectName("MiniPill")
        self._btn_test_detect.setToolTip("Preview target bounding box & pixel count at active threshold")
        self._btn_test_detect.clicked.connect(self._test_detect_threshold)
        l1.addWidget(self._btn_test_detect)

        self._chk_pipp_equalize = ToggleSwitch("Equalize Brightness (Clouds)", checked=False)
        self._chk_pipp_equalize.setToolTip("Stabilize frame-to-frame brightness across passing clouds")
        l1.addWidget(self._chk_pipp_equalize)

        self._sl_pipp_keep = DarkroomSlider("Pre-Filter Keep Best", 50, 100, 100, step=5, decimals=0, suffix="%")
        self._sl_pipp_keep.setToolTip("Discard worst blurred frames before centering")
        l1.addWidget(self._sl_pipp_keep)

        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(4)
        self._btn_stabilize = QPushButton("Auto-Center && Crop")
        self._btn_stabilize.setObjectName("PrimaryAction")
        self._btn_stabilize.clicked.connect(self._run_stabilize)
        self._btn_crop_roi = QPushButton("Crop ROI")
        self._btn_crop_roi.setEnabled(False)
        self._btn_crop_roi.setToolTip("Crop capture to the drawn ROI rectangle")
        self._btn_crop_roi.clicked.connect(self._apply_roi_crop)
        self._btn_uncrop_roi = QPushButton("Uncrop")
        self._btn_uncrop_roi.setEnabled(False)
        self._btn_uncrop_roi.setToolTip("Restore original full-frame capture framing")
        self._btn_uncrop_roi.clicked.connect(self._reset_roi_crop)
        for _b in (self._btn_stabilize, self._btn_crop_roi, self._btn_uncrop_roi):
            _b.setMinimumWidth(0)
            _b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn_row1.addWidget(self._btn_stabilize, 2)
        btn_row1.addWidget(self._btn_crop_roi, 1)
        btn_row1.addWidget(self._btn_uncrop_roi, 1)
        l1.addLayout(btn_row1)
        lay.addWidget(s1)

        s_pipp_adv = CollapsibleSection("Frame Trim & Filters", expanded=False)
        lp = s_pipp_adv.body_layout()

        rng_row = QHBoxLayout()
        rng_row.setSpacing(4)
        lbl_f0 = QLabel("Frames:")
        lbl_f0.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._sp_pipp_start = ArrowStepper(0, 99999, 0, step=1, decimals=0, tooltip="Input Start Frame (0-based)")
        lbl_to = QLabel("–")
        lbl_to.setStyleSheet(f"color: {PALETTE['text_muted']}; font-size: 10.5px;")
        self._sp_pipp_end = ArrowStepper(0, 99999, 0, step=1, decimals=0, tooltip="Input End Frame (0 = auto end)")
        rng_row.addWidget(lbl_f0)
        rng_row.addWidget(self._sp_pipp_start)
        rng_row.addWidget(lbl_to)
        rng_row.addWidget(self._sp_pipp_end)
        rng_row.addStretch(1)
        lp.addLayout(rng_row)

        self._chk_pipp_reject = ToggleSwitch("Reject Blank / Clipped Frames", checked=False)
        lp.addWidget(self._chk_pipp_reject)

        self._sl_pipp_cloud = DarkroomSlider("Drop Cloud-Dim Frames % (0=Off)", 0, 90, 0, step=5, decimals=0, suffix="%")
        self._sl_pipp_cloud.setToolTip("Drop frames darker than X% of sequence median foreground brightness")
        lp.addWidget(self._sl_pipp_cloud)

        self._chk_pipp_median = ToggleSwitch("3×3 Median Hot-Pixel Filter", checked=False)
        lp.addWidget(self._chk_pipp_median)

        self._sl_pipp_gamma = DarkroomSlider("Pre-Gamma", 0.40, 2.20, 1.00, step=0.05, decimals=2)
        lp.addWidget(self._sl_pipp_gamma)

        self._sl_pipp_stretch = DarkroomSlider("Pre-Stretch White % (0=Off)", 0, 100, 0, step=5, decimals=0, suffix="%")
        lp.addWidget(self._sl_pipp_stretch)

        orient_lbl = QLabel("Pre-Orientation (Flip / Rotate 90° Before Track)")
        orient_lbl.setWordWrap(True)
        lp.addWidget(orient_lbl)
        orient_row = QHBoxLayout()
        orient_row.setSpacing(6)
        self._chk_pipp_flip_h = ToggleSwitch("Flip H", checked=False)
        self._chk_pipp_flip_v = ToggleSwitch("Flip V", checked=False)
        orient_row.addWidget(self._chk_pipp_flip_h)
        orient_row.addWidget(self._chk_pipp_flip_v)
        orient_row.addStretch(1)
        lp.addLayout(orient_row)
        self._seg_pipp_rot = SegmentedControl(["0°", "90°", "180°", "270°"], default_index=0)
        lp.addWidget(self._seg_pipp_rot)

        lp.addWidget(QLabel("Sequence & Animation Export"))
        self._combo_pipp_order = QComboBox()
        self._combo_pipp_order.addItems(["Forward", "Reverse", "Ping-Pong (Fwd+Rev)", "Loop 2x"])
        lp.addWidget(self._combo_pipp_order)

        fps_row = QHBoxLayout()
        fps_row.setSpacing(6)
        lbl_fps = QLabel("Export FPS:")
        lbl_fps.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._sp_pipp_fps = ArrowStepper(1, 120, 25, step=5, decimals=0, tooltip="Output animation frame rate (1–120 FPS)")
        self._chk_pipp_overlay = ToggleSwitch("Frame Stamp", checked=False)
        self._chk_pipp_overlay.setToolTip("Burn frame index & elapsed seconds onto exported video/frames")
        fps_row.addWidget(lbl_fps)
        fps_row.addWidget(self._sp_pipp_fps)
        fps_row.addStretch(1)
        fps_row.addWidget(self._chk_pipp_overlay)
        lp.addLayout(fps_row)

        self._btn_export_pipp = QPushButton("Export Centered AVI / SER…")
        self._btn_export_pipp.setObjectName("SubtleAction")
        self._btn_export_pipp.setToolTip("Save centered clip as uncompressed AVI, SER v3, or TIFF/PNG sequence")
        self._btn_export_pipp.clicked.connect(lambda: self._export_pipp_sequence_dialog(boomerang=False))
        lp.addWidget(self._btn_export_pipp)
        lay.addWidget(s_pipp_adv)

        # Target Profile Analyzer
        s2 = CollapsibleSection("Target Profile Analyzer", expanded=True)
        l2 = s2.body_layout()

        ai_card = QFrame()
        ai_card.setObjectName("Card")
        ac_lay = QVBoxLayout(ai_card)
        ac_lay.setContentsMargins(10, 8, 10, 8)
        ac_lay.setSpacing(4)

        self._ai_summary_lbl = QLabel("Target: —")
        self._ai_summary_lbl.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {PALETTE['text_primary']};")
        self._ai_features_lbl = QLabel("Load a capture to inspect geometry & spectral profile.")
        self._ai_features_lbl.setObjectName("MutedLabel")
        self._ai_features_lbl.setWordWrap(True)
        self._ai_notes_lbl = QLabel("")
        self._ai_notes_lbl.setWordWrap(True)
        self._ai_notes_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 11px;")

        ac_lay.addWidget(self._ai_summary_lbl)
        ac_lay.addWidget(self._ai_features_lbl)
        ac_lay.addWidget(self._ai_notes_lbl)
        l2.addWidget(ai_card)

        self._combo_target_override = QComboBox()
        self._combo_target_override.addItems([
            "Target Profile: Auto",
            "Jupiter",
            "Saturn",
            "Mars",
            "Venus / Mercury",
            "Lunar Surface",
            "Solar Surface",
            "Uranus / Neptune",
        ])
        self._combo_target_override.currentIndexChanged.connect(self._on_target_override_changed)
        l2.addWidget(self._combo_target_override)

        btn_row = QHBoxLayout()
        btn_reanalyze = QPushButton("Re-Identify")
        btn_reanalyze.clicked.connect(self._run_target_identification)
        self._btn_apply_ai = QPushButton("Apply Profile Preset")
        self._btn_apply_ai.setObjectName("SubtleAction")
        self._btn_apply_ai.clicked.connect(self._apply_ai_preset)
        for _b in (btn_reanalyze, self._btn_apply_ai):
            _b.setMinimumWidth(0)
            _b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn_row.addWidget(btn_reanalyze, 1)
        btn_row.addWidget(self._btn_apply_ai, 2)
        l2.addLayout(btn_row)
        lay.addWidget(s2)
        lay.addStretch(1)
        return w

    def _build_stage2_stack_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        s1 = CollapsibleSection("Quality Analysis", expanded=True)
        l1 = s1.body_layout()
        l1.addWidget(QLabel("Sharpness Estimator"))
        self._seg_quality_metric = SegmentedControl(["Laplace", "Tenengrad", "Brenner", "FFT"], default_index=0)
        l1.addWidget(self._seg_quality_metric)

        self._sl_noise_robust = DarkroomSlider("Noise Robust", 1, 8, 4, step=1, decimals=0)
        l1.addWidget(self._sl_noise_robust)

        self._chk_qual_norm_bright = ToggleSwitch("Normalize Brightness Before Ranking", checked=False)
        self._chk_qual_norm_bright.setToolTip("Equalize frame brightness so passing clouds do not distort sharpness rankings")
        l1.addWidget(self._chk_qual_norm_bright)

        self._chk_auto_quality = ToggleSwitch("Auto-Analyze Quality on Load/Crop", checked=False)
        self._chk_auto_quality.setToolTip("Keep off for instant clip loading; turn on only if you want automatic quality scoring")
        l1.addWidget(self._chk_auto_quality)

        self._qual_summary_lbl = QLabel("Quality: Pending analysis")
        self._qual_summary_lbl.setObjectName("MutedLabel")
        self._qual_summary_lbl.setStyleSheet("font-family: Menlo, 'SF Mono', monospace; font-size: 10px;")
        self._qual_summary_lbl.setWordWrap(True)
        l1.addWidget(self._qual_summary_lbl)

        q_btn_row = QHBoxLayout()
        q_btn_row.setSpacing(5)
        self._btn_analyze = QPushButton("Analyze Quality")
        self._btn_analyze.setObjectName("SubtleAction")
        self._btn_analyze.clicked.connect(lambda: self._run_analyze_quality(auto_silent=False))
        self._btn_apply_rec_pct = QPushButton("Use Rec. %")
        self._btn_apply_rec_pct.setEnabled(False)
        self._btn_apply_rec_pct.setToolTip("Set stack percentage automatically from analyzed seeing curve")
        self._btn_apply_rec_pct.clicked.connect(self._apply_recommended_stack_pct)
        self._rec_keep_pct = 30.0
        q_btn_row.addWidget(self._btn_analyze, 2)
        q_btn_row.addWidget(self._btn_apply_rec_pct, 1)
        l1.addLayout(q_btn_row)
        lay.addWidget(s1)

        s2 = CollapsibleSection("Multi-AP Stacking & Drizzle", expanded=True)
        l2 = s2.body_layout()

        self._sl_keep_pct = DarkroomSlider("Stack Ratio (Best %)", 5, 100, 30, step=1, decimals=0, suffix="%")
        self._sl_keep_pct.setToolTip("Keep top N% sharpest frames. Good sky: 30–50%. Wobbly seeing: 10–25%.")
        self._sl_keep_pct.valueChanged.connect(self._on_slider_cutoff_changed)
        l2.addWidget(self._sl_keep_pct)

        self._sl_max_frames = DarkroomSlider("Max Best Frames (0 = Use %)", 0, 4000, 0, step=25, decimals=0)
        self._sl_max_frames.setToolTip("Fixed frame cap for stacking (0 uses Stack Ratio %)")
        l2.addWidget(self._sl_max_frames)

        self._sl_ap_size = DarkroomSlider("AP Box Size", 16, 104, 40, step=2, decimals=0, suffix=" px")
        self._sl_ap_size.setToolTip("Size of local tracking patches (e.g. 24 px for Saturn rings, 48–64 px for Jupiter/Moon)")
        self._sl_ap_size.valueChanged.connect(lambda _v: self._refresh_ap_preview())
        l2.addWidget(self._sl_ap_size)

        ap_preset_row = QHBoxLayout()
        ap_preset_row.setSpacing(4)
        for sz in (24, 32, 48, 64):
            ap_p = QPushButton(f"{sz} px")
            ap_p.setObjectName("MiniPill")
            ap_p.setToolTip(f"Set AP Box Size to {sz} px")
            ap_p.clicked.connect(lambda _=False, s=sz: self._sl_ap_size.setValue(float(s)))
            ap_preset_row.addWidget(ap_p, 1)
        l2.addLayout(ap_preset_row)

        self._sl_min_bright = DarkroomSlider("Min AP Brightness", 0.01, 0.35, 0.08, step=0.01, decimals=2)
        self._sl_min_bright.valueChanged.connect(self._on_min_bright_float_changed)
        l2.addWidget(self._sl_min_bright)

        mb_u8_row = QHBoxLayout()
        mb_u8_row.setSpacing(6)
        mb_u8_lbl = QLabel("Min Brightness (0–255):")
        mb_u8_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._sp_min_bright_u8 = ArrowStepper(2, 120, 20, step=1, decimals=0, tooltip="Minimum AP brightness (0–255): lower to place more patches on dim rings")
        self._sp_min_bright_u8.valueChanged.connect(self._on_min_bright_u8_changed)
        mb_u8_row.addWidget(mb_u8_lbl, 1)
        mb_u8_row.addWidget(self._sp_min_bright_u8)
        l2.addLayout(mb_u8_row)

        ap_btn_row = QHBoxLayout()
        ap_btn_row.setSpacing(5)
        btn_ap_grid = QPushButton("Place AP Grid")
        btn_ap_grid.setObjectName("MiniPill")
        btn_ap_grid.clicked.connect(self._reset_to_auto_ap_grid)
        btn_ap_clr = QPushButton("Clear APs")
        btn_ap_clr.setObjectName("MiniPill")
        btn_ap_clr.clicked.connect(self._clear_all_aps)
        ap_btn_row.addWidget(btn_ap_grid, 1)
        ap_btn_row.addWidget(btn_ap_clr, 1)
        l2.addLayout(ap_btn_row)

        self._chk_multiscale_ap = ToggleSwitch("Adaptive Multi-Scale APs", checked=False)
        self._chk_multiscale_ap.toggled.connect(lambda _on: self._refresh_ap_preview())
        l2.addWidget(self._chk_multiscale_ap)

        self._chk_close_edge = ToggleSwitch("Close to Edge APs", checked=False)
        self._chk_close_edge.toggled.connect(lambda _on: self._refresh_ap_preview())
        l2.addWidget(self._chk_close_edge)

        l2.addWidget(QLabel("Pixel Rejection & Blend"))
        self._seg_combine = SegmentedControl(["Winsor σ", "Weighted"], default_index=0)
        l2.addWidget(self._seg_combine)

        l2.addWidget(QLabel("Drizzle Reconstruction"))
        self._seg_drizzle = SegmentedControl(["Off", "1.5×", "2.0×", "3.0×"], default_index=0)
        self._seg_drizzle.setToolTip(
            "Off (1×): No Drizzle — native pixel scale for fastest speed & highest SNR\n"
            "1.5× / 2.0× / 3.0×: Drizzle upsampling for undersampled planetary optics"
        )
        l2.addWidget(self._seg_drizzle)

        self._chk_double_ref = ToggleSwitch("Double-Stack Reference", checked=True)
        l2.addWidget(self._chk_double_ref)

        self._chk_norm_stack = ToggleSwitch("Normalize Stack Peak", checked=True)
        self._chk_norm_stack.setToolTip("Scale raw stack peak to preserve sharpening headroom")
        l2.addWidget(self._chk_norm_stack)

        self._sl_norm_pct = DarkroomSlider("Normalize Peak Target", 50, 95, 75, step=1, decimals=0, suffix="%")
        l2.addWidget(self._sl_norm_pct)

        cut_row = QHBoxLayout()
        cut_row.setSpacing(6)
        cut_lbl = QLabel("Batch Cutoffs %:")
        cut_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._edit_multi_cutoffs = QLineEdit()
        self._edit_multi_cutoffs.setPlaceholderText("e.g. 15, 35, 60 (optional)")
        self._edit_multi_cutoffs.setToolTip("Multi-cutoff batch percentages separated by commas")
        cut_row.addWidget(cut_lbl)
        cut_row.addWidget(self._edit_multi_cutoffs, 1)
        l2.addLayout(cut_row)

        self._combo_stack_cutoff = QComboBox()
        self._combo_stack_cutoff.setVisible(False)
        self._combo_stack_cutoff.currentIndexChanged.connect(self._on_stack_cutoff_switched)
        l2.addWidget(self._combo_stack_cutoff)

        stack_btn_row = QHBoxLayout()
        stack_btn_row.setSpacing(6)
        self._btn_stack = QPushButton("Stack Frames")
        self._btn_stack.setObjectName("PrimaryAction")
        self._btn_stack.clicked.connect(self._run_stack)
        self._btn_batch_stack = QPushButton("Batch All")
        self._btn_batch_stack.setToolTip("Automatically analyze and stack every loaded clip into an output folder")
        self._btn_batch_stack.clicked.connect(self._run_batch_stack)
        stack_btn_row.addWidget(self._btn_stack, 2)
        stack_btn_row.addWidget(self._btn_batch_stack, 1)
        l2.addLayout(stack_btn_row)
        lay.addWidget(s2)

        s_as4 = CollapsibleSection("Alignment & Output Options", expanded=False)
        l_as4 = s_as4.body_layout()
        self._sl_max_ap_shift = DarkroomSlider("Max AP Search Shift", 2, 16, 6, step=1, decimals=0, suffix=" px")
        self._sl_sigma_clip = DarkroomSlider("Winsor Sigma Threshold", 1.5, 4.5, 2.5, step=0.1, decimals=1, suffix=" σ")
        self._sl_weight_exp = DarkroomSlider("Lucky Weight Power", 0.5, 4.0, 1.0, step=0.25, decimals=2)
        self._sl_weight_exp.setToolTip("Higher values strongly favor the sharpest lucky frames over average frames (1.0 = linear)")
        self._sl_ref_frames = DarkroomSlider("Reference Frames (0=Auto)", 0, 200, 0, step=5, decimals=0)
        l_as4.addWidget(self._sl_max_ap_shift)
        l_as4.addWidget(self._sl_sigma_clip)
        l_as4.addWidget(self._sl_weight_exp)
        l_as4.addWidget(self._sl_ref_frames)

        self._chk_global_qual = ToggleSwitch("Use Global Quality Score", checked=False)
        self._chk_as_artifacts = ToggleSwitch("Detect Tear / Line Artifacts", checked=True)
        self._chk_as_rgb_align = ToggleSwitch("Align Channels on Stack", checked=False)
        self._chk_as_sharpen = ToggleSwitch("Save Sharpened Copy (_sharp)", checked=False)
        self._sl_as_blend_raw = DarkroomSlider("Raw Blend Weight (%)", 0, 90, 35, step=5, decimals=0, suffix="%")
        self._chk_as_auto_save = ToggleSwitch("Auto-Save Stacks (Helios_PXX)", checked=False)
        self._chk_as_auto_save.setToolTip("Automatically write 16-bit stacked TIFF into Helios_PXX/ next to the source capture")
        l_as4.addWidget(self._chk_global_qual)
        l_as4.addWidget(self._chk_as_artifacts)
        l_as4.addWidget(QLabel("Row / Column Banding Filter"))
        self._seg_as_deband = SegmentedControl(["Off", "Horiz", "Vert", "Both"], default_index=0)
        l_as4.addWidget(self._seg_as_deband)
        l_as4.addWidget(self._chk_as_rgb_align)
        l_as4.addWidget(self._chk_as_sharpen)
        l_as4.addWidget(self._sl_as_blend_raw)
        l_as4.addWidget(self._chk_as_auto_save)
        lay.addWidget(s_as4)
        lay.addStretch(1)
        return w

    def _build_stage3_sharpen_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Sticky jump bar pinned above QScrollArea by _build_right_inspector
        j3_wrap = QFrame()
        j3_wrap.setStyleSheet(f"background-color: {PALETTE['bg_panel']}; border-bottom: 1px solid {PALETTE['border']};")
        j3_l = QHBoxLayout(j3_wrap)
        j3_l.setContentsMargins(10, 6, 10, 6)
        self._seg_s3_jump = SegmentedControl(["Wavelets", "Deconv", "Cleanup", "HDR"], default_index=0)
        j3_l.addWidget(self._seg_s3_jump)
        w._sticky_header = j3_wrap

        s0 = CollapsibleSection("Quick Calibration", expanded=True)
        qc_row = QHBoxLayout()
        qc_row.setSpacing(6)
        self._btn_auto_prep = QPushButton("Auto Prepare  ·  Align && Balance")
        self._btn_auto_prep.setMinimumWidth(0)
        self._btn_auto_prep.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._btn_auto_prep.setObjectName("SubtleAction")
        self._btn_auto_prep.setToolTip(
            "Measure & fix atmospheric RGB dispersion, apply natural planetary color balance, "
            "and normalize dim stack levels (non-destructive, fully editable)"
        )
        self._btn_auto_prep.clicked.connect(self._auto_prepare_stack)
        btn_rst_s3 = QPushButton("Reset")
        btn_rst_s3.setToolTip("Reset all Stage 3 processing controls to neutral")
        btn_rst_s3.clicked.connect(self._reset_wavelets)
        qc_row.addWidget(self._btn_auto_prep, 3)
        qc_row.addWidget(btn_rst_s3, 1)
        s0.body_layout().addLayout(qc_row)
        lay.addWidget(s0)

        s_mask = CollapsibleSection("Detail Mask & Edge Trim", expanded=False, show_reset=True)
        s_mask.resetClicked.connect(self._reset_mask)
        l_mask = s_mask.body_layout()
        l_mask.addWidget(QLabel("Detail Mask Scope"))
        self._seg_mask_mode = SegmentedControl(["Off", "Target", "Midtones", "Highlights"], default_index=0)
        self._seg_mask_mode.currentIndexChanged.connect(self._schedule_darkroom_update)
        l_mask.addWidget(self._seg_mask_mode)
        self._sl_edge_trim = DarkroomSlider("Limb / Edge Artifact Trim", 0, 16, 0, step=1, decimals=0, suffix=" px")
        self._sl_edge_trim.valueChanged.connect(self._schedule_darkroom_update)
        l_mask.addWidget(self._sl_edge_trim)
        lay.addWidget(s_mask)
        self._pro_sections.append(s_mask)

        s_abe = CollapsibleSection("Background Model", expanded=False, show_reset=True)
        s_abe.resetClicked.connect(self._reset_abe)
        l_abe = s_abe.body_layout()
        self._chk_abe = ToggleSwitch("Enable Gradient Removal", checked=False, bold=True)
        self._chk_abe.toggled.connect(self._schedule_darkroom_update)
        l_abe.addWidget(self._chk_abe)
        l_abe.addWidget(QLabel("Polynomial Surface Degree"))
        self._seg_abe_deg = SegmentedControl(["Linear", "Quad", "Cubic"], default_index=1)
        self._seg_abe_deg.currentIndexChanged.connect(self._schedule_darkroom_update)
        l_abe.addWidget(self._seg_abe_deg)
        self._sl_abe_amt = DarkroomSlider("Gradient Removal", 0.0, 1.0, 0.85, step=0.05, decimals=2)
        self._sl_abe_tol = DarkroomSlider("Sky Mask Tolerance", 1.2, 5.0, 2.5, step=0.1, decimals=1, suffix=" σ")
        for sl in (self._sl_abe_amt, self._sl_abe_tol):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l_abe.addWidget(sl)
        lay.addWidget(s_abe)
        self._pro_sections.append(s_abe)

        s1 = CollapsibleSection("Deconvolution", expanded=False, show_reset=True)
        s1.resetClicked.connect(self._reset_deconv)
        l1 = s1.body_layout()

        self._chk_rl = ToggleSwitch("Enable PSF Deconvolution", checked=False, bold=True)
        self._chk_rl.toggled.connect(self._schedule_darkroom_update)
        l1.addWidget(self._chk_rl)

        l1.addWidget(QLabel("Deconvolution Solver"))
        self._seg_deconv_mode = SegmentedControl(["RL Moffat", "Wiener FFT"], default_index=0)
        self._seg_deconv_mode.setToolTip("RL Moffat: iterative PSF deconvolution | Wiener FFT: fast frequency-domain inversion")
        self._seg_deconv_mode.currentIndexChanged.connect(self._schedule_darkroom_update)
        l1.addWidget(self._seg_deconv_mode)

        self._sl_pre_blur = DarkroomSlider("Pre-Filter Smooth", 0.0, 1.5, 0.0, step=0.05, decimals=2, suffix=" px")
        btn_auto_psf = QPushButton("Auto PSF (Measure Limb)")
        btn_auto_psf.setObjectName("MiniPill")
        btn_auto_psf.setToolTip("Estimate seeing PSF sigma directly from the planetary limb edge spread function (ESF → LSF)")
        btn_auto_psf.clicked.connect(self._estimate_auto_psf)
        l1.addWidget(btn_auto_psf)
        self._sl_rl_sigma = DarkroomSlider("PSF Radius / Sigma", 0.5, 3.8, 1.35, step=0.05, decimals=2, suffix=" px")
        self._sl_rl_beta = DarkroomSlider("Moffat Shape (Beta)", 1.8, 8.0, 4.0, step=0.2, decimals=1)
        self._sl_rl_iter = DarkroomSlider("Iterations", 2, 40, 12, step=1, decimals=0)
        self._sl_wiener_nsr = DarkroomSlider("Noise Reg (NSR)", 0.005, 0.20, 0.025, step=0.005, decimals=3)
        self._sl_rl_wreg = DarkroomSlider("Noise Guard", 0.0, 1.0, 0.35, step=0.05, decimals=2)
        self._sl_rl_tv = DarkroomSlider("TV Smooth (RL-TV)", 0.0, 0.12, 0.0, step=0.005, decimals=3)
        self._sl_rl_tv.setToolTip("Total Variation regularization suppresses noise worms & Gibbs limb halos while preserving sharp craters/edges")
        self._sl_rl_dering = DarkroomSlider("Bright Edge Guard", 0.0, 0.25, 0.05, step=0.005, decimals=3)
        self._sl_rl_dering_dark = DarkroomSlider("Dark Edge Guard", 0.0, 0.25, 0.05, step=0.005, decimals=3)
        for sl in (
            self._sl_pre_blur,
            self._sl_rl_sigma,
            self._sl_rl_beta,
            self._sl_rl_iter,
            self._sl_wiener_nsr,
            self._sl_rl_wreg,
            self._sl_rl_tv,
            self._sl_rl_dering,
            self._sl_rl_dering_dark,
        ):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l1.addWidget(sl)
        lay.addWidget(s1)
        self._pro_sections.append(s1)

        s_usm = CollapsibleSection("Unsharp Mask", expanded=False, show_reset=True)
        s_usm.resetClicked.connect(self._reset_usm)
        l_usm = s_usm.body_layout()
        self._sl_usm_amt = DarkroomSlider("USM Strength", 0.0, 3.0, 0.0, step=0.05, decimals=2)
        self._sl_usm_rad = DarkroomSlider("USM Radius", 0.4, 8.0, 1.5, step=0.1, decimals=1, suffix=" px")
        self._sl_usm_thresh = DarkroomSlider("Noise Threshold", 0.0, 0.15, 0.01, step=0.005, decimals=3)
        for sl in (self._sl_usm_amt, self._sl_usm_rad, self._sl_usm_thresh):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l_usm.addWidget(sl)
        lay.addWidget(s_usm)
        self._pro_sections.append(s_usm)

        s2 = CollapsibleSection("Wavelets", expanded=True, show_reset=True)
        s2.resetClicked.connect(self._reset_wavelets)
        l2 = s2.body_layout()

        self._chk_wav = ToggleSwitch("Enable 6-Layer Wavelet Sharpen", checked=True, bold=True)
        self._chk_wav.toggled.connect(self._schedule_darkroom_update)
        l2.addWidget(self._chk_wav)

        self._seg_wav_scale = SegmentedControl(["Linear Bands", "Dyadic"], default_index=0)
        self._seg_wav_scale.setToolTip("Linear Bands: tight planetary spacing | Dyadic: exponential 2× scale steps")
        self._seg_wav_scale.currentIndexChanged.connect(self._schedule_darkroom_update)
        l2.addWidget(self._seg_wav_scale)

        self._seg_wav_kernel = SegmentedControl(["Octave", "Edge-Aware", "Gauss", "Box"], default_index=0)
        self._seg_wav_kernel.setToolTip(
            "Octave: multi-octave B3-spline wavelets with foreground SNR noise gate\n"
            "Edge-Aware: range-weighted Edge-Avoiding wavelets + BayesShrink (minimal limb halos)\n"
            "Gauss: classic separable Gaussian 3-tap decomposition\n"
            "Box: classic separable 3×3 mean decomposition"
        )
        self._seg_wav_kernel.currentIndexChanged.connect(self._schedule_darkroom_update)
        l2.addWidget(self._seg_wav_kernel)

        self._chk_linked = ToggleSwitch("Coupled Layers", checked=True)
        self._chk_linked.setToolTip("Synthesize layer deltas from the original decomposition to avoid cascade blowup")
        self._chk_linked.toggled.connect(self._schedule_darkroom_update)
        l2.addWidget(self._chk_linked)

        self._chk_hold_wavelets = ToggleSwitch("Lock Layer Values", checked=False)
        self._chk_hold_wavelets.setToolTip("Protect current layer gains, denoise, and sharpness from quick actions")
        l2.addWidget(self._chk_hold_wavelets)

        step_row = QHBoxLayout()
        step_row.setSpacing(8)
        lbl_init = QLabel("Init Layer")
        lbl_init.setMinimumWidth(0)
        lbl_init.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._sl_wav_init = ArrowStepper(1, 4, 1, step=1, decimals=0, tooltip="Starting scale index (1–4)")
        self._sl_wav_init.valueChanged.connect(self._schedule_darkroom_update)
        lbl_inc = QLabel("Step")
        lbl_inc.setMinimumWidth(0)
        lbl_inc.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._sl_wav_step = ArrowStepper(0, 3, 0, step=1, decimals=0, tooltip="Step increment between layers (0–3)")
        self._sl_wav_step.valueChanged.connect(self._schedule_darkroom_update)
        step_row.addWidget(lbl_init)
        step_row.addWidget(self._sl_wav_init)
        step_row.addStretch(1)
        step_row.addWidget(lbl_inc)
        step_row.addWidget(self._sl_wav_step)
        l2.addLayout(step_row)

        m_row = QHBoxLayout()
        m_row.setSpacing(4)
        for m_txt, m_tip, m_fn in (
            ("−25%", "Scale all active layers down 25%", lambda: self._scale_wavelets(0.75)),
            ("+25%", "Scale all active layers up 25%", lambda: self._scale_wavelets(1.25)),
            ("Neutral", "Set all layers to neutral 1.00", lambda: self._set_wavelet_quick([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])),
        ):
            mb = QPushButton(m_txt)
            mb.setObjectName("MiniPill")
            mb.setToolTip(m_tip)
            mb.clicked.connect(m_fn)
            m_row.addWidget(mb, 1)
        l2.addLayout(m_row)

        self._wav_eq = WaveletEqWidget()
        self._wav_eq.bandChanged.connect(self._on_wav_eq_band_changed)
        l2.addWidget(self._wav_eq)

        self._wav_sliders: list[WaveletLayerControl] = []
        defaults_g = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        defaults_dn = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        defaults_shp = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        scales = ["L1 Fine", "L2 Detail", "L3 Belts", "L4 Med", "L5 Broad", "L6 Coarse"]
        for i in range(6):
            wcard = WaveletLayerControl(
                title=scales[i],
                default_gain=defaults_g[i],
                default_denoise=defaults_dn[i],
                default_sharpen=defaults_shp[i],
            )
            wcard.layerChanged.connect(self._on_wav_card_changed)
            self._wav_sliders.append(wcard)
            l2.addWidget(wcard)
        self._sync_wavelet_eq()

        self._sl_wav_dering = DarkroomSlider("Bright Edge Guard", 0.0, 0.25, 0.00, step=0.005, decimals=3)
        self._sl_wav_dering_dark = DarkroomSlider("Dark Edge Guard", 0.0, 0.25, 0.00, step=0.005, decimals=3)
        self._sl_wav_blend = DarkroomSlider("Detail Blend", 0.0, 100.0, 100.0, step=2.0, decimals=0, suffix="%")
        for sl in (self._sl_wav_dering, self._sl_wav_dering_dark, self._sl_wav_blend):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l2.addWidget(sl)

        scheme_row = QHBoxLayout()
        scheme_row.setSpacing(5)
        btn_save_sch = QPushButton("Save Scheme…")
        btn_save_sch.setObjectName("MiniPill")
        btn_save_sch.clicked.connect(self._save_wavelet_scheme_dialog)
        btn_load_sch = QPushButton("Load Scheme…")
        btn_load_sch.setObjectName("MiniPill")
        btn_load_sch.clicked.connect(self._load_wavelet_scheme_dialog)
        scheme_row.addWidget(btn_save_sch, 1)
        scheme_row.addWidget(btn_load_sch, 1)
        l2.addLayout(scheme_row)
        lay.addWidget(s2)

        s_clean = CollapsibleSection("Noise & Compression Cleanup", expanded=True, show_reset=True)
        s_clean.resetClicked.connect(self._reset_cleanup)
        l_cl = s_clean.body_layout()
        self._sl_chroma_dn = DarkroomSlider("Chroma Denoise", 0.0, 1.0, 0.15, step=0.02, decimals=2)
        self._sl_deblock = DarkroomSlider("De-Block (JPEG / MP4)", 0.0, 1.0, 0.00, step=0.02, decimals=2)
        self._sl_global_denoise = DarkroomSlider("Multi-Scale Denoise", 0.0, 1.0, 0.00, step=0.02, decimals=2)
        self._sl_global_gaussian = DarkroomSlider("Soft Smooth", 0.0, 2.0, 0.00, step=0.05, decimals=2, suffix=" px")
        for sl in (self._sl_chroma_dn, self._sl_deblock, self._sl_global_denoise, self._sl_global_gaussian):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l_cl.addWidget(sl)
        lay.addWidget(s_clean)

        s_hdr = CollapsibleSection("Highlight Compression", expanded=False, show_reset=True)
        s_hdr.resetClicked.connect(self._reset_hdrmt)
        l_hdr = s_hdr.body_layout()
        self._chk_hdrmt = ToggleSwitch("Enable Highlight Compression", checked=False, bold=True)
        self._chk_hdrmt.toggled.connect(self._schedule_darkroom_update)
        l_hdr.addWidget(self._chk_hdrmt)
        self._sl_hdrmt_scales = DarkroomSlider("Compression Scales", 3, 8, 6, step=1, decimals=0)
        self._sl_hdrmt_amt = DarkroomSlider("Compression Amount", 0.0, 1.0, 0.45, step=0.05, decimals=2)
        for sl in (self._sl_hdrmt_scales, self._sl_hdrmt_amt):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l_hdr.addWidget(sl)
        lay.addWidget(s_hdr)
        self._pro_sections.append(s_hdr)
        self._seg_s3_jump.currentIndexChanged.connect(
            lambda i: self._jump_inspector_section(2, [s2, s1, s_clean, s_hdr][i])
        )
        lay.addStretch(1)
        return w

    def _build_stage4_color_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        j4_wrap = QFrame()
        j4_wrap.setStyleSheet(f"background-color: {PALETTE['bg_panel']}; border-bottom: 1px solid {PALETTE['border']};")
        j4_l = QHBoxLayout(j4_wrap)
        j4_l.setContentsMargins(10, 6, 10, 6)
        self._seg_s4_jump = SegmentedControl(["Align", "Color", "Tone", "Curve"], default_index=0)
        j4_l.addWidget(self._seg_s4_jump)
        w._sticky_header = j4_wrap

        s1 = CollapsibleSection("RGB Align", expanded=True, show_reset=True)
        s1.resetClicked.connect(self._reset_rgb_align)
        l1 = s1.body_layout()

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self._btn_auto_rgb = QPushButton("Auto RGB Align (Estimate)")
        self._btn_auto_rgb.setObjectName("PrimaryAction")
        self._btn_auto_rgb.setToolTip("Measure atmospheric dispersion & align Red/Blue channels to Green")
        self._btn_auto_rgb.clicked.connect(self._apply_auto_rgb_to_sliders)
        self._btn_auto_rgb.setMinimumWidth(0)
        self._btn_auto_rgb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn_rgb_reset = QPushButton("Reset")
        btn_rgb_reset.setMinimumWidth(0)
        btn_rgb_reset.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn_rgb_reset.clicked.connect(self._reset_rgb_align)
        act_row.addWidget(self._btn_auto_rgb, 2)
        act_row.addWidget(btn_rgb_reset, 1)
        l1.addLayout(act_row)

        self._chk_rgb_auto = ToggleSwitch("Live Auto Align (Continuous)", checked=False)
        self._chk_rgb_auto.setToolTip("Automatically adds measured RGB shift live; turn off to use exact slider/Estimate values")
        self._chk_rgb_auto.toggled.connect(self._schedule_darkroom_update)
        l1.addWidget(self._chk_rgb_auto)

        self._rgb_measured_lbl = QLabel("Measured Dispersion: —")
        self._rgb_measured_lbl.setObjectName("MutedLabel")
        self._rgb_measured_lbl.setStyleSheet("font-family: Menlo, 'SF Mono', monospace; font-size: 10px;")
        l1.addWidget(self._rgb_measured_lbl)

        step_pad_row = QHBoxLayout()
        step_pad_row.setSpacing(6)
        sp_lbl = QLabel("Nudge Step (px):")
        sp_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._seg_rgb_step = SegmentedControl(["0.10", "0.25", "0.50", "1.0"], default_index=1)
        step_pad_row.addWidget(sp_lbl)
        step_pad_row.addWidget(self._seg_rgb_step, 1)
        l1.addLayout(step_pad_row)

        # Red & Blue Directional Nudge Pads (scaled by selected Nudge Step, color-accented + live readout)
        pads_row = QHBoxLayout()
        pads_row.setSpacing(8)
        self._rgb_pad_readouts: dict[str, QLabel] = {}
        for ch_key, ch_label, accent in (("r", "Red", "#F87171"), ("b", "Blue", "#60A5FA")):
            pad_box = QFrame()
            pad_box.setObjectName("Card")
            pad_box.setStyleSheet(
                f"QFrame#Card {{ background-color: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; "
                f"border-top: 2px solid {accent}; border-radius: 7px; }}"
            )
            pg = QGridLayout(pad_box)
            pg.setContentsMargins(6, 5, 6, 5)
            pg.setSpacing(3)
            hdr_c = QLabel(f"{ch_label} Shift")
            hdr_c.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hdr_c.setStyleSheet(f"color: {accent}; font-size: 10px; font-weight: 700;")
            pg.addWidget(hdr_c, 0, 0, 1, 3)
            for sym, r_pos, c_pos, dx_s, dy_s in (
                ("↑", 1, 1, 0.0, -1.0),
                ("←", 2, 0, -1.0, 0.0),
                ("•", 2, 1, 0.0, 0.0),
                ("→", 2, 2, 1.0, 0.0),
                ("↓", 3, 1, 0.0, 1.0),
            ):
                nb = QPushButton(sym)
                nb.setFixedSize(26, 20)
                nb.setStyleSheet("padding: 0px; font-size: 11px; font-weight: 600;")
                if dx_s == 0.0 and dy_s == 0.0:
                    nb.setToolTip(f"Zero {ch_label} shift")
                else:
                    nb.setToolTip(f"Nudge {ch_label} ({dx_s:+.2f}, {dy_s:+.2f}) px")
                nb.clicked.connect(lambda _=False, k=ch_key, dx=dx_s, dy=dy_s: self._nudge_rgb_unit(k, dx, dy))
                pg.addWidget(nb, r_pos, c_pos)
            ro = QLabel("0.00, 0.00")
            ro.setAlignment(Qt.AlignmentFlag.AlignCenter)
            ro.setStyleSheet(f"font-family: Menlo, 'SF Mono', monospace; font-size: 9px; color: {PALETTE['text_muted']};")
            pg.addWidget(ro, 4, 0, 1, 3)
            self._rgb_pad_readouts[ch_key] = ro
            pads_row.addWidget(pad_box)
        l1.addLayout(pads_row)

        self._sl_rx = DarkroomSlider("Red dX", -12.0, 12.0, 0.0, step=0.05, decimals=2, suffix=" px")
        self._sl_ry = DarkroomSlider("Red dY", -12.0, 12.0, 0.0, step=0.05, decimals=2, suffix=" px")
        self._sl_bx = DarkroomSlider("Blue dX", -12.0, 12.0, 0.0, step=0.05, decimals=2, suffix=" px")
        self._sl_by = DarkroomSlider("Blue dY", -12.0, 12.0, 0.0, step=0.05, decimals=2, suffix=" px")
        for sl in (self._sl_rx, self._sl_ry, self._sl_bx, self._sl_by):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l1.addWidget(sl)
        lay.addWidget(s1)

        s_cc = CollapsibleSection("Color Balance", expanded=True, show_reset=True)
        s_cc.resetClicked.connect(self._reset_color)
        l_cc = s_cc.body_layout()

        # Compact wheel + side actions/readouts card
        cw_card = QFrame()
        cw_card.setObjectName("Card")
        cw_row = QHBoxLayout(cw_card)
        cw_row.setContentsMargins(10, 8, 10, 8)
        cw_row.setSpacing(12)
        self._color_wheel = ColorBalanceWheel(diameter=122)
        self._color_wheel.gainsChanged.connect(self._on_color_wheel_changed)
        cw_row.addWidget(self._color_wheel, 0, Qt.AlignmentFlag.AlignVCenter)

        cw_side = QVBoxLayout()
        cw_side.setSpacing(5)
        self._btn_auto_rgb_bal = QPushButton("Auto Balance")
        self._btn_auto_rgb_bal.setObjectName("SubtleAction")
        self._btn_auto_rgb_bal.setToolTip("Natural planetary white balance preserving brightness & warm surface tones")
        self._btn_auto_rgb_bal.clicked.connect(self._apply_auto_rgb_balance)
        btn_bal_rst = QPushButton("Reset Neutral")
        btn_bal_rst.setObjectName("MiniPill")
        btn_bal_rst.clicked.connect(self._reset_rgb_gains)
        cw_side.addWidget(self._btn_auto_rgb_bal)
        cw_side.addWidget(btn_bal_rst)
        cw_hint = QLabel("Shift = fine • Dbl-click = reset")
        cw_hint.setWordWrap(True)
        cw_hint.setStyleSheet(f"color: {PALETTE['text_muted']}; font-size: 9px;")
        cw_side.addWidget(cw_hint)
        cw_side.addSpacing(2)
        self._cw_readouts: dict[str, QLabel] = {}
        for k_c, dot_col in (("R", "#F26D6D"), ("G", "#4ADE80"), ("B", "#60A5FA")):
            rr = QHBoxLayout()
            rr.setContentsMargins(2, 0, 2, 0)
            kl = QLabel(f'<span style="color:{dot_col};font-weight:700;">●</span>  {k_c} Gain')
            kl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10px;")
            vl = QLabel("1.00")
            vl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            vl.setStyleSheet(f"font-family: Menlo, 'SF Mono', monospace; font-size: 10px; color: {PALETTE['text_primary']};")
            rr.addWidget(kl)
            rr.addStretch(1)
            rr.addWidget(vl)
            cw_side.addLayout(rr)
            self._cw_readouts[k_c] = vl
        cw_side.addStretch(1)
        cw_row.addLayout(cw_side, 1)
        l_cc.addWidget(cw_card)

        self._sl_gain_r = DarkroomSlider("Red Balance Gain", 0.50, 1.80, 1.00, step=0.02, decimals=2)
        self._sl_gain_g = DarkroomSlider("Green Balance Gain", 0.50, 1.80, 1.00, step=0.02, decimals=2)
        self._sl_gain_b = DarkroomSlider("Blue Balance Gain", 0.50, 1.80, 1.00, step=0.02, decimals=2)
        for sl in (self._sl_gain_r, self._sl_gain_g, self._sl_gain_b):
            sl.valueChanged.connect(self._on_rgb_gain_slider_changed)
            l_cc.addWidget(sl)

        self._chk_bg_neut = ToggleSwitch("Background Neutralization", checked=False)
        self._chk_bg_neut.toggled.connect(self._schedule_darkroom_update)
        l_cc.addWidget(self._chk_bg_neut)

        self._chk_awb = ToggleSwitch("White-Ref Color Calibration", checked=False)
        self._chk_awb.toggled.connect(self._schedule_darkroom_update)
        l_cc.addWidget(self._chk_awb)

        l_cc.addWidget(QLabel("SCNR Fringe Killer"))
        self._seg_scnr = SegmentedControl(["Off", "Green", "Magenta"], default_index=0)
        self._seg_scnr.currentIndexChanged.connect(self._schedule_darkroom_update)
        l_cc.addWidget(self._seg_scnr)

        self._sl_scnr_amt = DarkroomSlider("SCNR Amount", 0.0, 1.0, 0.65, step=0.05, decimals=2)
        self._sl_temp = DarkroomSlider("Color Temperature", -1.0, 1.0, 0.0, step=0.02, decimals=2)
        self._sl_tint = DarkroomSlider("Green / Magenta Tint", -1.0, 1.0, 0.0, step=0.02, decimals=2)
        self._sl_hue_shift = DarkroomSlider("Hue Shift (Fine Tone)", -30.0, 30.0, 0.0, step=0.5, decimals=1, suffix="°")
        self._sl_vibrance = DarkroomSlider("Chroma Vibrance", -0.5, 1.0, 0.18, step=0.02, decimals=2)
        self._sl_sat = DarkroomSlider("Saturation (Color Mixing)", 0.0, 2.0, 1.06, step=0.02, decimals=2)
        self._sl_sky_clean = DarkroomSlider("Space Sky Blackout", 0.0, 0.12, 0.0, step=0.005, decimals=3)
        for sl in (
            self._sl_scnr_amt,
            self._sl_temp,
            self._sl_tint,
            self._sl_hue_shift,
            self._sl_vibrance,
            self._sl_sat,
            self._sl_sky_clean,
        ):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l_cc.addWidget(sl)

        self._chk_invert_neg = ToggleSwitch("Solar / Lunar Negative Invert", checked=False)
        self._chk_invert_neg.setToolTip("Invert tone scale (1 - L) for Solar H-α filaments & spicules or Lunar inspection")
        self._chk_invert_neg.toggled.connect(self._schedule_darkroom_update)
        l_cc.addWidget(self._chk_invert_neg)
        lay.addWidget(s_cc)

        s_cmix = CollapsibleSection("Color Mixing", expanded=False, show_reset=True)
        s_cmix.resetClicked.connect(self._reset_color_mixing)
        l_cmix = s_cmix.body_layout()
        self._sl_mix_r = DarkroomSlider("Red Channel Mix", 0.50, 1.50, 1.00, step=0.02, decimals=2)
        self._sl_mix_g = DarkroomSlider("Green Channel Mix", 0.50, 1.50, 1.00, step=0.02, decimals=2)
        self._sl_mix_b = DarkroomSlider("Blue Channel Mix", 0.50, 1.50, 1.00, step=0.02, decimals=2)
        self._sl_csat_r = DarkroomSlider("Red Saturation", 0.20, 2.00, 1.00, step=0.02, decimals=2)
        self._sl_csat_g = DarkroomSlider("Green Saturation", 0.20, 2.00, 1.00, step=0.02, decimals=2)
        self._sl_csat_b = DarkroomSlider("Blue Saturation", 0.20, 2.00, 1.00, step=0.02, decimals=2)
        for sl in (self._sl_mix_r, self._sl_mix_g, self._sl_mix_b, self._sl_csat_r, self._sl_csat_g, self._sl_csat_b):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l_cmix.addWidget(sl)
        lay.addWidget(s_cmix)

        s2 = CollapsibleSection("Tone & Levels", expanded=True, show_reset=True)
        s2.resetClicked.connect(self._reset_tone)
        l2 = s2.body_layout()

        stf_row = QHBoxLayout()
        stf_row.setSpacing(6)
        btn_auto_ghs = QPushButton("Auto-GHS Stretch")
        btn_auto_ghs.setObjectName("SubtleAction")
        btn_auto_ghs.setMinimumWidth(0)
        btn_auto_ghs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn_auto_ghs.setToolTip("Compute optimal Hyperbolic Stretch from background MAD & target median")
        btn_auto_ghs.clicked.connect(self._auto_ghs_stretch)
        btn_auto_lvl = QPushButton("Auto Levels")
        btn_auto_lvl.setMinimumWidth(0)
        btn_auto_lvl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn_auto_lvl.clicked.connect(self._auto_stretch_histogram)
        stf_row.addWidget(btn_auto_ghs, 1)
        stf_row.addWidget(btn_auto_lvl, 1)
        l2.addLayout(stf_row)

        self._ghs_preview = GhsCurvePreview()
        l2.addWidget(self._ghs_preview)

        self._sl_ghs_d = DarkroomSlider("GHS Stretch (D)", 0.0, 8.0, 0.0, step=0.1, decimals=2)
        self._sl_ghs_b = DarkroomSlider("GHS Local Focus (b)", -2.0, 8.0, 2.0, step=0.2, decimals=1)
        self._sl_ghs_sp = DarkroomSlider("GHS Symmetry (SP)", 0.05, 0.85, 0.25, step=0.02, decimals=2)
        self._sl_ghs_hp = DarkroomSlider("Highlight Protect (HP)", 0.40, 1.0, 0.85, step=0.02, decimals=2)
        self._sl_mtf = DarkroomSlider("Midtones (MTF)", 0.10, 0.90, 0.50, step=0.01, decimals=2)

        def _update_ghs_curve(*_a) -> None:
            self._ghs_preview.set_params(
                self._sl_ghs_d.value(),
                self._sl_ghs_b.value(),
                self._sl_ghs_sp.value(),
                self._sl_ghs_hp.value(),
                self._sl_mtf.value(),
            )

        for g_sl in (self._sl_ghs_d, self._sl_ghs_b, self._sl_ghs_sp, self._sl_ghs_hp, self._sl_mtf):
            g_sl.valueChanged.connect(_update_ghs_curve)
            self._pro_sections.append(g_sl)
        self._pro_sections.append(self._ghs_preview)

        self._sl_exposure = DarkroomSlider("Exposure", -1.5, 1.5, 0.0, step=0.05, decimals=2, suffix=" EV")
        self._sl_brightness = DarkroomSlider("Brightness", -0.45, 0.45, 0.0, step=0.01, decimals=2)
        self._sl_contrast = DarkroomSlider("Contrast", -0.6, 2.0, 0.0, step=0.02, decimals=2)
        self._sl_highlights = DarkroomSlider("Highlights", -1.0, 1.0, 0.0, step=0.02, decimals=2)
        self._sl_shadows = DarkroomSlider("Shadows", -1.0, 1.0, 0.0, step=0.02, decimals=2)
        self._sl_black = DarkroomSlider("Black Point", 0.0, 0.45, 0.0, step=0.005, decimals=3)
        self._sl_gamma = DarkroomSlider("Midtone Gamma", 0.40, 2.20, 1.02, step=0.02, decimals=2)
        self._sl_white = DarkroomSlider("White Point", 0.40, 1.0, 1.0, step=0.005, decimals=3)
        self._sl_black.valueChanged.connect(self._sync_levels_u8_from_sliders)
        self._sl_white.valueChanged.connect(self._sync_levels_u8_from_sliders)

        r6_hist_row = QHBoxLayout()
        r6_hist_row.setSpacing(4)
        r6_lbl_b = QLabel("Black")
        r6_lbl_b.setToolTip("Histogram Black Point (0–255)")
        r6_lbl_b.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10px;")
        self._sp_black_u8 = ArrowStepper(0, 115, 0, step=5, decimals=0, tooltip="Histogram Black Point (0–255)")
        r6_lbl_w = QLabel("White")
        r6_lbl_w.setToolTip("Histogram White Point (0–255)")
        r6_lbl_w.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10px;")
        self._sp_white_u8 = ArrowStepper(102, 255, 255, step=5, decimals=0, tooltip="Histogram White Point (0–255)")
        self._sp_black_u8.valueChanged.connect(self._on_levels_u8_changed)
        self._sp_white_u8.valueChanged.connect(self._on_levels_u8_changed)
        btn_r6_stretch = QPushButton("Stretch")
        btn_r6_stretch.setObjectName("MiniPill")
        btn_r6_stretch.setMinimumWidth(0)
        btn_r6_stretch.clicked.connect(self._recompute_darkroom)
        r6_hist_row.addWidget(r6_lbl_b)
        r6_hist_row.addWidget(self._sp_black_u8)
        r6_hist_row.addWidget(r6_lbl_w)
        r6_hist_row.addWidget(self._sp_white_u8)
        r6_hist_row.addWidget(btn_r6_stretch)
        l2.addLayout(r6_hist_row)
        for sl in (
            self._sl_ghs_d,
            self._sl_ghs_b,
            self._sl_ghs_sp,
            self._sl_ghs_hp,
            self._sl_mtf,
            self._sl_exposure,
            self._sl_brightness,
            self._sl_contrast,
            self._sl_highlights,
            self._sl_shadows,
            self._sl_black,
            self._sl_gamma,
            self._sl_white,
        ):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l2.addWidget(sl)
        lay.addWidget(s2)

        s3 = CollapsibleSection("Clarity, Curve & Geometry", expanded=True, show_reset=True)
        s3.resetClicked.connect(self._reset_lhe_curve)
        l3 = s3.body_layout()

        self._tone_curve = ToneCurveWidget()
        self._tone_curve.curveChanged.connect(self._schedule_darkroom_update)
        l3.addWidget(self._tone_curve)

        self._sl_local_contrast = DarkroomSlider("LHE Amount (Clarity)", 0.0, 1.0, 0.00, step=0.02, decimals=2)
        self._sl_lhe_radius = DarkroomSlider("LHE Kernel Radius", 16, 96, 48, step=4, decimals=0, suffix=" px")
        self._sl_lhe_limit = DarkroomSlider("LHE Contrast Limit", 1.2, 4.0, 2.2, step=0.1, decimals=1)
        self._sl_bilateral = DarkroomSlider("Bilateral Denoise", 0.0, 1.0, 0.00, step=0.02, decimals=2)
        self._sl_optics_curv = DarkroomSlider("Curved Mirror Fix", -0.25, 0.25, 0.0, step=0.01, decimals=2)
        self._sl_optics_vig = DarkroomSlider("Mirror Vignette Fix", 0.0, 1.0, 0.0, step=0.05, decimals=2)
        self._sl_rot_angle = DarkroomSlider("Fine Rotate (Level Rings)", -180.0, 180.0, 0.0, step=0.5, decimals=1, suffix="°")
        for sl in (
            self._sl_local_contrast,
            self._sl_lhe_radius,
            self._sl_lhe_limit,
            self._sl_bilateral,
            self._sl_optics_curv,
            self._sl_optics_vig,
            self._sl_rot_angle,
        ):
            sl.valueChanged.connect(self._schedule_darkroom_update)
            l3.addWidget(sl)
        self._pro_sections.extend([self._sl_lhe_radius, self._sl_lhe_limit, self._sl_optics_curv, self._sl_optics_vig])

        dcrop_row = QHBoxLayout()
        dcrop_row.setSpacing(5)
        self._btn_dyn_crop = QPushButton("DynamicCrop to ROI")
        self._btn_dyn_crop.setToolTip("Draw an ROI rectangle with the Crop tool on the stacked image, then apply non-destructive framing")
        self._btn_dyn_crop.clicked.connect(self._apply_output_dynamic_crop)
        self._btn_dyn_crop_rst = QPushButton("Reset Crop")
        self._btn_dyn_crop_rst.setEnabled(False)
        self._btn_dyn_crop_rst.clicked.connect(self._reset_output_dynamic_crop)
        dcrop_row.addWidget(self._btn_dyn_crop, 2)
        dcrop_row.addWidget(self._btn_dyn_crop_rst, 1)
        l3.addLayout(dcrop_row)

        geom_grid = QGridLayout()
        geom_grid.setSpacing(4)
        self._rot_steps = 0
        self._flip_h = False
        self._flip_v = False
        btn_rl = QPushButton("↺ 90°")
        btn_rr = QPushButton("↻ 90°")
        btn_r180 = QPushButton("180°")
        btn_lvl = QPushButton("Auto-Level")
        btn_lvl.setToolTip("Auto-rotate planetary equatorial belts or rings horizontally")
        btn_fh = QPushButton("⇄ Mirror H")
        btn_fv = QPushButton("⇅ Mirror V")
        btn_fh.setCheckable(True)
        btn_fv.setCheckable(True)
        btn_rl.clicked.connect(lambda: self._rotate_output(1))
        btn_rr.clicked.connect(lambda: self._rotate_output(-1))
        btn_r180.clicked.connect(lambda: self._rotate_output(2))
        btn_lvl.clicked.connect(self._auto_level_rotation)
        btn_fh.toggled.connect(self._toggle_flip_h)
        btn_fv.toggled.connect(self._toggle_flip_v)
        self._btn_flip_h = btn_fh
        self._btn_flip_v = btn_fv
        for gb, r_g, c_g, span_g in (
            (btn_rl, 0, 0, 1),
            (btn_rr, 0, 1, 1),
            (btn_r180, 0, 2, 1),
            (btn_lvl, 0, 3, 1),
            (btn_fh, 1, 0, 2),
            (btn_fv, 1, 2, 2),
        ):
            gb.setObjectName("MiniPill")
            geom_grid.addWidget(gb, r_g, c_g, 1, span_g)
        l3.addLayout(geom_grid)

        self._sl_out_scale = DarkroomSlider("Output Resize Scale", 50, 300, 100, step=5, decimals=0, suffix="%")
        self._sl_out_scale.valueChanged.connect(self._schedule_darkroom_update)
        l3.addWidget(self._sl_out_scale)
        res_row = QHBoxLayout()
        res_row.setSpacing(6)
        lbl_rm = QLabel("Resize Filter:")
        lbl_rm.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._combo_resize_method = QComboBox()
        self._combo_resize_method.addItems(["Lanczos4", "Bicubic", "Bilinear", "Area"])
        self._combo_resize_method.currentIndexChanged.connect(self._schedule_darkroom_update)
        res_row.addWidget(lbl_rm)
        res_row.addWidget(self._combo_resize_method, 1)
        l3.addLayout(res_row)

        btn_exp = QPushButton("Export 16-bit Master...")
        btn_exp.setObjectName("PrimaryAction")
        btn_exp.clicked.connect(self._export_dialog)
        l3.addWidget(btn_exp)
        lay.addWidget(s3)
        self._seg_s4_jump.currentIndexChanged.connect(
            lambda i: self._jump_inspector_section(3, [s1, s_cc, s2, s3][i])
        )
        lay.addStretch(1)
        return w

    def _build_status_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("StatusBar")
        bar.setFixedHeight(25)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(10, 2, 10, 2)
        lay.setSpacing(14)

        self._status_swatch = QLabel()
        self._status_swatch.setFixedSize(11, 11)
        self._status_swatch.setStyleSheet(f"background-color: {PALETTE['bg_input']}; border: 1px solid {PALETTE['border_strong']}; border-radius: 2px;")
        self._status_cursor = QLabel("X: —  Y: —  |  RGB: —")
        self._status_cursor.setObjectName("MutedLabel")
        self._status_cursor.setStyleSheet("font-family: Menlo, 'SF Mono', monospace; font-size: 10px;")
        self._status_zoom = QLabel("Zoom: Fit")
        self._status_zoom.setObjectName("MutedLabel")
        self._status_zoom.setMinimumWidth(72)
        self._status_zoom.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._status_job = QLabel("Ready")
        self._status_job.setMinimumWidth(0)
        self._status_job.setMaximumWidth(460)
        self._status_job.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._status_job.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._status_job.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 10.5px;")
        self._progress = QProgressBar()
        self._progress.setFixedWidth(130)
        self._progress.setVisible(False)

        lay.addWidget(self._status_swatch)
        lay.addWidget(self._status_cursor)
        lay.addStretch(1)
        lay.addWidget(self._progress)
        lay.addWidget(self._status_job, 1)
        lay.addWidget(self._status_zoom)
        return bar

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(lambda: self._btn_play.toggle())
        QShortcut(QKeySequence(Qt.Key.Key_S), self).activated.connect(lambda: self._btn_split.toggle())
        QShortcut(QKeySequence(Qt.Key.Key_L), self).activated.connect(lambda: self._btn_hud_loupe.toggle())
        QShortcut(QKeySequence(Qt.Key.Key_Backslash), self).activated.connect(self._toggle_flash_before)
        QShortcut(QKeySequence(Qt.Key.Key_G), self).activated.connect(lambda: self._btn_ap_grid.toggle())
        QShortcut(QKeySequence(Qt.Key.Key_F), self).activated.connect(lambda: self._viewport.fit_to_view())
        QShortcut(QKeySequence(Qt.Key.Key_1), self).activated.connect(lambda: self._viewport.set_zoom_100())

    # ------------------------------------------------------------------ Calibration & Theme / Drag-Drop
    def _load_calibration_dialog(self, kind: str) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            f"Select Master {kind.title()} Capture or Multi-File Frames",
            "",
            "Astro Media (*.ser *.avi *.fits *.fit *.tif *.tiff *.png);;All Files (*)",
        )
        if not paths:
            return
        try:
            seq = open_capture(paths[0] if len(paths) == 1 else paths)
            self._ingest_calibration_sequence(kind, seq)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, f"Failed to Load {kind.title()} Frames", str(exc))

    def _set_cal_badge(self, kind: str, text: str, ready: bool) -> None:
        lbl = self._cal_status_lbls[kind]
        lbl.setText(text)
        color = PALETTE["accent_green"] if ready else PALETTE["text_muted"]
        lbl.setStyleSheet(f"font-family: Menlo, 'SF Mono', monospace; font-size: 10px; color: {color};")
        if hasattr(self, "_tel_cal_pills") and kind in self._tel_cal_pills:
            pill = self._tel_cal_pills[kind]
            fg = PALETTE["accent_teal"] if ready else PALETTE["text_muted"]
            bg = "rgba(63, 181, 159, 0.14)" if ready else "transparent"
            pill.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border: none; border-radius: 4px; "
                f"padding: 2px 4px; font-family: Menlo, 'SF Mono', monospace; font-size: 9px; font-weight: 600;"
            )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        paths = [Path(u.toLocalFile()) for u in urls if u.isLocalFile()]
        if not paths:
            return
        if len(paths) == 1 and paths[0].suffix.lower() == ".json":
            self._load_project_from_path(paths[0])
            return
        img_exts = IMAGE_EXTENSIONS
        if len(paths) > 1 and all(p.is_file() and p.suffix.lower() in img_exts for p in paths):
            try:
                seq = open_capture(paths)
                self._add_capture_item(seq)
                self._capture_list.setCurrentRow(len(self._captures) - 1)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Failed to Open Sequence", str(exc))
            return
        for p in paths:
            try:
                seq = open_capture(p)
                self._add_capture_item(seq)
                self._capture_list.setCurrentRow(len(self._captures) - 1)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Failed to Open Drop", f"{p.name}: {exc}")

    def _refit_inspector(self) -> None:
        sc = self._inspector_scrolls[self._inspector_stack.currentIndex()]
        if sc.widget() is not None:
            sc.widget().adjustSize()

    def _on_ux_mode_changed(self, idx: int) -> None:
        self._pro_mode = idx == 1
        for sec in self._pro_sections:
            sec.setVisible(self._pro_mode)
        self._refit_inspector()
        self._status_job.setText("Pro Studio Mode" if self._pro_mode else "Standard Studio Mode")

    def _save_project_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Darkroom Project", "helios_project.helios.json", "Helios Project (*.helios.json *.json)"
        )
        if not path:
            return
        payload = {
            "version": 2,
            "darkroom": settings_to_dict(self._gather_darkroom_settings()),
            "stack": {
                "keep_percent": float(self._sl_keep_pct.value()),
                "max_frames": int(self._sl_max_frames.value()),
                "ap_size": int(self._sl_ap_size.value()),
                "min_brightness": float(self._sl_min_bright.value()),
                "drizzle_idx": int(self._seg_drizzle.currentIndex()),
                "combine_idx": int(self._seg_combine.currentIndex()),
            },
            "captures": [seq.metadata.extra.get("path") for _, seq in self._captures if seq.metadata.extra.get("path")],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._status_job.setText(f"Saved project {Path(path).name}")

    def _load_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Darkroom Project", "", "Helios Project (*.helios.json *.json)"
        )
        if path:
            self._load_project_from_path(Path(path))

    def _load_project_from_path(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if "stack" in data:
                st = data["stack"]
                if "keep_percent" in st:
                    self._sl_keep_pct.setValue(float(st["keep_percent"]))
                if "max_frames" in st:
                    self._sl_max_frames.setValue(float(st["max_frames"]))
                if "ap_size" in st:
                    self._sl_ap_size.setValue(float(st["ap_size"]))
                if "min_brightness" in st:
                    self._sl_min_bright.setValue(float(st["min_brightness"]))
                if "drizzle_idx" in st:
                    self._seg_drizzle.setCurrentIndex(int(st["drizzle_idx"]))
                if "combine_idx" in st:
                    self._seg_combine.setCurrentIndex(int(st["combine_idx"]))
            for cap_path in data.get("captures", []):
                p = Path(cap_path)
                if p.exists() and not any(seq.metadata.extra.get("path") == str(p) for _, seq in self._captures):
                    try:
                        self._add_capture_item(open_capture(p))
                    except Exception:
                        pass
            if len(self._captures) > 0 and self._active_capture is None:
                self._capture_list.setCurrentRow(0)
            if "darkroom" in data:
                ds = settings_from_dict(data["darkroom"])
                self._output_crop_rect = ds.output_crop_rect
                self._apply_darkroom_settings_to_ui(ds)
                self._recompute_darkroom(record_history=True)
            self._status_job.setText(f"Loaded project {path.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to Load Project", str(exc))

    def _ingest_calibration_sequence(self, kind: str, seq: CaptureSequence) -> None:
        if kind == "bias":
            mb, cnt = build_master_bias(seq)
            self._calibration.master_bias = mb
            self._calibration.bias_count = cnt
            self._set_cal_badge("bias", f"{cnt}f ready", True)
        elif kind == "dark":
            md, hot, cnt = build_master_dark(seq, master_bias=self._calibration.master_bias)
            self._calibration.master_dark = md
            self._calibration.hot_pixel_mask = hot
            self._calibration.dark_count = cnt
            hot_n = int(np.sum(hot))
            self._set_cal_badge("dark", f"{cnt}f ({hot_n} hot)", True)
        elif kind == "flat":
            mf, cnt = build_master_flat(
                seq, master_bias=self._calibration.master_bias, master_dark=self._calibration.master_dark
            )
            self._calibration.master_flat_norm = mf
            self._calibration.flat_count = cnt
            self._set_cal_badge("flat", f"{cnt}f norm", True)
        self._apply_calibration_to_active()
        self._status_job.setText(f"Master {kind.title()} loaded")

    def _clear_single_calibration(self, kind: str) -> None:
        if kind == "bias":
            self._calibration.master_bias = None
            self._calibration.bias_count = 0
        elif kind == "dark":
            self._calibration.master_dark = None
            self._calibration.hot_pixel_mask = None
            self._calibration.dark_count = 0
        elif kind == "flat":
            self._calibration.master_flat_norm = None
            self._calibration.flat_count = 0
        self._set_cal_badge(kind, "None", False)
        self._apply_calibration_to_active()

    def _clear_calibration_masters(self) -> None:
        for k in ("dark", "bias", "flat"):
            self._clear_single_calibration(k)
        self._status_job.setText("Cleared calibration masters")

    def _on_calibration_toggled(self, enabled: bool) -> None:
        self._calibration.enabled = enabled
        self._apply_calibration_to_active()

    def _apply_calibration_to_active(self) -> None:
        if self._raw_capture is None:
            return
        if (self._calibration.enabled and self._calibration.has_any) or self._roi_box is not None:
            self._active_capture = CalibratedCaptureSequence(
                self._raw_capture, masters=self._calibration, roi_box=self._roi_box
            )
        else:
            self._active_capture = self._raw_capture
        m = self._active_capture.metadata
        self._meta_labels["resolution"].setText(f"{m.width} × {m.height}")
        self._seek_frame(self._current_frame_idx)
        self._refresh_ap_preview()

    def _apply_roi_crop(self) -> None:
        if self._raw_capture is None or self._roi_box is None:
            return
        self._apply_calibration_to_active()
        self._btn_crop_roi.setEnabled(False)
        self._btn_uncrop_roi.setEnabled(True)
        self._viewport.clear_interactive_overlays()
        self._seek_frame(0, reset_fit=True)
        self._refresh_ap_preview()
        if self._chk_auto_quality.isChecked():
            self._run_analyze_quality(auto_silent=True)
        self._status_job.setText(f"Cropped to ROI ({self._active_capture.metadata.width}×{self._active_capture.metadata.height})")

    def _reset_roi_crop(self) -> None:
        if self._raw_capture is None:
            return
        self._roi_box = None
        self._btn_crop_roi.setEnabled(False)
        self._btn_uncrop_roi.setEnabled(False)
        self._quality_report = None
        self._stack_result = None
        self._apply_calibration_to_active()
        self._seek_frame(0, reset_fit=True)
        self._refresh_ap_preview()
        if self._chk_auto_quality.isChecked():
            self._run_analyze_quality(auto_silent=True)
        self._status_job.setText(f"Restored full capture ({self._active_capture.metadata.width}×{self._active_capture.metadata.height})")

    # ------------------------------------------------------------------ Actions
    def _open_file_dialog(self) -> None:
        raw_flt = " ".join(f"*{e}" for e in sorted(RAW_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Planetary Capture (SER, Video, FITS, RAW/DNG, TIFF, PNG, JPG, HEIC)",
            "",
            f"Astro Media (*.ser *.avi *.mp4 *.mov *.mkv *.webm *.m4v *.fits *.fit *.tif *.tiff *.png *.jpg *.jpeg *.webp *.bmp *.heic *.heif {raw_flt});;Camera RAW ({raw_flt});;All Files (*)",
        )
        if not path:
            return
        try:
            seq = open_capture(path)
            self._add_capture_item(seq, source_path=Path(path))
            self._capture_list.setCurrentRow(len(self._captures) - 1)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to Open Capture", str(exc))

    def _open_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Image Sequence Folder (FITS / TIFF / PNG)")
        if not folder:
            return
        try:
            seq = open_capture(folder)
            self._add_capture_item(seq, source_path=Path(folder))
            self._capture_list.setCurrentRow(len(self._captures) - 1)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to Open Folder", str(exc))

    def _join_queued_captures(self) -> None:
        """Combine multiple loaded clips or pick files to concatenate seamlessly."""
        if len(self._captures) >= 2:
            seqs = [s for _, s in self._captures]
            joined = ConcatenatedCaptureSequence(seqs)
            first_src = self._source_path_map.get(id(seqs[0]))
            self._add_capture_item(joined, source_path=first_src)
            self._capture_list.setCurrentRow(len(self._captures) - 1)
            self._status_job.setText(f"Joined {len(seqs)} clips ({len(joined):,} total frames)")
            self._set_advisor(f"Concatenated {len(seqs)} clips into {len(joined):,} frames.", "ok")
            return
        raw_flt = " ".join(f"*{e}" for e in sorted(RAW_EXTENSIONS))
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select 2 or More Captures to Concatenate",
            "",
            f"Astro Media (*.ser *.avi *.mp4 *.mov *.mkv *.webm *.m4v *.fits *.fit *.tif *.tiff *.png *.jpg *.jpeg *.webp *.bmp *.heic {raw_flt});;All Files (*)",
        )
        if len(paths) < 2:
            if paths:
                QMessageBox.information(self, "Concatenate Clips", "Select at least 2 capture files or load 2+ clips into the queue.")
            return
        try:
            seqs = [open_capture(p) for p in paths]
            joined = ConcatenatedCaptureSequence(seqs)
            self._add_capture_item(joined, source_path=Path(paths[0]))
            self._capture_list.setCurrentRow(len(self._captures) - 1)
            self._status_job.setText(f"Joined {len(seqs)} clips ({len(joined):,} total frames)")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Join Clips Failed", str(exc))

    def _on_pipp_preset_changed(self, idx: int) -> None:
        """Pre-process profile quick configuration."""
        txt = self._combo_pipp_preset.currentText()
        if txt == "Planetary (Center & Crop)":
            self._seg_stab_mode.setCurrentIndex(1)
            self._combo_crop_preset.setCurrentText(CropPreset.AUTO_AOI.value)
            self._sl_crop_padding.setValue(1.75)
            self._chk_auto_detect_thresh.setChecked(True)
        elif txt == "Solar / Lunar Full Disc":
            self._seg_stab_mode.setCurrentIndex(1)
            self._combo_crop_preset.setCurrentText(CropPreset.AUTO_AOI_TIGHT.value)
            self._sl_crop_padding.setValue(1.30)
            self._chk_pipp_reject.setChecked(True)
        elif txt == "Solar / Lunar Close-Up":
            self._seg_stab_mode.setCurrentIndex(2)
            self._combo_crop_preset.setCurrentText(CropPreset.CENTER_ONLY.value)
        elif txt == "Solar / Lunar Cut-Off":
            self._seg_stab_mode.setCurrentIndex(2)
            self._combo_crop_preset.setCurrentText(CropPreset.AUTO_AOI_TIGHT.value)
            self._sl_crop_padding.setValue(1.20)

    def _add_capture_item(self, seq: CaptureSequence, source_path: Optional[Path] = None) -> None:
        if source_path is not None:
            self._source_path_map[id(seq)] = Path(source_path)
        self._captures.append((seq.metadata.name, seq))
        icon = _make_thumbnail_icon(seq.get_frame(0), size=38)
        item = QListWidgetItem(
            icon,
            f"{seq.metadata.name}\n{seq.metadata.width}×{seq.metadata.height} • {len(seq)}f • {seq.metadata.fps:.0f}fps",
        )
        self._capture_list.addItem(item)
        if hasattr(self, "_cap_stack"):
            self._cap_stack.setCurrentIndex(1)
        total_f = sum(len(s) for _, s in self._captures)
        self._queue_count_lbl.setText(f"{len(self._captures)} clips • {total_f}f")

    def _on_capture_context_menu(self, pos: QPoint) -> None:
        item = self._capture_list.itemAt(pos)
        if item is None:
            return
        row = self._capture_list.row(item)
        menu = QMenu(self)
        menu.addAction("Auto-Center & Crop ROI").triggered.connect(self._run_stabilize)
        menu.addAction("Remove Capture from Queue").triggered.connect(lambda: self._remove_capture_row(row))
        menu.exec(self._capture_list.mapToGlobal(pos))

    def _remove_capture_row(self, row: int) -> None:
        if row < 0 or row >= len(self._captures):
            return
        self._captures.pop(row)
        self._capture_list.takeItem(row)
        total_f = sum(len(s) for _, s in self._captures)
        self._queue_count_lbl.setText(f"{len(self._captures)} clips • {total_f}f")
        if len(self._captures) == 0:
            self._raw_capture = None
            self._active_capture = None
            self._detection = None
            self._target_id = None
            self._quality_report = None
            self._stack_result = None
            self._combo_stack_cutoff.setVisible(False)
            self._processed_rgb = None
            self._aps = []
            self._viewport.set_images(None, None)
            if hasattr(self, "_cap_stack"):
                self._cap_stack.setCurrentIndex(0)
            self._histogram.update_histogram(None)
            self._tone_curve.update_histogram(None)
            self._quality_graph.set_report(None, self._sl_keep_pct.value())
            if hasattr(self, "_tel_labels"):
                for lbl in self._tel_labels.values():
                    lbl.setText("—")
            if hasattr(self, "_meta_labels"):
                for lbl in self._meta_labels.values():
                    lbl.setText("—")
            self._set_advisor("Tip: Open or drop a .SER, .MP4, .AVI, .JPG, .PNG, or .FITS file to begin.", "muted")
        else:
            next_row = min(row, len(self._captures) - 1)
            self._capture_list.setCurrentRow(next_row)

    def _on_capture_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._captures):
            return
        _, seq = self._captures[row]
        self._raw_capture = seq
        self._roi_box = None
        self._output_crop_rect = None
        self._btn_crop_roi.setEnabled(False)
        self._btn_uncrop_roi.setEnabled(False)
        self._btn_dyn_crop_rst.setEnabled(False)
        self._quality_report = None
        self._stack_result = None
        self._combo_stack_cutoff.setVisible(False)
        self._stage3_cache_key = None
        self._stage3_cache_img = None
        self._processed_source_key = None
        self._processed_rgb = None
        self._snapshot_a = None
        self._btn_cmp_a.setChecked(False)
        self._btn_cmp_a.setEnabled(False)
        self._stepper.resetCompleted()
        self._aps = []
        self._custom_ap_mode = False
        self._anchor_box = None
        self._btn_split.setChecked(False)
        self._viewport.clear_interactive_overlays()
        self._current_frame_idx = 0

        if self._calibration.enabled and self._calibration.has_any:
            self._active_capture = CalibratedCaptureSequence(seq, masters=self._calibration)
        else:
            self._active_capture = seq

        m = self._active_capture.metadata
        self._meta_labels["format"].setText(m.format_label)
        self._meta_labels["resolution"].setText(f"{m.width} × {m.height}")
        self._meta_labels["frames"].setText(f"{m.frame_count:,}")
        self._meta_labels["fps"].setText(f"{m.fps:.1f} fps")
        self._meta_labels["duration"].setText(f"{m.duration_seconds:.1f} s")

        def _fmt_sensor(raw_s: str) -> str:
            import re
            s = (raw_s or "—").strip()
            m_asi = re.search(r"ASI=([^,\n\r;]+)", s, flags=re.IGNORECASE)
            if m_asi:
                name = re.sub(r"temp=.*$", "", m_asi.group(1), flags=re.IGNORECASE).strip()
                m_t = re.search(r"temp=([0-9.]+)", s, flags=re.IGNORECASE)
                out = f"{name} {m_t.group(1)}°C" if m_t else name
            else:
                out = re.sub(r"temp=([0-9.]+)", r" \1°C", s, flags=re.IGNORECASE).strip()
            return (out[:19] + "…") if len(out) > 20 else out

        def _fmt_optics(raw_t: str) -> str:
            import re
            s = (raw_t or "—").strip()
            m_g = re.search(r"gain=([0-9.]+)", s, flags=re.IGNORECASE)
            m_e = re.search(r"exp=([0-9]+(?:\.[0-9])?)", s, flags=re.IGNORECASE)
            if m_g or m_e:
                parts = []
                if m_g:
                    parts.append(f"G{m_g.group(1)}")
                if m_e:
                    parts.append(f"{m_e.group(1)}ms")
                return " • ".join(parts)
            return (s[:19] + "…") if len(s) > 20 else (s or "—")

        sensor_clean = _fmt_sensor(m.sensor)
        optics_clean = _fmt_optics(m.telescope)
        self._meta_labels["sensor"].setText(sensor_clean)
        self._meta_labels["sensor"].setToolTip(m.sensor or "—")
        self._meta_labels["optics"].setText(optics_clean)
        self._meta_labels["optics"].setToolTip(m.telescope or "—")
        self._viewport.set_source_depth_label(f"{m.bit_depth}-bit {m.color_mode}" if m.bit_depth else m.format_label)
        if hasattr(self, "_tel_labels"):
            self._tel_labels["stack"].setText("Raw" if m.frame_count > 1 else "Single")
            self._tel_labels["fwhm"].setText("—")
            self._tel_labels["snr"].setText("—")

        self._frame_slider.setRange(0, max(0, len(seq) - 1))
        self._frame_slider.setValue(0)
        max_idx = max(0, len(seq) - 1)
        self._sp_pipp_start.setRange(0, max_idx)
        self._sp_pipp_end.setRange(0, max_idx)
        self._sp_pipp_start.setValue(0)
        self._sp_pipp_end.setValue(max_idx)
        self._sp_pipp_fps.setValue(float(max(1, min(120, int(round(m.fps or 25.0))))))

        self._quality_graph.set_report(None, self._sl_keep_pct.value())
        self._qual_summary_lbl.setText("Quality: Pending analysis")
        self._btn_apply_rec_pct.setEnabled(False)
        self._seek_frame(0, reset_fit=True)
        self._target_id = None
        self._detection = None
        self._ai_summary_lbl.setText("Target: Not analyzed")
        if hasattr(self, "_tel_labels"):
            self._tel_labels["target"].setText("Not analyzed")
            self._tel_labels["fwhm"].setText("—")
            self._tel_labels["snr"].setText("—")
        self._ai_features_lbl.setText("Click Re-Identify when ready")
        self._ai_notes_lbl.setText("• Auto-analysis disabled on load for instant clip browsing.")
        self._refresh_ap_preview()
        self._status_job.setText(f"Loaded {m.name} ({len(seq)}f) — ready")
        if len(seq) == 1:
            self._qual_summary_lbl.setText("Single image (no multi-frame stack needed)")
            self._set_advisor(
                "Image loaded — jump straight to Stage 3: Process to sharpen & clean, or click Re-Identify.",
                "info",
            )
        else:
            self._set_advisor(
                f"Loaded {len(seq)} frames — click Analyze Quality, Auto-Center & Crop, or Stack when ready.",
                "info",
            )
            if self._chk_auto_quality.isChecked():
                QTimer.singleShot(30, lambda: self._run_analyze_quality(auto_silent=True))

    def _on_bayer_changed(self) -> None:
        if self._raw_capture is None:
            return
        txt = self._combo_bayer.currentText()
        mapping = {
            "Auto (Header)": None,
            "MONO": SerColorID.MONO,
            "BAYER_RGGB": SerColorID.BAYER_RGGB,
            "BAYER_GRBG": SerColorID.BAYER_GRBG,
            "BAYER_GBRG": SerColorID.BAYER_GBRG,
            "BAYER_BGGR": SerColorID.BAYER_BGGR,
        }
        self._raw_capture.set_bayer_override(mapping.get(txt))
        self._quality_report = None
        self._stack_result = None
        self._combo_stack_cutoff.setVisible(False)
        self._stage3_cache_key = None
        self._stage3_cache_img = None
        self._processed_source_key = None
        self._apply_calibration_to_active()
        self._status_job.setText(f"Debayer set to {txt}")

    def _on_debayer_algo_changed(self) -> None:
        if self._raw_capture is None:
            return
        txt = self._combo_debayer_algo.currentText()
        algo = next((d for d in DebayerAlgorithm if d.value == txt), DebayerAlgorithm.EDGE_AWARE)
        self._raw_capture.set_debayer_algorithm(algo)
        self._apply_calibration_to_active()
        self._seek_frame(self._current_frame_idx)
        self._status_job.setText(f"Debayer algorithm: {algo.value}")

    def _seek_frame(self, idx: int, reset_fit: bool = False) -> None:
        if self._active_capture is None:
            return
        n = len(self._active_capture)
        if n == 0:
            return
        idx = max(0, min(n - 1, idx))
        self._current_frame_idx = idx
        self._frame_slider.setValue(idx)
        self._frame_counter_lbl.setText(f"Frame {idx + 1} / {n}")

        if self._inspector_stack.currentIndex() >= 2 and (self._stack_result is not None or self._active_capture is not None):
            self._show_darkroom_view(reset_fit=reset_fit)
        else:
            fr = self._active_capture.get_frame(idx)
            self._detection = detect_target(fr, mode=self._selected_stab_mode(), method=self._selected_center_method())
            self._viewport.set_images(fr, fr, reset_fit=reset_fit)
            if self._active_capture is not None:
                m_cur = self._active_capture.metadata
                self._viewport.set_source_depth_label(f"{m_cur.bit_depth}-bit {m_cur.color_mode}" if m_cur.bit_depth else m_cur.format_label)
            self._viewport.set_overlays(
                aps=self._aps if self._inspector_stack.currentIndex() == 1 else [],
                detection=self._detection,
                target_id=self._target_id,
                anchor_box=self._anchor_box,
            )
            self._histogram.update_histogram(fr, None, self._sl_black.value(), self._sl_white.value())
            self._tone_curve.update_histogram(fr)

    def _on_play_toggled(self, playing: bool) -> None:
        self._btn_play.setIcon(make_icon("pause" if playing else "play", PALETTE["text_primary"], 13))
        if playing:
            self._play_timer.start()
        else:
            self._play_timer.stop()

    def _step_playback(self) -> None:
        if self._active_capture is None or len(self._active_capture) == 0:
            return
        self._seek_frame((self._current_frame_idx + 1) % len(self._active_capture))

    def _selected_stab_mode(self) -> StabilizeMode:
        idx = self._seg_stab_mode.currentIndex()
        return [StabilizeMode.AUTO, StabilizeMode.PLANET, StabilizeMode.SURFACE][max(0, min(2, idx))]

    def _selected_center_method(self) -> CenterMethod:
        val = self._combo_center_method.currentText()
        return next((m for m in CenterMethod if m.value == val), CenterMethod.AUTO)

    def _selected_crop_preset(self) -> CropPreset:
        val = self._combo_crop_preset.currentText()
        return next((c for c in CropPreset if c.value == val), CropPreset.AUTO_AOI)

    def _on_crop_preset_changed(self) -> None:
        cp = self._selected_crop_preset()
        defaults = {
            CropPreset.AUTO_AOI_TIGHT: 1.35,
            CropPreset.AUTO_AOI: 1.75,
            CropPreset.AUTO_AOI_WIDE: 2.40,
            CropPreset.AUTO_AOI_ULTRA: 3.20,
        }
        if cp in defaults:
            self._sl_crop_padding.setValue(defaults[cp])
            self._sl_crop_padding.setEnabled(True)
        else:
            self._sl_crop_padding.setEnabled(cp not in (CropPreset.CENTER_ONLY,))

    def _selected_quality_metric(self) -> QualityMetric:
        idx = self._seg_quality_metric.currentIndex()
        return [
            QualityMetric.MODIFIED_LAPLACIAN,
            QualityMetric.TENENGRAD,
            QualityMetric.BRENNER,
            QualityMetric.FFT_POWER,
        ][max(0, min(3, idx))]

    def _on_target_override_changed(self, idx: int) -> None:
        if self._active_capture is None:
            return
        if idx == 0:
            self._run_target_identification()
            return
        name = self._combo_target_override.currentText()
        presets = {
            "Jupiter": (StabilizeMode.PLANET, CenterMethod.COG, 40, 4, False, False, 90.0),
            "Saturn": (StabilizeMode.PLANET, CenterMethod.COG, 40, 5, True, False, 240.0),
            "Mars": (StabilizeMode.PLANET, CenterMethod.COG, 32, 4, False, True, 180.0),
            "Venus / Mercury": (StabilizeMode.PLANET, CenterMethod.CRESCENT_RANSAC, 32, 5, False, True, None),
            "Lunar Surface": (StabilizeMode.SURFACE, CenterMethod.SURFACE_FFT, 32, 4, False, True, None),
            "Solar Surface": (StabilizeMode.SURFACE, CenterMethod.SURFACE_FFT, 32, 4, False, False, None),
            "Uranus / Neptune": (StabilizeMode.PLANET, CenterMethod.COG, 24, 6, False, False, 300.0),
        }
        if name in presets:
            sm, cm, ap_s, nr, ra, ld, rot = presets[name]
            tid = TargetIdentification(
                target_name=name,
                confidence=1.0,
                stabilize_mode=sm,
                recommended_center_method=cm,
                recommended_ap_size=ap_s,
                recommended_noise_robust=nr,
                ring_aware=ra,
                limb_deringing=ld,
                max_rotation_seconds=rot,
                features={"override": 1.0},
                notes=[f"Manual target profile active: {name}."],
            )
            self._target_id = tid
            self._ai_summary_lbl.setText(f"Target: {name} (Manual)")
        if hasattr(self, "_tel_labels"):
            self._tel_labels["target"].setText(f"{name} (Manual)")
            self._ai_features_lbl.setText("Manual profile override")
            self._ai_notes_lbl.setText(f"• {tid.notes[0]}")
            self._viewport.set_overlays(detection=self._detection, target_id=tid, anchor_box=self._anchor_box)

    def _run_target_identification(self) -> None:
        if self._active_capture is None:
            return
        if hasattr(self, "_combo_target_override") and self._combo_target_override.currentIndex() > 0:
            self._combo_target_override.blockSignals(True)
            self._combo_target_override.setCurrentIndex(0)
            self._combo_target_override.blockSignals(False)
        k = min(8, len(self._active_capture))
        sample = np.mean([self._active_capture.get_frame(i) for i in range(k)], axis=0).astype(np.float32)
        det = detect_target(sample, mode=self._selected_stab_mode(), method=self._selected_center_method())
        tid = identify_target(sample, detection=det)
        self._detection = det
        self._target_id = tid
        self._ai_summary_lbl.setText(f"Target: {tid.target_name} ({tid.confidence * 100:.0f}%)")
        if hasattr(self, "_tel_labels"):
            self._tel_labels["target"].setText(f"{tid.target_name} ({tid.confidence * 100:.0f}%)")
        feats = "  •  ".join(f"{k}: {v}" for k, v in list(tid.features.items())[:4])
        self._ai_features_lbl.setText(feats or "Extended surface target")
        self._ai_notes_lbl.setText("\n".join(f"• {n}" for n in tid.notes))
        if tid.stabilize_mode == StabilizeMode.SURFACE:
            h, w, _ = sample.shape
            bw, bh = max(64, int(w * 0.34)), max(64, int(h * 0.34))
            self._anchor_box = ((w - bw) // 2, (h - bh) // 2, bw, bh)
        else:
            self._anchor_box = None
        self._viewport.set_overlays(detection=det, target_id=tid, anchor_box=self._anchor_box)

    def _apply_ai_preset(self) -> None:
        if self._target_id is None:
            return
        tid = self._target_id
        self._seg_stab_mode.setCurrentIndex(2 if tid.stabilize_mode == StabilizeMode.SURFACE else 1)
        self._combo_center_method.setCurrentText(tid.recommended_center_method.value)
        self._sl_ap_size.setValue(float(tid.recommended_ap_size))
        self._sl_noise_robust.setValue(float(tid.recommended_noise_robust))
        if tid.limb_deringing:
            self._sl_rl_dering.setValue(0.03)
        self._refresh_ap_preview()
        self._status_job.setText(f"Applied Profile Preset for {tid.target_name}")

    def _refresh_ap_preview(self) -> None:
        if self._active_capture is None or self._custom_ap_mode:
            return
        fr = self._active_capture.get_frame(self._current_frame_idx)
        self._aps = generate_ap_grid(
            fr,
            ap_size=int(self._sl_ap_size.value()),
            min_brightness=float(self._sl_min_bright.value()),
            close_to_edge=self._chk_close_edge.isChecked(),
            multiscale=self._chk_multiscale_ap.isChecked(),
        )
        self._viewport.set_overlays(aps=self._aps)

    def _reset_to_auto_ap_grid(self) -> None:
        self._custom_ap_mode = False
        self._refresh_ap_preview()
        self._status_job.setText(f"Generated {len(self._aps)} alignment points")

    def _clear_all_aps(self) -> None:
        self._custom_ap_mode = True
        self._aps = []
        self._viewport.set_overlays(aps=self._aps)
        self._status_job.setText("Cleared AP mesh (use Manual AP tool to place APs)")

    def _on_manual_ap_added(self, ix: int, iy: int) -> None:
        if self._active_capture is None:
            return
        self._custom_ap_mode = True
        ap_sz = int(self._sl_ap_size.value())
        fr = to_luminance(self._active_capture.get_frame(self._current_frame_idx))
        h, w = fr.shape
        cx = max(ap_sz // 2, min(w - ap_sz // 2, ix))
        cy = max(ap_sz // 2, min(h - ap_sz // 2, iy))
        self._aps.append(AlignmentPoint(x=cx, y=cy, size=ap_sz, local_mean=float(fr[cy, cx]), local_grad=0.05))
        self._btn_ap_grid.setChecked(True)
        self._viewport.set_overlays(aps=self._aps)
        self._status_job.setText(f"Added AP at ({cx}, {cy}) • Total {len(self._aps)} APs")

    def _on_manual_ap_removed(self, ix: int, iy: int) -> None:
        if not self._aps:
            return
        self._custom_ap_mode = True
        idx = min(range(len(self._aps)), key=lambda i: (self._aps[i].x - ix) ** 2 + (self._aps[i].y - iy) ** 2)
        ap = self._aps[idx]
        if (ap.x - ix) ** 2 + (ap.y - iy) ** 2 <= (ap.size * 1.2) ** 2:
            self._aps.pop(idx)
            self._viewport.set_overlays(aps=self._aps)
            self._status_job.setText(f"Removed AP • Remaining {len(self._aps)} APs")

    # ------------------------------------------------------------------ Background Jobs
    def _start_worker(self, fn: Callable[..., object], on_done: Callable[[object], None], label: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._status_job.setText(label)
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._worker = _TaskWorker(fn)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished_result.connect(lambda res: self._on_worker_finished(res, on_done))
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_worker_progress(self, step: int, total: int, msg: str) -> None:
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(step)
        if msg:
            self._status_job.setText(msg)

    def _on_worker_finished(self, result: object, callback: Callable[[object], None]) -> None:
        if self._worker is not None:
            self._worker.wait(500)
        self._progress.setVisible(False)
        callback(result)

    def _on_worker_failed(self, err: str) -> None:
        if self._worker is not None:
            self._worker.wait(500)
        self._progress.setVisible(False)
        self._status_job.setText("Error")
        QMessageBox.critical(self, "Processing Error", err)

    def _run_stabilize(self) -> None:
        if self._active_capture is None:
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        src = self._active_capture
        mode = self._selected_stab_mode()
        method = self._selected_center_method()
        crop_preset = self._selected_crop_preset()
        roi_padding = float(self._sl_crop_padding.value())
        eq = self._chk_pipp_equalize.isChecked()
        keep_best = float(self._sl_pipp_keep.value())
        reject_bad = self._chk_pipp_reject.isChecked()
        cloud_pct = float(self._sl_pipp_cloud.value())
        med_clean = self._chk_pipp_median.isChecked()
        pre_gamma = float(self._sl_pipp_gamma.value())
        stretch_pct = float(self._sl_pipp_stretch.value())
        pipp_fh = self._chk_pipp_flip_h.isChecked()
        pipp_fv = self._chk_pipp_flip_v.isChecked()
        pipp_rot = int(self._seg_pipp_rot.currentIndex())
        f_start = int(self._sp_pipp_start.value())
        f_end = int(self._sp_pipp_end.value())
        f_range = (f_start, f_end) if (len(src) >= 2 and (f_start > 0 or (0 < f_end < len(src) - 1))) else None
        mono_txt = self._combo_pipp_mono.currentText()
        conv_mono = mono_txt != "Color (RGB)"
        mono_ch = mono_txt.split("(")[-1].rstrip(")") if conv_mono else "Luminance"
        thresh_u8 = None if self._chk_auto_detect_thresh.isChecked() else int(self._sl_detect_thresh.value())
        anchor = self._anchor_box

        def _job(emit):
            return stabilize_sequence(
                src,
                mode=mode,
                method=method,
                roi_padding=roi_padding,
                crop_preset=crop_preset,
                anchor_box=anchor,
                equalize_brightness=eq,
                keep_best_pct=keep_best,
                frame_range=f_range,
                reject_bad_frames=reject_bad,
                min_cloud_flux_pct=cloud_pct,
                convert_to_mono=conv_mono,
                mono_channel=mono_ch,
                pre_median_filter=med_clean,
                pre_gamma=pre_gamma,
                stretch_white_pct=stretch_pct,
                detect_threshold_u8=thresh_u8,
                flip_h=pipp_fh,
                flip_v=pipp_fv,
                rotate_steps=pipp_rot,
                progress_cb=lambda s, t: emit(s, t, f"Stabilizing frame {s}/{t}..."),
            )

        def _done(res):
            seq, det, _ = res
            self._active_capture = seq
            self._detection = det
            self._quality_report = None
            self._stack_result = None
            self._combo_stack_cutoff.setVisible(False)
            self._btn_uncrop_roi.setEnabled(True)
            self._stepper.setCompleted(0, True)
            self._seek_frame(0, reset_fit=True)
            self._refresh_ap_preview()
            self._status_job.setText(f"Stabilized ({seq.metadata.width}×{seq.metadata.height})")
            self._set_advisor(
                f"Centered & cropped ({seq.metadata.width}×{seq.metadata.height}) — click Analyze Quality or Stack in Stage 2.",
                "ok",
            )
            if self._chk_auto_quality.isChecked():
                self._run_analyze_quality(auto_silent=True)

        self._start_worker(_job, _done, "Stabilizing & centering capture...")

    def _export_stabilized_ser(self) -> None:
        if self._active_capture is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Stabilized SER v3", "stabilized.ser", "SER Video (*.ser)")
        if not path:
            return
        frames = np.stack(
            [np.round(self._active_capture.get_frame(i) * 65535.0).astype(np.uint16) for i in range(len(self._active_capture))],
            axis=0,
        )
        write_ser(path, frames, color_id=SerColorID.RGB, pixel_depth=16)
        self._status_job.setText(f"Saved {Path(path).name}")

    def _export_pipp_sequence_dialog(self, boomerang: bool = False) -> None:
        if self._active_capture is None:
            QMessageBox.information(self, "Export Sequence", "Load a capture first.")
            return
        seq = self._active_capture
        if boomerang:
            path, flt = QFileDialog.getSaveFileName(
                self,
                "Export Forward-Reverse Boomerang Animation",
                "boomerang.ser",
                "SER Video v3 (*.ser);;AVI Video (*.avi)",
            )
            if not path:
                return
            fmt = "AVI" if path.lower().endswith(".avi") or "AVI" in flt else "SER"
            export_preprocessed_sequence(seq, path, fmt=fmt, boomerang=True)
            self._status_job.setText(f"Exported Boomerang {fmt}: {Path(path).name}")
            return

        path, flt = QFileDialog.getSaveFileName(
            self,
            "Export Pre-Processed Sequence",
            "preprocessed.avi",
            "AVI (DIB Raw Uncompressed) (*.avi);;SER Video v3 (*.ser);;AVI (MJPEG Compressed) (*.avi);;TIFF Sequence Folder (*_tiff);;PNG Sequence Folder (*_png)",
        )
        if not path:
            return
        if "TIFF" in flt:
            fmt = "TIFF"
        elif "PNG" in flt:
            fmt = "PNG"
        elif "DIB Raw" in flt:
            fmt = "AVI_RAW"
        elif "AVI" in flt or path.lower().endswith(".avi"):
            fmt = "AVI"
        else:
            fmt = "SER"
        order_map = {
            "Forward": "Forward",
            "Reverse": "Reverse",
            "Boomerang (Fwd+Rev)": "Boomerang",
            "Loop 2x": "Loop 2x",
        }
        ord_choice = order_map.get(self._combo_pipp_order.currentText(), "Forward")
        fps_val = float(self._sp_pipp_fps.value())
        overlay_on = self._chk_pipp_overlay.isChecked()
        export_preprocessed_sequence(
            seq,
            path,
            fmt=fmt,
            boomerang=(ord_choice == "Boomerang"),
            fps=fps_val,
            order=ord_choice,
            timestamp_overlay=overlay_on,
        )
        self._status_job.setText(f"Exported {fmt} ({ord_choice}, {fps_val:.0f}fps): {Path(path).name}")

    def _test_detect_threshold(self) -> None:
        if self._active_capture is None:
            return
        fr = self._active_capture.get_frame(self._current_frame_idx)
        thresh_u8 = None if self._chk_auto_detect_thresh.isChecked() else int(self._sl_detect_thresh.value())
        det = detect_target(
            fr,
            mode=self._selected_stab_mode(),
            method=self._selected_center_method(),
            detect_threshold_u8=thresh_u8,
        )
        self._detection = det
        self._viewport.set_overlays(aps=self._aps, detection=det, target_id=self._target_id, anchor_box=self._anchor_box)
        px_cnt = int(np.sum(det.mask))
        bx, by, bw, bh = det.bbox
        mode_lbl = "Auto" if thresh_u8 is None else f"Manual {thresh_u8}"
        self._set_advisor(f"Threshold Test ({mode_lbl}): {px_cnt:,} px detected (box {bw}×{bh} px).", "info")
        self._status_job.setText(f"Detect test ({mode_lbl}): {bw}×{bh} px")

    def _on_min_bright_float_changed(self, val: float) -> None:
        self._sp_min_bright_u8.setValue(float(round(val * 255.0)))
        self._refresh_ap_preview()

    def _on_min_bright_u8_changed(self, val_u8: float) -> None:
        self._sl_min_bright.setValue(float(np.clip(val_u8 / 255.0, 0.01, 0.35)))
        self._refresh_ap_preview()

    def _sync_levels_u8_from_sliders(self) -> None:
        if hasattr(self, "_sp_black_u8"):
            self._sp_black_u8.setValue(float(round(self._sl_black.value() * 255.0)))
        if hasattr(self, "_sp_white_u8"):
            self._sp_white_u8.setValue(float(round(self._sl_white.value() * 255.0)))

    def _on_levels_u8_changed(self) -> None:
        bp = float(np.clip(self._sp_black_u8.value() / 255.0, 0.0, 0.45))
        wp = float(np.clip(self._sp_white_u8.value() / 255.0, max(0.40, bp + 0.05), 1.0))
        self._sl_black.setValue(bp)
        self._sl_white.setValue(wp)
        self._schedule_darkroom_update()

    def _set_advisor(self, text: str, level: str = "muted") -> None:
        color_map = {
            "muted": PALETTE["text_secondary"],
            "info": PALETTE["accent_blue_hi"],
            "ok": PALETTE["accent_green"],
            "warn": PALETTE["accent_amber"],
        }
        c = color_map.get(level, PALETTE["text_secondary"])
        self._advisor_lbl.setStyleSheet(
            f"background-color: {PALETTE['bg_input']}; color: {c}; "
            f"border-top: 1px solid {PALETTE['border']}; padding: 5px 10px; font-size: 10.5px;"
        )
        self._advisor_lbl.setText(text)

    def _apply_quality_report(self, report: QualityReport, jump_to_best: bool = True) -> None:
        self._quality_report = report
        self._quality_graph.set_report(report, self._sl_keep_pct.value())
        n = len(report.raw_scores)
        if n <= 1:
            self._rec_keep_pct = 100.0
            self._qual_summary_lbl.setText("1 frame • Quality 100%")
        else:
            best_i = int(report.sorted_indices[0]) + 1
            med_pct = float(np.median(report.raw_scores)) * 100.0
            rec = float(np.clip(round(100.0 * float(np.mean(report.raw_scores >= 0.55))), 15.0, 80.0))
            self._rec_keep_pct = rec
            self._qual_summary_lbl.setText(
                f"{n}f • Best #{best_i} • Median {med_pct:.0f}% • Rec. {rec:.0f}%"
            )
            self._set_advisor(
                f"Seeing analyzed • Best frame #{best_i} • Recommended Stack: {rec:.0f}%.",
                "info",
            )
        self._btn_apply_rec_pct.setEnabled(True)
        if jump_to_best and len(report.sorted_indices) > 0:
            self._seek_frame(int(report.sorted_indices[0]))

    def _apply_recommended_stack_pct(self) -> None:
        self._sl_keep_pct.setValue(self._rec_keep_pct)
        self._quality_graph.set_cutoff(self._rec_keep_pct)
        self._status_job.setText(f"Set Stack Ratio to recommended {self._rec_keep_pct:.0f}%")

    def _run_analyze_quality(self, auto_silent: bool = False) -> None:
        if self._active_capture is None:
            return
        seq = self._active_capture
        metric = self._selected_quality_metric()
        nr = int(self._sl_noise_robust.value())
        norm_b = self._chk_qual_norm_bright.isChecked()
        mask = self._detection.mask if (self._detection is not None and np.any(self._detection.mask)) else None
        if len(seq) <= 1:
            rep = analyze_sequence_quality(seq, metric=metric, noise_robust=nr, active_mask=mask, normalize_brightness=norm_b)
            self._apply_quality_report(rep, jump_to_best=False)
            return

        def _job(emit):
            return analyze_sequence_quality(
                seq, metric=metric, noise_robust=nr, active_mask=mask,
                normalize_brightness=norm_b,
                progress_cb=lambda s, t: emit(s, t, f"Scoring quality {s}/{t}..."),
            )

        def _done(report: QualityReport):
            self._apply_quality_report(report, jump_to_best=not auto_silent)
            self._status_job.setText(f"Quality analyzed ({len(report.raw_scores)}f • Rec. {self._rec_keep_pct:.0f}%)")

        self._start_worker(_job, _done, "Auto-analyzing frame quality..." if auto_silent else "Analyzing frame quality...")

    def _run_stack(self) -> None:
        if self._active_capture is None:
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        custom_aps = list(self._aps) if (self._custom_ap_mode and self._aps) else None
        if self._quality_report is None:
            seq = self._active_capture
            metric = self._selected_quality_metric()
            nr = int(self._sl_noise_robust.value())
            mask = self._detection.mask if (self._detection is not None and np.any(self._detection.mask)) else None
            cfg = self._build_stack_config()

            def _chained_job(emit):
                rep = analyze_sequence_quality(
                    seq, metric=metric, noise_robust=nr, active_mask=mask,
                    normalize_brightness=self._chk_qual_norm_bright.isChecked(),
                    progress_cb=lambda s, t: emit(s, t, f"Analyzing quality {s}/{t}..."),
                )
                stk = stack_sequence(seq, rep, cfg, custom_aps=custom_aps, progress_cb=emit)
                return rep, stk

            def _chained_done(res):
                rep, stk = res
                self._apply_quality_report(rep, jump_to_best=False)
                self._on_stack_complete(stk)

            self._start_worker(_chained_job, _chained_done, "Analyzing & stacking...")
            return

        seq = self._active_capture
        rep = self._quality_report
        cfg = self._build_stack_config()
        self._start_worker(
            lambda emit: stack_sequence(seq, rep, cfg, custom_aps=custom_aps, progress_cb=emit),
            self._on_stack_complete,
            "Stacking frames...",
        )

    def _build_stack_config(self) -> StackConfig:
        metric = self._selected_quality_metric()
        comb = CombineMethod.WINSORIZED_SIGMA if self._seg_combine.currentIndex() == 0 else CombineMethod.WEIGHTED_MEAN
        d_idx = self._seg_drizzle.currentIndex()
        scale = {0: 1.0, 1: 1.5, 2: 2.0, 3: 3.0}.get(d_idx, 1.0)
        multi_cuts: list[float] = []
        raw_txt = self._edit_multi_cutoffs.text().strip()
        if raw_txt:
            for tok in raw_txt.split(","):
                try:
                    val = float(tok.strip().rstrip("%"))
                    if 1.0 <= val <= 100.0:
                        multi_cuts.append(val)
                except ValueError:
                    pass
        deband_modes = ["Off", "Horizontal", "Vertical", "Both"]
        sig_thresh = float(self._sl_sigma_clip.value())
        return StackConfig(
            keep_percent=float(self._sl_keep_pct.value()),
            ap_size=int(self._sl_ap_size.value()),
            min_brightness=float(self._sl_min_bright.value()),
            quality_metric=metric,
            noise_robust=int(self._sl_noise_robust.value()),
            combine_method=comb,
            sigma_low=sig_thresh,
            sigma_high=sig_thresh,
            double_stack_ref=self._chk_double_ref.isChecked(),
            drizzle_scale=scale,
            max_ap_shift=float(self._sl_max_ap_shift.value()),
            normalize_stack=self._chk_norm_stack.isChecked(),
            normalize_percent=float(self._sl_norm_pct.value()),
            multiscale_ap=self._chk_multiscale_ap.isChecked(),
            close_to_edge=self._chk_close_edge.isChecked(),
            max_frames=int(self._sl_max_frames.value()),
            force_global_quality=self._chk_global_qual.isChecked(),
            ref_frame_count=int(self._sl_ref_frames.value()),
            sharpen_stack=self._chk_as_sharpen.isChecked(),
            sharpen_blend_raw_pct=float(self._sl_as_blend_raw.value()),
            rgb_align_on_stack=self._chk_as_rgb_align.isChecked(),
            multi_cutoffs=multi_cuts or None,
            detect_abrupt_artifacts=self._chk_as_artifacts.isChecked(),
            deband_mode=deband_modes[max(0, min(3, self._seg_as_deband.currentIndex()))],
            quality_weight_exp=float(self._sl_weight_exp.value()),
        )

    def _run_batch_stack(self) -> None:
        if not self._captures:
            QMessageBox.information(self, "Batch Stack", "Load one or more captures into the queue first.")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Choose Output Folder for Batch Stacked Masters")
        if not out_dir:
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)

        clips = list(self._captures)
        cal = self._calibration
        metric = self._selected_quality_metric()
        nr = int(self._sl_noise_robust.value())
        cfg = self._build_stack_config()
        target_dir = Path(out_dir)

        def _batch_job(emit):
            exported: list[Path] = []
            for idx, (name, raw_seq) in enumerate(clips):
                emit(idx, len(clips), f"Batch ({idx + 1}/{len(clips)}): {name}...")
                seq = (
                    CalibratedCaptureSequence(raw_seq, masters=cal)
                    if (cal.enabled and cal.has_any)
                    else raw_seq
                )
                rep = analyze_sequence_quality(seq, metric=metric, noise_robust=nr)
                stk = stack_sequence(seq, rep, cfg)
                stem = Path(name).stem
                out_file = target_dir / f"{stem}_stack.tiff"
                export_image(out_file, stk.raw_stack, bit_depth=16, metadata=raw_seq.metadata)
                exported.append(out_file)
            return exported

        def _batch_done(exported: list[Path]) -> None:
            self._status_job.setText(f"Batch stacked {len(exported)} captures to {target_dir.name}/")

        self._start_worker(_batch_job, _batch_done, f"Batch stacking {len(clips)} captures...")

    def _on_stack_complete(self, stk: StackResult) -> None:
        self._stack_result = stk
        self._primary_raw_stack = stk.raw_stack
        self._combo_stack_cutoff.blockSignals(True)
        self._combo_stack_cutoff.clear()
        has_variants = bool(stk.extra_stacks) or (stk.sharpened_stack is not None)
        if has_variants:
            self._combo_stack_cutoff.addItem(f"Primary Raw ({self._sl_keep_pct.value():.0f}%)")
            for pct in sorted(stk.extra_stacks.keys()):
                self._combo_stack_cutoff.addItem(f"Cutoff {pct:.0f}%")
            if stk.sharpened_stack is not None:
                self._combo_stack_cutoff.addItem("Sharpened Copy (_sharp)")
            self._combo_stack_cutoff.setVisible(True)
        else:
            self._combo_stack_cutoff.setVisible(False)
        self._combo_stack_cutoff.blockSignals(False)

        self._stage3_cache_key = None
        self._stage3_cache_img = None
        self._processed_rgb = None
        self._processed_source_key = None
        self._aps = stk.alignment_points
        self._stepper.setCompleted(0, True)
        self._stepper.setCompleted(1, True)
        sr, sb = measure_rgb_dispersion(stk.raw_stack)
        self._rgb_measured_lbl.setText(f"R({sr[0]:+.2f},{sr[1]:+.2f}) B({sb[0]:+.2f},{sb[1]:+.2f})")
        fwhm, snr_db = estimate_fwhm_and_snr(stk.raw_stack)
        if self._quality_report is not None:
            prev_txt = self._qual_summary_lbl.text().split(" • FWHM")[0]
            self._qual_summary_lbl.setText(f"{prev_txt} • FWHM {fwhm:.1f}px • SNR {snr_db:.1f}dB")
        self._btn_split.setChecked(True)
        self._switch_stage(2)
        self._recompute_darkroom(record_history=False)

        # Auto-Save Stack to Source Folder (Helios_PXX)
        if hasattr(self, "_chk_as_auto_save") and self._chk_as_auto_save.isChecked() and self._raw_capture is not None:
            src_p = self._source_path_map.get(id(self._raw_capture))
            if src_p is not None:
                base_dir = src_p if src_p.is_dir() else src_p.parent
                pct_i = int(round(self._sl_keep_pct.value()))
                out_folder = base_dir / f"Helios_P{pct_i}"
                stem = src_p.stem or "capture"
                out_file = out_folder / f"{stem}_P{pct_i}_ap{len(stk.alignment_points)}.tiff"
                export_image(out_file, self._primary_raw_stack, bit_depth=16, metadata=self._raw_capture.metadata)
                if stk.sharpened_stack is not None:
                    export_image(out_folder / f"{stem}_P{pct_i}_sharp.tiff", stk.sharpened_stack, bit_depth=16, metadata=self._raw_capture.metadata)

        disp_mag = max(float(np.hypot(*sr)), float(np.hypot(*sb)))
        if disp_mag > 0.35:
            self._set_advisor(
                f"Stacked {stk.frames_used}f ({fwhm:.1f}px FWHM) • Color fringe detected — run RGB Align in Stage 4, then pick a Look Recipe.",
                "info",
            )
        else:
            self._set_advisor(
                f"Stacked {stk.frames_used}f ({fwhm:.1f}px FWHM) • Pick a Target Recipe or fine-tune Wavelets in Stage 3.",
                "ok",
            )
        self._status_job.setText(
            f"Stacked {stk.frames_used} frames • {len(stk.alignment_points)} APs • FWHM {fwhm:.1f}px • SNR {snr_db:.1f}dB"
        )
        if hasattr(self, "_tel_labels"):
            self._tel_labels["fwhm"].setText(f"{fwhm:.1f} px")
            self._tel_labels["snr"].setText(f"{snr_db:.1f} dB")
            self._tel_labels["stack"].setText(f"{stk.frames_used}f • {len(stk.alignment_points)} APs")

    # ------------------------------------------------------------------ Darkroom & Undo/Redo
    def _switch_stage(self, idx: int) -> None:
        self._stepper.setCurrentIndex(idx)
        self._inspector_stack.setCurrentIndex(idx)
        if hasattr(self, "_btn_ap_grid"):
            self._btn_ap_grid.setEnabled(idx < 2)
        if hasattr(self, "_stage_footer_stack"):
            self._stage_footer_stack.setCurrentIndex(idx)
        self._inspector_scroll = self._inspector_scrolls[idx]
        self._inspector_scroll.verticalScrollBar().setValue(0)
        self._viewport.set_show_detection(idx < 2)
        # Give Saturn/Jupiter +140 px extra canvas height during Stage 3/4 Darkroom editing (re-openable via Seeing pill)
        if hasattr(self, "_btn_qual_dock"):
            want_graph = idx < 2
            self._btn_qual_dock.setChecked(want_graph)
        if idx >= 2 and (self._stack_result is not None or self._active_capture is not None):
            self._show_darkroom_view(reset_fit=False)
        elif self._active_capture is not None:
            self._seek_frame(self._current_frame_idx)

    def _schedule_darkroom_update(self, *_args) -> None:
        if not self._darkroom_debounce.isActive():
            self._darkroom_debounce.start()

    def _gather_darkroom_settings(self) -> DarkroomSettings:
        scnr_modes = ["Off", "Green", "Magenta"]
        mask_modes = ["Off", "Target Only", "Midtones", "Highlights"]
        return DarkroomSettings(
            abe_enabled=self._chk_abe.isChecked(),
            abe_degree=int(self._seg_abe_deg.currentIndex()) + 1,
            abe_amount=float(self._sl_abe_amt.value()),
            abe_tolerance=float(self._sl_abe_tol.value()),
            rl_enabled=self._chk_rl.isChecked(),
            deconv_mode="wiener" if self._seg_deconv_mode.currentIndex() == 1 else "rl",
            rl_sigma=float(self._sl_rl_sigma.value()),
            rl_moffat_beta=float(self._sl_rl_beta.value()),
            rl_iterations=int(self._sl_rl_iter.value()),
            rl_deringing=float(self._sl_rl_dering.value()),
            rl_deringing_dark=float(self._sl_rl_dering_dark.value()),
            rl_wavelet_reg=float(self._sl_rl_wreg.value()),
            rl_tv_weight=float(self._sl_rl_tv.value()),
            wiener_nsr=float(self._sl_wiener_nsr.value()),
            pre_blur_sigma=float(self._sl_pre_blur.value()),
            usm_amount=float(self._sl_usm_amt.value()),
            usm_radius=float(self._sl_usm_rad.value()),
            usm_threshold=float(self._sl_usm_thresh.value()),
            mask_mode=mask_modes[max(0, min(3, self._seg_mask_mode.currentIndex()))],
            edge_trim_px=int(self._sl_edge_trim.value()),
            wavelets_enabled=self._chk_wav.isChecked(),
            wavelet_dyadic=self._seg_wav_scale.currentIndex() == 1,
            wavelet_linked=self._chk_linked.isChecked(),
            wavelet_zerogauss=self._seg_wav_kernel.currentIndex() == 2,
            wavelet_mode=["starlet", "edge_aware", "gaussian", "default"][max(0, min(3, self._seg_wav_kernel.currentIndex()))],
            wavelet_init_layer=int(self._sl_wav_init.value()),
            wavelet_step_inc=int(self._sl_wav_step.value()),
            wavelet_layers_enabled=[w.isLayerEnabled() for w in self._wav_sliders],
            wavelet_gains=[float(w.value()) for w in self._wav_sliders],
            wavelet_sharpen=[float(w.sharpen()) for w in self._wav_sliders],
            wavelet_denoise=[float(w.denoise()) for w in self._wav_sliders],
            chroma_denoise=float(self._sl_chroma_dn.value()),
            wavelet_deringing=float(self._sl_wav_dering.value()),
            wavelet_deringing_dark=float(self._sl_wav_dering_dark.value()),
            wavelet_blend=float(self._sl_wav_blend.value()) / 100.0,
            deblock_strength=float(self._sl_deblock.value()),
            global_denoise=float(self._sl_global_denoise.value()),
            global_gaussian=float(self._sl_global_gaussian.value()),
            hdrmt_enabled=self._chk_hdrmt.isChecked(),
            hdrmt_scales=int(self._sl_hdrmt_scales.value()),
            hdrmt_amount=float(self._sl_hdrmt_amt.value()),
            rgb_align_auto=self._chk_rgb_auto.isChecked(),
            rgb_shift_r=(float(self._sl_rx.value()), float(self._sl_ry.value())),
            rgb_shift_b=(float(self._sl_bx.value()), float(self._sl_by.value())),
            bg_neutralize=self._chk_bg_neut.isChecked(),
            auto_white_balance=self._chk_awb.isChecked(),
            scnr_mode=scnr_modes[max(0, min(2, self._seg_scnr.currentIndex()))],
            scnr_amount=float(self._sl_scnr_amt.value()),
            rgb_gains=(float(self._sl_gain_r.value()), float(self._sl_gain_g.value()), float(self._sl_gain_b.value())),
            channel_mix_rgb=(float(self._sl_mix_r.value()), float(self._sl_mix_g.value()), float(self._sl_mix_b.value())),
            channel_sat=(float(self._sl_csat_r.value()), float(self._sl_csat_g.value()), float(self._sl_csat_b.value())),
            hue_shift=float(self._sl_hue_shift.value()),
            sky_floor_clean=float(self._sl_sky_clean.value()),
            invert_negative=self._chk_invert_neg.isChecked(),
            ghs_stretch=float(self._sl_ghs_d.value()),
            ghs_local_intensity=float(self._sl_ghs_b.value()),
            ghs_symmetry=float(self._sl_ghs_sp.value()),
            ghs_highlight_protect=float(self._sl_ghs_hp.value()),
            mtf_midtones=float(self._sl_mtf.value()),
            bilateral_denoise=float(self._sl_bilateral.value()),
            local_contrast=float(self._sl_local_contrast.value()),
            lhe_radius=int(self._sl_lhe_radius.value()),
            lhe_contrast_limit=float(self._sl_lhe_limit.value()),
            exposure=float(self._sl_exposure.value()),
            brightness_offset=float(self._sl_brightness.value()),
            contrast=float(self._sl_contrast.value()),
            highlights=float(self._sl_highlights.value()),
            shadows=float(self._sl_shadows.value()),
            temperature=float(self._sl_temp.value()),
            tint=float(self._sl_tint.value()),
            vibrance=float(self._sl_vibrance.value()),
            black_point=float(self._sl_black.value()),
            gamma=float(self._sl_gamma.value()),
            white_point=float(self._sl_white.value()),
            saturation=float(self._sl_sat.value()),
            output_scale_pct=float(self._sl_out_scale.value()),
            resize_method=self._combo_resize_method.currentText(),
            rotate_steps=int(self._rot_steps),
            rotate_angle=float(self._sl_rot_angle.value()),
            flip_h=bool(self._flip_h),
            flip_v=bool(self._flip_v),
            output_crop_rect=self._output_crop_rect,
            optics_curvature=float(self._sl_optics_curv.value()),
            optics_vignette=float(self._sl_optics_vig.value()),
            tone_curve_points=self._tone_curve.points(),
        )

    def _apply_darkroom_settings_to_ui(self, s: DarkroomSettings) -> None:
        self._restoring_history = True
        try:
            self._chk_abe.setChecked(s.abe_enabled)
            self._seg_abe_deg.setCurrentIndex(max(0, min(2, int(s.abe_degree) - 1)))
            self._sl_abe_amt.setValue(s.abe_amount)
            self._sl_abe_tol.setValue(s.abe_tolerance)
            self._chk_rl.setChecked(s.rl_enabled)
            self._seg_deconv_mode.setCurrentIndex(1 if str(s.deconv_mode).lower() == "wiener" else 0)
            self._sl_pre_blur.setValue(s.pre_blur_sigma)
            self._sl_rl_sigma.setValue(s.rl_sigma)
            self._sl_rl_beta.setValue(s.rl_moffat_beta)
            self._sl_rl_iter.setValue(float(s.rl_iterations))
            self._sl_rl_dering.setValue(s.rl_deringing)
            self._sl_rl_dering_dark.setValue(s.rl_deringing_dark)
            self._sl_rl_wreg.setValue(s.rl_wavelet_reg)
            self._sl_rl_tv.setValue(float(getattr(s, "rl_tv_weight", 0.0)))
            self._sl_wiener_nsr.setValue(s.wiener_nsr)
            self._sl_usm_amt.setValue(s.usm_amount)
            self._sl_usm_rad.setValue(s.usm_radius)
            self._sl_usm_thresh.setValue(s.usm_threshold)
            mask_idx = {"Off": 0, "Target Only": 1, "Midtones": 2, "Highlights": 3}.get(s.mask_mode, 0)
            self._seg_mask_mode.setCurrentIndex(mask_idx)
            self._sl_edge_trim.setValue(float(s.edge_trim_px))
            self._chk_wav.setChecked(s.wavelets_enabled)
            self._seg_wav_scale.setCurrentIndex(1 if s.wavelet_dyadic else 0)
            w_mode = str(getattr(s, "wavelet_mode", "gaussian")).lower()
            if w_mode == "starlet":
                self._seg_wav_kernel.setCurrentIndex(0)
            elif w_mode == "edge_aware":
                self._seg_wav_kernel.setCurrentIndex(1)
            elif w_mode == "default" or not s.wavelet_zerogauss:
                self._seg_wav_kernel.setCurrentIndex(3)
            else:
                self._seg_wav_kernel.setCurrentIndex(2)
            self._chk_linked.setChecked(s.wavelet_linked)
            self._sl_wav_init.setValue(float(s.wavelet_init_layer))
            self._sl_wav_step.setValue(float(s.wavelet_step_inc))
            en_list = s.wavelet_layers_enabled or [True] * 6
            shp_list = s.wavelet_sharpen or [0.0] * 6
            dn_list = s.wavelet_denoise or [0.0] * 6
            for i, wcard in enumerate(self._wav_sliders):
                wcard.setLayerEnabled(en_list[i] if i < len(en_list) else True)
                wcard.setValue(s.wavelet_gains[i] if i < len(s.wavelet_gains) else 1.0)
                wcard.setSharpen(shp_list[i] if i < len(shp_list) else 0.0)
                wcard.setDenoise(dn_list[i] if i < len(dn_list) else 0.0)
            self._sync_wavelet_eq()
            self._sl_chroma_dn.setValue(s.chroma_denoise)
            self._sl_wav_dering.setValue(s.wavelet_deringing)
            self._sl_wav_dering_dark.setValue(s.wavelet_deringing_dark)
            self._sl_wav_blend.setValue(s.wavelet_blend * 100.0)
            self._sl_deblock.setValue(s.deblock_strength)
            self._sl_global_denoise.setValue(s.global_denoise)
            self._sl_global_gaussian.setValue(s.global_gaussian)
            self._chk_hdrmt.setChecked(s.hdrmt_enabled)
            self._sl_hdrmt_scales.setValue(float(s.hdrmt_scales))
            self._sl_hdrmt_amt.setValue(s.hdrmt_amount)
            self._chk_rgb_auto.setChecked(s.rgb_align_auto)
            self._sl_rx.setValue(s.rgb_shift_r[0])
            self._sl_ry.setValue(s.rgb_shift_r[1])
            self._sl_bx.setValue(s.rgb_shift_b[0])
            self._sl_by.setValue(s.rgb_shift_b[1])
            self._chk_bg_neut.setChecked(s.bg_neutralize)
            self._chk_awb.setChecked(s.auto_white_balance)
            scnr_idx = {"Off": 0, "Green": 1, "Magenta": 2}.get(s.scnr_mode, 0)
            self._seg_scnr.setCurrentIndex(scnr_idx)
            self._sl_scnr_amt.setValue(s.scnr_amount)
            self._sl_gain_r.setValue(s.rgb_gains[0])
            self._sl_gain_g.setValue(s.rgb_gains[1])
            self._sl_gain_b.setValue(s.rgb_gains[2])
            if hasattr(self, "_color_wheel"):
                self._color_wheel.set_gains(s.rgb_gains[0], s.rgb_gains[1], s.rgb_gains[2])
            self._sync_cw_readouts(s.rgb_gains[0], s.rgb_gains[1], s.rgb_gains[2])
            self._sl_mix_r.setValue(s.channel_mix_rgb[0])
            self._sl_mix_g.setValue(s.channel_mix_rgb[1])
            self._sl_mix_b.setValue(s.channel_mix_rgb[2])
            self._sl_csat_r.setValue(s.channel_sat[0])
            self._sl_csat_g.setValue(s.channel_sat[1])
            self._sl_csat_b.setValue(s.channel_sat[2])
            self._sl_hue_shift.setValue(s.hue_shift)
            self._sl_sky_clean.setValue(s.sky_floor_clean)
            self._chk_invert_neg.setChecked(s.invert_negative)
            self._sl_ghs_d.setValue(s.ghs_stretch)
            self._sl_ghs_b.setValue(s.ghs_local_intensity)
            self._sl_ghs_sp.setValue(s.ghs_symmetry)
            self._sl_ghs_hp.setValue(s.ghs_highlight_protect)
            self._sl_mtf.setValue(s.mtf_midtones)
            self._ghs_preview.set_params(s.ghs_stretch, s.ghs_local_intensity, s.ghs_symmetry, s.ghs_highlight_protect, s.mtf_midtones)
            self._sl_bilateral.setValue(s.bilateral_denoise)
            self._sl_local_contrast.setValue(s.local_contrast)
            self._sl_lhe_radius.setValue(float(s.lhe_radius))
            self._sl_lhe_limit.setValue(s.lhe_contrast_limit)
            self._sl_exposure.setValue(s.exposure)
            self._sl_brightness.setValue(s.brightness_offset)
            self._sl_contrast.setValue(s.contrast)
            self._sl_highlights.setValue(s.highlights)
            self._sl_shadows.setValue(s.shadows)
            self._sl_temp.setValue(s.temperature)
            self._sl_tint.setValue(s.tint)
            self._sl_vibrance.setValue(s.vibrance)
            self._sl_black.setValue(s.black_point)
            self._sl_gamma.setValue(s.gamma)
            self._sl_white.setValue(s.white_point)
            self._sync_levels_u8_from_sliders()
            self._sl_sat.setValue(s.saturation)
            self._sl_out_scale.setValue(s.output_scale_pct)
            r_idx = self._combo_resize_method.findText(s.resize_method)
            if r_idx >= 0:
                self._combo_resize_method.setCurrentIndex(r_idx)
            self._rot_steps = int(s.rotate_steps)
            self._sl_rot_angle.setValue(s.rotate_angle)
            self._flip_h = bool(s.flip_h)
            self._flip_v = bool(s.flip_v)
            self._btn_flip_h.setChecked(self._flip_h)
            self._btn_flip_v.setChecked(self._flip_v)
            self._output_crop_rect = s.output_crop_rect
            self._btn_dyn_crop_rst.setEnabled(self._output_crop_rect is not None)
            self._sl_optics_curv.setValue(s.optics_curvature)
            self._sl_optics_vig.setValue(s.optics_vignette)
            self._tone_curve.set_points(list(s.tone_curve_points))
        finally:
            self._restoring_history = False

    def _update_history_buttons(self) -> None:
        self._btn_undo.setEnabled(len(self._undo_stack) > 0)
        self._btn_redo.setEnabled(len(self._redo_stack) > 0)
        self._act_undo.setEnabled(len(self._undo_stack) > 0)
        self._act_redo.setEnabled(len(self._redo_stack) > 0)

    def undo_darkroom(self) -> None:
        if not self._undo_stack:
            return
        self._redo_stack.append(deepcopy(self._darkroom))
        prev = self._undo_stack.pop()
        self._apply_darkroom_settings_to_ui(prev)
        self._recompute_darkroom(record_history=False)
        self._update_history_buttons()
        self._status_job.setText("Undid edit")

    def redo_darkroom(self) -> None:
        if not self._redo_stack:
            return
        self._undo_stack.append(deepcopy(self._darkroom))
        nxt = self._redo_stack.pop()
        self._apply_darkroom_settings_to_ui(nxt)
        self._recompute_darkroom(record_history=False)
        self._update_history_buttons()
        self._status_job.setText("Redid edit")

    @staticmethod
    def _darkroom_stage3_key(base: np.ndarray, src_tag: tuple, s: DarkroomSettings) -> tuple:
        return (
            src_tag,
            int(s.rotate_steps) % 4,
            round(float(s.rotate_angle), 2),
            bool(s.flip_h),
            bool(s.flip_v),
            int(s.edge_trim_px),
            tuple(s.output_crop_rect) if s.output_crop_rect else None,
            round(float(s.optics_curvature), 4),
            round(float(s.optics_vignette), 4),
            bool(s.rgb_align_auto),
            (round(float(s.rgb_shift_r[0]), 4), round(float(s.rgb_shift_r[1]), 4)),
            (round(float(s.rgb_shift_b[0]), 4), round(float(s.rgb_shift_b[1]), 4)),
            bool(s.abe_enabled),
            int(s.abe_degree),
            round(float(s.abe_amount), 4),
            round(float(s.abe_tolerance), 4),
            round(float(s.pre_blur_sigma), 4),
            bool(s.rl_enabled),
            str(s.deconv_mode),
            round(float(s.rl_sigma), 4),
            round(float(s.rl_moffat_beta), 4),
            int(s.rl_iterations),
            round(float(s.rl_deringing), 4),
            round(float(s.rl_deringing_dark), 4),
            round(float(s.rl_wavelet_reg), 4),
            round(float(s.rl_tv_weight), 4),
            round(float(s.wiener_nsr), 4),
            round(float(s.usm_amount), 4),
            round(float(s.usm_radius), 4),
            round(float(s.usm_threshold), 4),
            str(s.mask_mode),
            bool(s.wavelets_enabled),
            bool(s.wavelet_dyadic),
            bool(s.wavelet_linked),
            bool(s.wavelet_zerogauss),
            str(s.wavelet_mode),
            int(s.wavelet_init_layer),
            int(s.wavelet_step_inc),
            tuple(bool(e) for e in s.wavelet_layers_enabled),
            tuple(round(float(g), 4) for g in s.wavelet_gains),
            tuple(round(float(x), 4) for x in s.wavelet_sharpen),
            tuple(round(float(d), 4) for d in s.wavelet_denoise),
            round(float(s.chroma_denoise), 4),
            round(float(s.wavelet_deringing), 4),
            round(float(s.wavelet_deringing_dark), 4),
            round(float(s.wavelet_blend), 4),
            round(float(s.deblock_strength), 4),
            round(float(s.global_denoise), 4),
            round(float(s.global_gaussian), 4),
            bool(s.hdrmt_enabled),
            int(s.hdrmt_scales),
            round(float(s.hdrmt_amount), 4),
        )

    def _darkroom_source_tag(self, base: np.ndarray) -> tuple:
        if self._stack_result is not None:
            return ("stack", id(self._stack_result), base.shape, int(base.ctypes.data))
        return ("frame", id(self._active_capture), self._current_frame_idx, base.shape, int(base.ctypes.data))

    def _run_darkroom_cached(self, base: np.ndarray, s: DarkroomSettings) -> np.ndarray:
        src_tag = self._darkroom_source_tag(base)
        key3 = self._darkroom_stage3_key(base, src_tag, s)
        if self._stage3_cache_img is None or self._stage3_cache_key != key3:
            self._stage3_cache_img = process_darkroom_stage3(base, s)
            self._stage3_cache_key = key3
        self._processed_source_key = src_tag
        return process_darkroom_stage4(self._stage3_cache_img, s)

    def _get_before_transformed(self, base: np.ndarray, src_tag: tuple, s: DarkroomSettings) -> np.ndarray:
        g_key = (
            src_tag,
            int(s.rotate_steps) % 4,
            round(float(s.rotate_angle), 2),
            bool(s.flip_h),
            bool(s.flip_v),
            int(s.edge_trim_px),
            tuple(s.output_crop_rect) if s.output_crop_rect else None,
            round(float(s.output_scale_pct), 1),
            str(s.resize_method),
        )
        if self._before_geom_cache_key == g_key and self._before_geom_cache_img is not None:
            return self._before_geom_cache_img

        before_img = apply_geometry(
            base,
            s.rotate_steps,
            s.flip_h,
            s.flip_v,
            s.rotate_angle,
        )
        trim = max(0, min(24, int(s.edge_trim_px)))
        if trim > 0 and before_img.shape[0] > trim * 2 + 16 and before_img.shape[1] > trim * 2 + 16:
            before_img = before_img[trim:-trim, trim:-trim]
        if s.output_crop_rect is not None:
            cx, cy, cw, ch = s.output_crop_rect
            h_b, w_b = before_img.shape[:2]
            x0 = max(0, min(w_b - 8, cx))
            y0 = max(0, min(h_b - 8, cy))
            x1 = max(x0 + 8, min(w_b, x0 + cw))
            y1 = max(y0 + 8, min(h_b, y0 + ch))
            before_img = before_img[y0:y1, x0:x1]
        if abs(float(s.output_scale_pct) - 100.0) >= 0.5:
            sc = float(np.clip(s.output_scale_pct, 25.0, 400.0)) / 100.0
            oh, ow = before_img.shape[:2]
            nw = max(16, int(round(ow * sc)))
            nh = max(16, int(round(oh * sc)))
            interp = {
                "bilinear": cv2.INTER_LINEAR,
                "bicubic": cv2.INTER_CUBIC,
                "area": cv2.INTER_AREA,
            }.get(str(s.resize_method).strip().lower(), cv2.INTER_LANCZOS4 if sc >= 1.0 else cv2.INTER_AREA)
            before_img = np.clip(cv2.resize(before_img, (nw, nh), interpolation=interp), 0.0, 1.0).astype(np.float32)
        self._before_geom_cache_key = g_key
        self._before_geom_cache_img = before_img
        return before_img

    def _record_darkroom_undo(self, new_settings: DarkroomSettings) -> None:
        if not self._restoring_history and new_settings != self._darkroom:
            self._undo_stack.append(deepcopy(self._darkroom))
            if len(self._undo_stack) > 40:
                self._undo_stack.pop(0)
            self._redo_stack.clear()
            self._update_history_buttons()

    def _start_async_darkroom(self) -> None:
        base = self._get_darkroom_source()
        if base is None:
            return
        new_settings = self._gather_darkroom_settings()
        src_tag = self._darkroom_source_tag(base)
        key3 = self._darkroom_stage3_key(base, src_tag, new_settings)

        # Fast synchronous Stage 4 path only when Stage 3 is already cached & image <= 640px
        cached_s3 = self._stage3_cache_img if (self._stage3_cache_img is not None and self._stage3_cache_key == key3) else None
        if cached_s3 is not None and max(base.shape[:2]) <= 640 and (self._darkroom_worker is None or not self._darkroom_worker.isRunning()):
            self._record_darkroom_undo(new_settings)
            self._darkroom = new_settings
            self._darkroom_gen_id += 1
            self._processed_source_key = src_tag
            self._processed_rgb = process_darkroom_stage4(cached_s3, new_settings)
            if self._stack_result is not None:
                self._stepper.setCompleted(2, True)
            if self._inspector_stack.currentIndex() >= 2 or self._stack_result is not None:
                self._show_darkroom_view(reset_fit=False)
            return

        if self._darkroom_worker is not None and self._darkroom_worker.isRunning():
            self._darkroom_pending = True
            return

        self._record_darkroom_undo(new_settings)
        self._darkroom = new_settings
        self._darkroom_pending = False
        self._darkroom_gen_id += 1
        gen_id = self._darkroom_gen_id
        self._darkroom_worker = _DarkroomWorker(gen_id, base, src_tag, key3, cached_s3, deepcopy(new_settings))
        self._darkroom_worker.finished_darkroom.connect(self._on_darkroom_worker_done)
        self._darkroom_worker.failed_darkroom.connect(self._on_darkroom_worker_failed)
        self._darkroom_worker.start()

    def _on_darkroom_worker_done(self, gen_id: int, key3: tuple, s3: np.ndarray, s4: np.ndarray, src_tag: tuple) -> None:
        if gen_id == self._darkroom_gen_id:
            self._stage3_cache_key = key3
            self._stage3_cache_img = s3
            self._processed_source_key = src_tag
            self._processed_rgb = s4
            if self._stack_result is not None:
                self._stepper.setCompleted(2, True)
            if self._inspector_stack.currentIndex() >= 2 or self._stack_result is not None:
                self._show_darkroom_view(reset_fit=False)
        if self._darkroom_pending:
            self._darkroom_pending = False
            QTimer.singleShot(0, self._start_async_darkroom)

    def _on_darkroom_worker_failed(self, _gen_id: int, err: str) -> None:
        self._status_job.setText(f"Preview error: {err}")

    def _recompute_darkroom(self, record_history: bool = True) -> None:
        base = self._get_darkroom_source()
        if base is None:
            return
        self._darkroom_pending = False
        self._darkroom_gen_id += 1
        if self._darkroom_worker is not None and self._darkroom_worker.isRunning():
            self._darkroom_worker.wait(500)
        new_settings = self._gather_darkroom_settings()
        if record_history:
            self._record_darkroom_undo(new_settings)

        self._darkroom = new_settings
        self._processed_rgb = self._run_darkroom_cached(base, self._darkroom)
        if self._stack_result is not None:
            self._stepper.setCompleted(2, True)
        if self._inspector_stack.currentIndex() >= 2 or self._stack_result is not None:
            self._show_darkroom_view(reset_fit=False)

    def _get_darkroom_source(self) -> Optional[np.ndarray]:
        if self._stack_result is not None:
            return self._stack_result.raw_stack
        if self._active_capture is not None:
            return self._active_capture.get_frame(self._current_frame_idx)
        return None

    def _show_darkroom_view(self, reset_fit: bool = False, override_before: Optional[np.ndarray] = None) -> None:
        base = self._get_darkroom_source()
        if base is None:
            return
        src_tag = self._darkroom_source_tag(base)
        if self._processed_rgb is None or self._processed_source_key != src_tag:
            self._darkroom = self._gather_darkroom_settings()
            self._processed_rgb = self._run_darkroom_cached(base, self._darkroom)

        cmp_active = self._btn_cmp_a.isChecked() and self._snapshot_a is not None and self._snapshot_a.shape == self._processed_rgb.shape
        if cmp_active:
            before_img = self._snapshot_a
            before_lbl = "Snapshot A"
        elif override_before is not None:
            before_img = override_before
            before_lbl = "Before • Raw"
        else:
            before_img = self._get_before_transformed(base, src_tag, self._darkroom)
            before_lbl = "Before • Raw"

        self._viewport.set_source_depth_label("32f Stack" if self._stack_result is not None else (f"{self._active_capture.metadata.bit_depth}-bit" if self._active_capture else "32f"))
        self._viewport.set_images(self._processed_rgb, before_img, before_label=before_lbl, reset_fit=reset_fit)
        if hasattr(self, "_rgb_pad_readouts"):
            self._rgb_pad_readouts["r"].setText(f"{self._sl_rx.value():+.2f}, {self._sl_ry.value():+.2f}")
            self._rgb_pad_readouts["b"].setText(f"{self._sl_bx.value():+.2f}, {self._sl_by.value():+.2f}")
        if hasattr(self, "_tel_labels") and self._target_id is not None:
            self._tel_labels["target"].setText(f"{self._target_id.target_name} ({self._target_id.confidence * 100:.0f}%)")
        self._viewport.set_overlays(
            aps=self._aps if self._inspector_stack.currentIndex() < 2 else [],
            detection=self._detection,
            target_id=self._target_id,
            anchor_box=self._anchor_box if self._inspector_stack.currentIndex() < 2 else None,
        )
        self._histogram.update_histogram(
            self._processed_rgb,
            before_img,
            black_point=self._sl_black.value(),
            white_point=self._sl_white.value(),
        )
        self._tone_curve.update_histogram(self._processed_rgb)
        if self._processed_rgb is not None:
            hi_clip = float(np.mean(np.max(self._processed_rgb[::3, ::3], axis=2) >= 0.995)) * 100.0
            if hi_clip > 0.35:
                self._set_advisor(
                    f"⚠ {hi_clip:.1f}% highlights clipped — reduce White Point or Layer 1–2 gain.",
                    "warn",
                )
            else:
                self._set_advisor("✓ Balanced highlight & detail range — adjust sliders or Export.", "ok")

    def _auto_stretch_histogram(self) -> None:
        img = self._get_darkroom_source()
        if img is None:
            return
        lum = to_luminance(img)
        max_ch = np.max(img, axis=2)
        bp = float(np.clip(np.percentile(lum, 1.5), 0.0, 0.25))
        bright = max_ch[max_ch > max(0.03, bp + 0.02)]
        hi = float(np.percentile(bright, 99.6)) if bright.size > 16 else float(np.percentile(max_ch, 99.9))
        wp = float(np.clip(hi, max(bp + 0.20, 0.60), 1.0))
        self._sl_black.setValue(bp)
        self._sl_white.setValue(wp)
        self._recompute_darkroom()
        self._status_job.setText(f"Auto levels: Black {bp:.3f}, White {wp:.3f}")

    def _auto_ghs_stretch(self) -> None:
        base = self._get_darkroom_source()
        if base is None:
            return
        src = self._stage3_cache_img if self._stage3_cache_img is not None else base
        bp, d_val, sp_val, hp_val = estimate_auto_ghs(src)
        self._sl_black.setValue(bp)
        self._sl_ghs_d.setValue(d_val)
        self._sl_ghs_b.setValue(2.5)
        self._sl_ghs_sp.setValue(sp_val)
        self._sl_ghs_hp.setValue(hp_val)
        self._recompute_darkroom()
        self._status_job.setText(f"Auto-GHS: D={d_val:.2f}, SP={sp_val:.2f}, HP={hp_val:.2f}")

    def _auto_prepare_stack(self) -> None:
        """One-click dispersion align + natural warm planetary white balance + dim-stack levels stretch."""
        base = self._get_darkroom_source()
        if base is None:
            return
        src_tag = self._darkroom_source_tag(base)
        src = self._get_before_transformed(base, src_tag, self._gather_darkroom_settings())
        sr, sb = measure_rgb_dispersion(src, roi_box=self._roi_box)
        self._chk_rgb_auto.setChecked(False)
        # measure_rgb_dispersion already returns the CORRECTION shift (+sr, +sb)!
        self._sl_rx.setValue(float(np.clip(sr[0], -12.0, 12.0)))
        self._sl_ry.setValue(float(np.clip(sr[1], -12.0, 12.0)))
        self._sl_bx.setValue(float(np.clip(sb[0], -12.0, 12.0)))
        self._sl_by.setValue(float(np.clip(sb[1], -12.0, 12.0)))
        self._rgb_measured_lbl.setText(f"R({sr[0]:+.2f},{sr[1]:+.2f}) B({sb[0]:+.2f},{sb[1]:+.2f})")

        gr, gg, gb = compute_rgb_balance(src)
        nr = float(0.65 * gr + 0.35)
        ng = float(0.65 * gg + 0.35)
        nb = float(0.65 * gb + 0.35)
        self._sl_gain_r.setValue(nr)
        self._sl_gain_g.setValue(ng)
        self._sl_gain_b.setValue(nb)
        if hasattr(self, "_color_wheel"):
            self._color_wheel.set_gains(nr, ng, nb)
        self._sync_cw_readouts(nr, ng, nb)

        fg_vals = src[src > 0.06]
        if fg_vals.size > 64:
            wp = float(np.clip(np.percentile(fg_vals, 99.8) * 1.24, 0.42, 1.0))
        else:
            wp = 1.0
        bp = float(np.clip(np.percentile(src, 3.0), 0.0, 0.06))
        self._sl_black.setValue(bp)
        self._sl_white.setValue(wp)
        self._sl_gamma.setValue(1.06 if wp < 0.85 else 1.0)
        self._sync_levels_u8_from_sliders()
        self._recompute_darkroom()
        self._status_job.setText(f"Auto Prepare done • R({sr[0]:+.1f},{sr[1]:+.1f}) B({sb[0]:+.1f},{sb[1]:+.1f}) • WP {wp:.2f}")

    def _sync_cw_readouts(self, rg: float, gg: float, bg: float) -> None:
        if hasattr(self, "_cw_readouts"):
            self._cw_readouts["R"].setText(f"{rg:.2f}")
            self._cw_readouts["G"].setText(f"{gg:.2f}")
            self._cw_readouts["B"].setText(f"{bg:.2f}")

    def _reset_mask(self) -> None:
        self._seg_mask_mode.setCurrentIndex(0)
        self._sl_edge_trim.setValue(0)
        self._recompute_darkroom()

    def _reset_usm(self) -> None:
        self._sl_usm_amt.setValue(0.0)
        self._sl_usm_rad.setValue(1.5)
        self._sl_usm_thresh.setValue(0.01)
        self._recompute_darkroom()

    def _reset_abe(self) -> None:
        self._chk_abe.setChecked(False)
        self._seg_abe_deg.setCurrentIndex(1)
        self._sl_abe_amt.setValue(0.85)
        self._sl_abe_tol.setValue(2.5)
        self._recompute_darkroom()

    def _reset_hdrmt(self) -> None:
        self._chk_hdrmt.setChecked(False)
        self._sl_hdrmt_scales.setValue(6.0)
        self._sl_hdrmt_amt.setValue(0.45)
        self._recompute_darkroom()

    def _reset_deconv(self) -> None:
        self._chk_rl.setChecked(False)
        self._seg_deconv_mode.setCurrentIndex(0)
        self._sl_pre_blur.setValue(0.0)
        self._sl_rl_sigma.setValue(1.35)
        self._sl_rl_beta.setValue(4.0)
        self._sl_rl_iter.setValue(12)
        self._sl_wiener_nsr.setValue(0.025)
        self._sl_rl_wreg.setValue(0.35)
        self._sl_rl_tv.setValue(0.0)
        self._sl_rl_dering.setValue(0.05)
        self._sl_rl_dering_dark.setValue(0.05)
        self._recompute_darkroom()

    def _estimate_auto_psf(self) -> None:
        base = self._get_darkroom_source()
        if base is None:
            return
        sig = estimate_seeing_psf_sigma(base)
        self._sl_rl_sigma.setValue(sig)
        self._chk_rl.setChecked(True)
        self._status_job.setText(f"Auto PSF estimated: σ={sig:.2f} px (FWHM ≈ {sig * 2.355:.2f} px)")
        self._recompute_darkroom()

    def _reset_wavelets(self) -> None:
        self._sl_wav_init.setValue(1.0)
        self._sl_wav_step.setValue(0.0)
        for wcard in self._wav_sliders:
            wcard.setLayerEnabled(True)
            wcard.setValue(1.0)
            wcard.setSharpen(0.0)
            wcard.setDenoise(0.0)
        self._sync_wavelet_eq()
        self._sl_chroma_dn.setValue(0.0)
        self._sl_wav_dering.setValue(0.0)
        self._sl_wav_dering_dark.setValue(0.0)
        self._sl_wav_blend.setValue(100.0)
        self._sl_deblock.setValue(0.0)
        self._sl_global_denoise.setValue(0.0)
        self._sl_global_gaussian.setValue(0.0)
        self._recompute_darkroom()

    def _reset_cleanup(self) -> None:
        self._sl_chroma_dn.setValue(0.0)
        self._sl_deblock.setValue(0.0)
        self._sl_global_denoise.setValue(0.0)
        self._sl_global_gaussian.setValue(0.0)
        self._recompute_darkroom()

    def _on_stack_cutoff_switched(self) -> None:
        if self._stack_result is None or not hasattr(self, "_primary_raw_stack"):
            return
        txt = self._combo_stack_cutoff.currentText()
        if txt.startswith("Sharpened Copy") and self._stack_result.sharpened_stack is not None:
            self._stack_result.raw_stack = self._stack_result.sharpened_stack
        elif txt.startswith("Cutoff "):
            pct = float(txt.replace("Cutoff ", "").rstrip("%"))
            if pct in self._stack_result.extra_stacks:
                self._stack_result.raw_stack = self._stack_result.extra_stacks[pct]
        else:
            self._stack_result.raw_stack = self._primary_raw_stack
        self._stage3_cache_key = None
        self._stage3_cache_img = None
        self._processed_source_key = None
        self._recompute_darkroom(record_history=False)

    def _save_wavelet_scheme_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Detail Layer Scheme", "detail_scheme.helios-scheme.json", "Detail Scheme (*.json)"
        )
        if not path:
            return
        data = wavelet_scheme_to_dict(self._gather_darkroom_settings())
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        self._status_job.setText(f"Saved scheme {Path(path).name}")

    def _load_wavelet_scheme_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Detail Layer Scheme", "", "Detail Scheme (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            updated = apply_wavelet_scheme_dict(self._gather_darkroom_settings(), data)
            self._apply_darkroom_settings_to_ui(updated)
            self._recompute_darkroom()
            self._status_job.setText(f"Loaded scheme {Path(path).name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Scheme Load Failed", str(exc))

    def _apply_auto_rgb_balance(self) -> None:
        src = self._stage3_cache_img if self._stage3_cache_img is not None else self._get_darkroom_source()
        if src is None:
            return
        gr, gg, gb = compute_rgb_balance(src)
        self._sl_gain_r.setValue(gr)
        self._sl_gain_g.setValue(gg)
        self._sl_gain_b.setValue(gb)
        if hasattr(self, "_color_wheel"):
            self._color_wheel.set_gains(gr, gg, gb)
        self._sync_cw_readouts(gr, gg, gb)
        self._recompute_darkroom()
        self._status_job.setText(f"Auto Balanced RGB: R={gr:.2f}  G={gg:.2f}  B={gb:.2f}")

    def _reset_rgb_gains(self) -> None:
        self._sl_gain_r.setValue(1.0)
        self._sl_gain_g.setValue(1.0)
        self._sl_gain_b.setValue(1.0)
        if hasattr(self, "_color_wheel"):
            self._color_wheel.set_gains(1.0, 1.0, 1.0)
        self._sync_cw_readouts(1.0, 1.0, 1.0)
        self._recompute_darkroom()

    def _nudge_rgb_unit(self, channel: str, ux: float, uy: float) -> None:
        step_map = {0: 0.10, 1: 0.25, 2: 0.50, 3: 1.00}
        step = step_map.get(self._seg_rgb_step.currentIndex(), 0.25) if hasattr(self, "_seg_rgb_step") else 0.25
        self._nudge_rgb(channel, ux * step, uy * step)

    def _nudge_rgb(self, channel: str, dx: float, dy: float) -> None:
        if channel == "r":
            if dx == 0.0 and dy == 0.0:
                self._sl_rx.setValue(0.0)
                self._sl_ry.setValue(0.0)
            else:
                self._sl_rx.setValue(self._sl_rx.value() + dx)
                self._sl_ry.setValue(self._sl_ry.value() + dy)
        else:
            if dx == 0.0 and dy == 0.0:
                self._sl_bx.setValue(0.0)
                self._sl_by.setValue(0.0)
            else:
                self._sl_bx.setValue(self._sl_bx.value() + dx)
                self._sl_by.setValue(self._sl_by.value() + dy)
        self._recompute_darkroom()

    def _apply_auto_rgb_to_sliders(self) -> None:
        base = self._get_darkroom_source()
        if base is None:
            return
        src_tag = self._darkroom_source_tag(base)
        oriented = self._get_before_transformed(base, src_tag, self._gather_darkroom_settings())
        sr, sb = measure_rgb_dispersion(oriented, roi_box=self._roi_box)
        self._rgb_measured_lbl.setText(f"R({sr[0]:+.2f},{sr[1]:+.2f}) B({sb[0]:+.2f},{sb[1]:+.2f})")
        self._chk_rgb_auto.setChecked(False)
        self._sl_rx.setValue(sr[0])
        self._sl_ry.setValue(sr[1])
        self._sl_bx.setValue(sb[0])
        self._sl_by.setValue(sb[1])
        self._recompute_darkroom()
        self._status_job.setText(f"Aligned RGB: R({sr[0]:+.2f}, {sr[1]:+.2f}) B({sb[0]:+.2f}, {sb[1]:+.2f})")

    def _reset_rgb_align(self) -> None:
        self._chk_rgb_auto.setChecked(False)
        for sl in (self._sl_rx, self._sl_ry, self._sl_bx, self._sl_by):
            sl.setValue(0.0)
        self._recompute_darkroom()

    def _reset_tone(self) -> None:
        self._sl_ghs_d.setValue(0.0)
        self._sl_ghs_b.setValue(2.0)
        self._sl_ghs_sp.setValue(0.25)
        self._sl_ghs_hp.setValue(0.85)
        self._sl_mtf.setValue(0.50)
        self._sl_exposure.setValue(0.0)
        self._sl_brightness.setValue(0.0)
        self._sl_contrast.setValue(0.0)
        self._sl_highlights.setValue(0.0)
        self._sl_shadows.setValue(0.0)
        self._sl_black.setValue(0.0)
        self._sl_gamma.setValue(1.0)
        self._sl_white.setValue(1.0)
        self._recompute_darkroom()

    def _reset_color_mixing(self) -> None:
        for sl in (
            self._sl_mix_r,
            self._sl_mix_g,
            self._sl_mix_b,
            self._sl_csat_r,
            self._sl_csat_g,
            self._sl_csat_b,
        ):
            sl.setValue(1.0)
        self._recompute_darkroom()

    def _reset_color(self) -> None:
        self._chk_bg_neut.setChecked(False)
        self._chk_awb.setChecked(False)
        self._seg_scnr.setCurrentIndex(0)
        self._sl_scnr_amt.setValue(0.65)
        self._sl_gain_r.setValue(1.0)
        self._sl_gain_g.setValue(1.0)
        self._sl_gain_b.setValue(1.0)
        self._sl_hue_shift.setValue(0.0)
        self._sl_sky_clean.setValue(0.0)
        self._chk_invert_neg.setChecked(False)
        self._sl_temp.setValue(0.0)
        self._sl_tint.setValue(0.0)
        self._sl_vibrance.setValue(0.0)
        self._sl_sat.setValue(1.0)
        self._recompute_darkroom()

    def _apply_output_dynamic_crop(self) -> None:
        if self._roi_box is None:
            QMessageBox.information(self, "DynamicCrop", "Draw a rectangle with the ROI Crop tool on the image first.")
            return
        self._output_crop_rect = tuple(int(v) for v in self._roi_box)  # type: ignore[assignment]
        self._btn_dyn_crop_rst.setEnabled(True)
        self._viewport.clear_interactive_overlays()
        self._recompute_darkroom()
        if self._processed_rgb is not None:
            self._status_job.setText(
                f"DynamicCrop applied ({self._processed_rgb.shape[1]}×{self._processed_rgb.shape[0]} px)"
            )

    def _reset_output_dynamic_crop(self) -> None:
        self._output_crop_rect = None
        self._btn_dyn_crop_rst.setEnabled(False)
        self._recompute_darkroom()
        self._status_job.setText("Reset DynamicCrop framing")

    def _reset_lhe_curve(self) -> None:
        self._tone_curve.set_points(list(DEFAULT_CURVE_POINTS))
        self._sl_local_contrast.setValue(0.0)
        self._sl_lhe_radius.setValue(48)
        self._sl_lhe_limit.setValue(2.2)
        self._sl_bilateral.setValue(0.0)
        self._sl_optics_curv.setValue(0.0)
        self._sl_optics_vig.setValue(0.0)
        self._sl_rot_angle.setValue(0.0)
        self._sl_out_scale.setValue(100.0)
        self._combo_resize_method.setCurrentIndex(0)
        self._recompute_darkroom()

    def _auto_level_rotation(self) -> None:
        base = self._get_darkroom_source()
        if base is None:
            return
        det = self._detection if self._detection is not None else detect_target(base)
        if not np.any(det.mask):
            return
        luma = to_luminance(base)
        ang = 0.0
        if det.ellipse is not None and (max(det.ellipse[1]) / max(1.0, min(det.ellipse[1]))) > 1.25:
            _, (ew, eh), eang = det.ellipse
            ang = eang - 90.0 if ew < eh else eang
        else:
            resid, _ = _subtract_radial_limb(np.maximum(0.0, luma - det.bg_median), det.mask, det.center_x, det.center_y)
            _, ang, _ = _banding_anisotropy(resid, det.mask, det.center_x, det.center_y)
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        self._sl_rot_angle.setValue(-float(ang))
        self._recompute_darkroom()
        self._status_job.setText(f"Auto-leveled planetary disk/rings ({-ang:+.1f}°)")

    def _rotate_output(self, delta: int) -> None:
        self._rot_steps = (self._rot_steps + delta) % 4
        self._recompute_darkroom()

    def _toggle_flip_h(self, on: bool) -> None:
        self._flip_h = on
        self._recompute_darkroom()

    def _toggle_flip_v(self, on: bool) -> None:
        self._flip_v = on
        self._recompute_darkroom()

    def _reset_all_darkroom(self) -> None:
        self._apply_darkroom_settings_to_ui(DarkroomSettings())
        self._recompute_darkroom()

    def _save_snapshot_a(self) -> None:
        img = self._processed_rgb if self._processed_rgb is not None else self._get_darkroom_source()
        if img is None:
            return
        self._snapshot_a = img.copy()
        self._btn_cmp_a.setEnabled(True)
        self._status_job.setText("Saved Snapshot A for A/B compare")

    def _on_compare_a_toggled(self, active: bool) -> None:
        if active:
            self._btn_split.setChecked(True)
        if self._inspector_stack.currentIndex() >= 2 or self._stack_result is not None:
            self._show_darkroom_view(reset_fit=False)

    # ------------------------------------------------------------------ Callbacks & Export
    def _clear_overlays(self) -> None:
        self._roi_box = None
        self._btn_crop_roi.setEnabled(False)
        self._viewport.clear_interactive_overlays()
        self._status_job.setText("Cleared ruler & ROI overlays")

    def _on_split_toggled(self, enabled: bool) -> None:
        if enabled and hasattr(self, "_btn_hud_2up") and self._btn_hud_2up.isChecked():
            self._btn_hud_2up.blockSignals(True)
            self._btn_hud_2up.setChecked(False)
            self._btn_hud_2up.blockSignals(False)
        self._viewport.set_split_enabled(enabled)
        if enabled and self._stack_result is None and self._active_capture is not None:
            self._recompute_darkroom(record_history=False)

    def _on_2up_toggled(self, enabled: bool) -> None:
        if enabled and self._btn_split.isChecked():
            self._btn_split.blockSignals(True)
            self._btn_split.setChecked(False)
            self._btn_split.blockSignals(False)
        self._viewport.set_side_by_side(enabled)
        if enabled and self._stack_result is None and self._active_capture is not None:
            self._recompute_darkroom(record_history=False)

    def _toggle_flash_before(self) -> None:
        self._flash_before_on = not self._flash_before_on
        self._viewport.set_flash_before(self._flash_before_on)
        self._status_job.setText("Showing Raw Before (press \\ to return)" if self._flash_before_on else "Showing Processed After")

    def _sync_wavelet_eq(self) -> None:
        if self._syncing_wav_eq or not hasattr(self, "_wav_eq"):
            return
        self._wav_eq.set_state(
            gains=[float(w.value()) for w in self._wav_sliders],
            sharpen=[float(w.sharpen()) for w in self._wav_sliders],
            denoise=[float(w.denoise()) for w in self._wav_sliders],
            enabled=[w.isLayerEnabled() for w in self._wav_sliders],
        )

    def _on_wav_eq_band_changed(self, idx: int, val: float) -> None:
        if 0 <= idx < len(self._wav_sliders):
            self._syncing_wav_eq = True
            try:
                self._wav_sliders[idx].setValue(val)
                if hasattr(self, "_wav_eq"):
                    self._wav_eq._gains[idx] = float(val)
                    self._wav_eq.update()
            finally:
                self._syncing_wav_eq = False
            self._schedule_darkroom_update()

    def _on_wav_card_changed(self) -> None:
        self._sync_wavelet_eq()
        self._schedule_darkroom_update()

    def _on_color_wheel_changed(self, rg: float, gg: float, bg: float) -> None:
        self._syncing_color_wheel = True
        try:
            self._sl_gain_r.setValue(rg)
            self._sl_gain_g.setValue(gg)
            self._sl_gain_b.setValue(bg)
            if hasattr(self, "_color_wheel") and not self._color_wheel._dragging:
                self._color_wheel.set_gains(rg, gg, bg)
            self._sync_cw_readouts(rg, gg, bg)
        finally:
            self._syncing_color_wheel = False
        self._schedule_darkroom_update()

    def _on_rgb_gain_slider_changed(self) -> None:
        rg = float(self._sl_gain_r.value())
        gg = float(self._sl_gain_g.value())
        bg = float(self._sl_gain_b.value())
        if not self._syncing_color_wheel and hasattr(self, "_color_wheel"):
            self._color_wheel.set_gains(rg, gg, bg)
        self._sync_cw_readouts(rg, gg, bg)
        self._schedule_darkroom_update()

    def _on_graph_cutoff_changed(self, pct: float) -> None:
        self._sl_keep_pct.setValue(pct)
        self._quality_graph.set_cutoff(pct)

    def _on_slider_cutoff_changed(self, pct: float) -> None:
        self._quality_graph.set_cutoff(pct)

    def _on_histogram_levels_changed(self, bp: float, wp: float) -> None:
        self._sl_black.setValue(bp)
        self._sl_white.setValue(wp)
        self._schedule_darkroom_update()

    def _on_anchor_drawn(self, box: tuple[int, int, int, int]) -> None:
        self._anchor_box = box
        self._seg_stab_mode.setCurrentIndex(2)
        self._combo_center_method.setCurrentText(CenterMethod.SURFACE_FFT.value)
        self._status_job.setText(f"Anchor [01] set: {box[2]}×{box[3]} px")

    def _on_roi_drawn(self, box: tuple[int, int, int, int]) -> None:
        self._roi_box = box
        self._btn_crop_roi.setEnabled(True)
        self._status_job.setText(f"ROI ready: {box[2]}×{box[3]} px (click 'Crop ROI' to apply)")

    def _on_cursor_moved(self, x: int, y: int, r: float, g: float, b: float) -> None:
        self._status_cursor.setText(f"X: {x:4d}  Y: {y:4d}  |  R: {r:.3f}  G: {g:.3f}  B: {b:.3f}")
        if hasattr(self, "_status_swatch"):
            ri, gi, bi = int(round(max(0.0, min(1.0, r)) * 255)), int(round(max(0.0, min(1.0, g)) * 255)), int(round(max(0.0, min(1.0, b)) * 255))
            self._status_swatch.setStyleSheet(
                f"background-color: rgb({ri}, {gi}, {bi}); border: 1px solid {PALETTE['border_strong']}; border-radius: 2px;"
            )

    def _on_zoom_changed(self, z: float) -> None:
        self._status_zoom.setText(f"Zoom: {z * 100:.0f}%")

    def _jump_inspector_section(self, stage_idx: int, section: QWidget) -> None:
        if stage_idx < len(self._inspector_scrolls):
            sc = self._inspector_scrolls[stage_idx]
            section.setVisible(True)
            sc.verticalScrollBar().setValue(max(0, section.y() - 4))

    def _scale_wavelets(self, factor: float) -> None:
        for w in self._wav_sliders:
            if w.isLayerEnabled():
                cur = w.value()
                if cur > 1.01:
                    new_v = 1.0 + (cur - 1.0) * factor
                    w.setValue(max(1.0, min(100.0, new_v)))
                elif factor > 1.0:
                    w.setValue(min(100.0, 1.0 + 4.0 * (factor - 1.0)))
        self._sync_wavelet_eq()
        self._recompute_darkroom()

    def _set_wavelet_quick(self, gains: list[float]) -> None:
        for i, w in enumerate(self._wav_sliders):
            w.setLayerEnabled(True)
            w.setValue(gains[i] if i < len(gains) else 1.0)
        self._sync_wavelet_eq()
        self._recompute_darkroom()

    def _open_lrgb_dialog(self) -> None:
        if not self._captures:
            QMessageBox.information(
                self,
                "LRGB / Filter Channel Combiner",
                "Load at least 2 monochrome or color filter stacks into the left CAPTURES queue first\n"
                "(e.g. Red, Green/SynG, Blue, and optional Luminance / IR685 / CH4).",
            )
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("LRGB / Filter Channel Combiner")
        dlg.setMinimumWidth(380)
        form = QFormLayout(dlg)
        names = [nm for nm, _ in self._captures]
        cb_r = QComboBox(); cb_r.addItems(names)
        cb_g = QComboBox(); cb_g.addItems(["(None / Synthetic G)"] + names)
        cb_b = QComboBox(); cb_b.addItems(["(None)"] + names)
        cb_l = QComboBox(); cb_l.addItems(["(None)"] + names)
        if len(names) >= 2:
            cb_g.setCurrentIndex(2)
        if len(names) >= 3:
            cb_b.setCurrentIndex(3)
        if len(names) >= 4:
            cb_l.setCurrentIndex(4)
        chk_align = ToggleSwitch("Auto-Align Channels (NCC Sub-pixel)", checked=True)
        chk_syng = ToggleSwitch("Synthesize Green = 0.5*(R+B) (IR-SynG-B)", checked=(len(names) == 2))
        sl_lmix = DarkroomSlider("L / IR Luminance Mix", 0.0, 1.0, 0.85, step=0.05, decimals=2)

        form.addRow("Red / IR:", cb_r)
        form.addRow("Green:", cb_g)
        form.addRow("Blue:", cb_b)
        form.addRow("L / IR / CH4:", cb_l)
        form.addRow(chk_align)
        form.addRow(chk_syng)
        form.addRow(sl_lmix)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        r_img = self._captures[cb_r.currentIndex()][1].get_frame(0)
        g_img = None if cb_g.currentIndex() == 0 else self._captures[cb_g.currentIndex() - 1][1].get_frame(0)
        b_img = None if cb_b.currentIndex() == 0 else self._captures[cb_b.currentIndex() - 1][1].get_frame(0)
        l_img = None if cb_l.currentIndex() == 0 else self._captures[cb_l.currentIndex() - 1][1].get_frame(0)
        comp, shifts = compose_lrgb(
            r_img, green=g_img, blue=b_img, luminance=l_img,
            synth_green=chk_syng.isChecked(), auto_align=chk_align.isChecked(), l_mix=float(sl_lmix.value()),
        )
        self._primary_raw_stack = comp
        self._stack_result = StackResult(raw_stack=comp, reference_frame=comp, frames_used=len(shifts) or 1)
        self._processed_rgb = None
        self._processed_source_key = None
        self._stage3_cache_key = None
        self._stage3_cache_img = None
        self._switch_stage(2)
        self._show_darkroom_view(reset_fit=True)
        sh_txt = " ".join(f"{k}:({v[0]:+.2f},{v[1]:+.2f})" for k, v in shifts.items())
        self._status_job.setText(f"Composed LRGB master  {sh_txt}")

    def _show_migration_guide(self) -> None:
        QMessageBox.information(
            self,
            "Helios Processing Reference",
            "Stage 1 — Pre-Process & Calibrate:\n"
            "  • Dark / Bias / Flat calibration, Bayer color interpolation, Mono conversion\n"
            "  • Auto-Frame & Crop, target threshold testing, clip concatenation, AVI/SER export\n\n"
            "Stage 2 — Quality & Multi-Zone Stack:\n"
            "  • Four sharpness estimators, seeing curve cutoff, adaptive multi-scale APs\n"
            "  • Winsorized sigma clipping, No Drizzle (Off) / 1.5×–3.0× Drizzle, batch cutoffs & banding filter\n\n"
            "Stage 3 — Detail & Cleanup:\n"
            "  • Auto Prepare (dispersion align + balance + levels), 6-band Multi-Octave Wavelets\n"
            "  • PSF Deconvolution (RL Moffat / Wiener FFT), Unsharp Mask, Noise & De-Block Cleanup\n"
            "  • Detail Mask, Background Model (2D polynomial), Highlight Compression\n\n"
            "Stage 4 — Color, Tone & Geometry:\n"
            "  • Sub-pixel RGB Align, luminance-neutral Color Wheel, Color Cast Filter (SCNR)\n"
            "  • Hyperbolic Stretch (GHS), Midtones (MTF), Local Contrast, PCHIP Curve & Resize",
        )

    def _show_help_dialog(self) -> None:
        QMessageBox.information(
            self,
            "Helios — Shortcuts & Calibration",
            "• Drag & drop .SER / .AVI / .FITS / .TIFF or .helios.json projects onto the window.\n"
            "• Click any slider numeric value to type an exact number (Shift = 0.15× precision).\n"
            "• Switch between Std (compact) and Pro (full suite) controls in the top bar.\n"
            "• Calibration: Multi-file Dark, Bias, and Flat frames supported in Stage 1 & Calibration menu.\n\n"
            "Shortcuts:\n"
            "  Space: Play/Pause   S: Split View   L: 3.5× Loupe   \\: Flash Before\n"
            "  G: AP Grid   F: Fit Viewport   1: Zoom 100%   ⌘Z / ⌘⇧Z: Undo/Redo\n"
            "  ⌘S: Save Project   ⌘1–4: Switch Stages   ⌘E: Export 16-bit Master",
        )

    def _export_dialog(self) -> None:
        if self._darkroom_debounce.isActive():
            self._darkroom_debounce.stop()
            self._recompute_darkroom(record_history=False)
        img = self._processed_rgb if self._processed_rgb is not None else self._get_darkroom_source()
        if img is None:
            QMessageBox.information(self, "Nothing to Export", "Load or stack a capture first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export 16-bit Master Image",
            "helios_master.tiff",
            "16-bit TIFF (*.tiff *.tif);;16-bit PNG (*.png);;JPEG Q96 (*.jpg *.jpeg);;FITS (*.fits)",
        )
        if not path:
            return
        try:
            meta = self._active_capture.metadata if self._active_capture is not None else None
            out = export_image(path, img, bit_depth=16, metadata=meta)
            self._stepper.setCompleted(3, True)
            self._status_job.setText(f"Exported {Path(out).name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export Failed", str(exc))

    def closeEvent(self, event: QCloseEvent) -> None:
        self._play_timer.stop()
        self._darkroom_debounce.stop()
        if self._darkroom_worker is not None and self._darkroom_worker.isRunning():
            self._darkroom_worker.wait(1000)
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(1500)
        super().closeEvent(event)
