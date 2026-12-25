"""Offscreen PySide6 UI integration and screenshot smoke test."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from helios.io.synthetic import generate_synthetic_calibration_frames, generate_synthetic_capture
from helios.ui.main_window import HeliosMainWindow


def test_mainwindow_offscreen_render_and_stages(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = HeliosMainWindow()
    win.show()
    app.processEvents()

    # App must start clean in Std mode with empty-state drop card & no prebuilt look recipes
    assert win._active_capture is None
    assert len(win._captures) == 0
    assert win._cap_stack.currentIndex() == 0
    assert not win._pro_mode
    assert win._seg_ux_mode.currentIndex() == 0
    assert all(sec.isHidden() for sec in win._pro_sections)
    assert not hasattr(win, "_btn_auto_magic")
    assert not hasattr(win, "_recipe_grid")
    assert not hasattr(win, "_apply_look_preset")

    seq, _ = generate_synthetic_capture("jupiter", frame_count=20, size=448, seed=7)
    win._add_capture_item(seq)
    assert win._cap_stack.currentIndex() == 1
    win._capture_list.setCurrentRow(0)
    app.processEvents()

    assert win._active_capture is not None
    # Auto-analysis is OFF by default so loading clips is instant
    assert win._target_id is None
    assert win._quality_report is None
    assert not win._chk_auto_quality.isChecked()

    # Explicitly run target identification
    win._run_target_identification()
    assert win._target_id is not None
    assert win._target_id.target_name == "Jupiter"

    # Verify native menu bar structure
    menu_titles = [act.text().replace("&", "") for act in win.menuBar().actions()]
    assert menu_titles == ["File", "Edit", "Calibration", "Process", "View", "Help"]

    # Explicitly run frame quality analysis and verify report populates
    win._run_analyze_quality(auto_silent=False)
    for _ in range(30):
        app.processEvents()
        if win._quality_report is not None:
            break
        if win._worker is not None and win._worker.isRunning():
            win._worker.wait(500)
    assert win._quality_report is not None
    assert len(win._quality_report.raw_scores) == 20
    assert "Best frame #" in win._advisor_lbl.text()

    # Exercise calibration studio (Bias / Dark / Flat)
    bias_s, dark_s, flat_s = generate_synthetic_calibration_frames(size=448, count=8)
    win._ingest_calibration_sequence("bias", bias_s)
    win._ingest_calibration_sequence("dark", dark_s)
    win._ingest_calibration_sequence("flat", flat_s)
    app.processEvents()
    assert win._calibration.has_any
    assert win._calibration.bias_count == 8
    assert win._calibration.dark_count == 8
    assert win._calibration.flat_count == 8

    # Switch through all 4 inspector stages & test Auto Prepare + neutral wavelets + undo/redo
    for stage_idx in range(4):
        win._switch_stage(stage_idx)
        app.processEvents()

    assert win._wav_sliders[0].value() == pytest.approx(1.0, abs=1e-4)
    win._auto_prepare_stack()
    assert win._processed_rgb is not None
    win._wav_sliders[1].setValue(24.0)
    win._auto_stretch_histogram()
    assert len(win._undo_stack) >= 1
    win.undo_darkroom()
    assert len(win._redo_stack) >= 1
    win.redo_darkroom()
    assert win._btn_undo.isEnabled()

    # Exercise manual AP add/remove on Saturn rings workflow
    pre_aps = len(win._aps)
    win._on_manual_ap_added(210, 210)
    assert win._custom_ap_mode and len(win._aps) == pre_aps + 1
    win._on_manual_ap_removed(210, 210)
    assert len(win._aps) == pre_aps
    win._reset_to_auto_ap_grid()
    assert not win._custom_ap_mode

    win._save_snapshot_a()
    assert win._snapshot_a is not None
    assert win._btn_cmp_a.isEnabled()

    # Exercise ROI crop flow, uncrop, & clear overlays
    win._on_roi_drawn((80, 80, 256, 256))
    win._apply_roi_crop()
    app.processEvents()
    assert win._roi_box == (80, 80, 256, 256)
    win._reset_roi_crop()
    app.processEvents()
    assert win._roi_box is None and win._active_capture.metadata.width == 448

    # Exercise mirror split-view parity + curved mirror optics controls
    win._btn_split.setChecked(True)
    win._btn_flip_h.setChecked(True)
    win._sl_optics_curv.setValue(0.08)
    win._sl_optics_vig.setValue(0.35)
    win._recompute_darkroom()
    assert win._processed_rgb is not None
    assert win._viewport._before_arr is not None
    assert win._viewport._before_arr.shape == win._processed_rgb.shape

    # Exercise RGB Align Auto -> Sliders population, directional nudge, RGB Auto Balance & tone sliders
    win._apply_auto_rgb_to_sliders()
    assert not win._chk_rgb_auto.isChecked()
    win._apply_auto_rgb_balance()
    assert win._sl_gain_r.value() != pytest.approx(1.0, abs=1e-4) or win._sl_gain_b.value() != pytest.approx(1.0, abs=1e-4)
    win._sl_wav_init._btn_up.click()
    assert win._sl_wav_init.value() == pytest.approx(2.0, abs=1e-4)
    shp_before = win._wav_sliders[0].sharpen()
    win._wav_sliders[0]._shp._btn_up.click()
    assert win._wav_sliders[0].sharpen() == pytest.approx(shp_before + 0.05, abs=1e-4)
    win._wav_sliders[0]._chk.click()
    assert not win._wav_sliders[0].isLayerEnabled()
    win._wav_sliders[0]._chk.click()
    assert win._wav_sliders[0].isLayerEnabled()
    prev_rx = win._sl_rx.value()
    win._nudge_rgb("r", 0.25, -0.25)
    assert win._sl_rx.value() == pytest.approx(prev_rx + 0.25, abs=1e-4)
    win._sl_exposure.setValue(0.25)
    win._sl_vibrance.setValue(0.30)
    # Exercise PixInsight ABE, HDRMT, SCNR, and Auto-GHS controls
    win._chk_abe.setChecked(True)
    win._chk_hdrmt.setChecked(True)
    win._seg_scnr.setCurrentIndex(1)
    win._auto_ghs_stretch()
    assert win._sl_ghs_d.value() > 0.0
    win._combo_target_override.setCurrentText("Saturn")
    assert win._target_id.target_name == "Saturn"
    win._combo_target_override.setCurrentIndex(0)
    assert win._target_id.target_name == "Jupiter"

    # Exercise AstroSurface / RegiStax / PixInsight Stage 2-4 controls + DynamicCrop + Auto-Level
    win._sl_max_frames.setValue(12)
    win._seg_deconv_mode.setCurrentIndex(1)  # Wiener FFT
    win._sl_pre_blur.setValue(0.35)
    win._sl_edge_trim.setValue(4)
    win._wav_sliders[3].setDenoise(0.25)
    win._sl_usm_amt.setValue(0.6)
    win._seg_mask_mode.setCurrentIndex(1)  # Target
    win._sl_gain_r.setValue(1.10)
    win._sl_hue_shift.setValue(6.0)
    win._sl_sky_clean.setValue(0.02)
    win._chk_invert_neg.setChecked(True)
    win._on_roi_drawn((40, 40, 200, 200))
    win._apply_output_dynamic_crop()
    assert win._processed_rgb is not None and win._processed_rgb.shape[:2] == (200, 200)
    win._reset_output_dynamic_crop()
    assert win._processed_rgb.shape[:2] == (448 - 8, 448 - 8)
    win._sl_edge_trim.setValue(0)
    win._chk_invert_neg.setChecked(False)
    win._auto_level_rotation()

    # Exercise Project Save/Load (.helios.json)
    import json
    from helios.engine.postprocess import settings_to_dict

    proj_file = Path(tmp_path) / "test.helios.json"
    proj_file.write_text(json.dumps({"version": 2, "darkroom": settings_to_dict(win._gather_darkroom_settings())}), encoding="utf-8")
    win._load_project_from_path(proj_file)

    # Verify right inspector fits horizontally with no horizontal scroll & per-stage independent scrolling
    for s_idx in range(4):
        win._switch_stage(s_idx)
        app.processEvents()
        sc = win._inspector_scrolls[s_idx]
        assert sc.horizontalScrollBar().maximum() == 0
    win._switch_stage(0)
    app.processEvents()
    h_stage1 = win._inspector_scrolls[0].widget().sizeHint().height()
    h_stage4 = win._inspector_scrolls[3].widget().sizeHint().height()
    assert h_stage1 < h_stage4

    # Verify Stage 2 Keep% & AP Size sliders stay independent during Stage 3 Auto Prepare, then Stabilize + Stack
    win._sl_keep_pct.setValue(33.0)
    win._sl_ap_size.setValue(40)
    win._auto_prepare_stack()
    assert win._sl_keep_pct.value() == pytest.approx(33.0, abs=1e-4)
    assert win._sl_ap_size.value() == pytest.approx(40.0, abs=1e-4)
    win._run_stabilize()
    for _ in range(120):
        app.processEvents()
        if win._worker is None or not win._worker.isRunning():
            break
        win._worker.wait(250)
    win._run_stack()
    for _ in range(120):
        app.processEvents()
        if win._worker is None or not win._worker.isRunning():
            break
        win._worker.wait(250)
    app.processEvents()
    assert win._stack_result is not None
    assert win._processed_rgb is not None
    assert win._inspector_stack.currentIndex() == 2

    # Exercise async full-res live update cleanly without changing resolution
    win._sl_exposure.setValue(0.25)
    win._start_async_darkroom()
    if win._darkroom_worker is not None and win._darkroom_worker.isRunning():
        win._darkroom_worker.wait(3000)
    app.processEvents()
    assert win._processed_rgb is not None
    assert win._processed_rgb.shape == (win._stack_result.raw_stack.shape[0], win._stack_result.raw_stack.shape[1], 3)

    # Exercise Standard / Pro mode toggle
    win._seg_ux_mode._group.button(0).click()
    app.processEvents()
    assert not win._pro_mode and all(sec.isHidden() for sec in win._pro_sections)
    win._seg_ux_mode._group.button(1).click()
    app.processEvents()
    assert win._pro_mode and all(not sec.isHidden() for sec in win._pro_sections)

    # Exercise PIPP Debayer Algo, Detect Threshold Test, AS!3 24px/MinBright 15, RegiStax White 200 & LNA Preset
    win._seg_ux_mode._group.button(1).click()
    win._chk_auto_detect_thresh.setChecked(False)
    win._sl_detect_thresh.setValue(18)
    win._test_detect_threshold()
    assert "Manual 18" in win._advisor_lbl.text()

    win._sp_min_bright_u8.setValue(15)
    win._on_min_bright_u8_changed(15.0)
    assert win._sl_min_bright.value() == pytest.approx(15.0 / 255.0, abs=0.01)

    win._sl_wav_init.setValue(1.0)
    win._wav_sliders[0].setValue(42.0)
    win._wav_sliders[2].setSharpen(0.15)
    assert win._chk_linked.isChecked()
    assert win._wav_sliders[0].value() == pytest.approx(42.0, abs=1e-4)
    assert win._wav_sliders[2].sharpen() == pytest.approx(0.15, abs=1e-4)
    win._sp_white_u8.setValue(175.0)
    win._on_levels_u8_changed()
    assert win._sl_white.value() == pytest.approx(175.0 / 255.0, abs=0.01)

    win._combo_debayer_algo.setCurrentIndex(1)  # Bilinear
    win._seg_drizzle._group.button(3).click()   # 3.0x
    assert win._build_stack_config().drizzle_scale == pytest.approx(3.0, abs=1e-4)
    win._seg_rgb_step._group.button(2).click()  # 0.50 px nudge
    rx_before = win._sl_rx.value()
    win._nudge_rgb_unit("r", 1.0, 0.0)
    assert win._sl_rx.value() == pytest.approx(rx_before + 0.50, abs=1e-4)

    win._switch_stage(1)
    app.processEvents()
    pm = win.grab()
    shot_path = Path(tmp_path) / "ui_smoke.png"
    assert pm.save(str(shot_path))
    assert shot_path.exists() and shot_path.stat().st_size > 10_000

    # Exercise zero horizontal overflow on all 4 stage inspector scroll areas + new PIPP/AS!4/RegiStax controls
    for s_idx in range(4):
        win._switch_stage(s_idx)
        app.processEvents()
        assert win._inspector_scrolls[s_idx].horizontalScrollBar().maximum() == 0

    # Exercise Multi-Octave/Soft Gauss/Box Mean switcher, WaveletEqWidget sync, Auto Prepare, ColorBalanceWheel, Loupe & 2-Up
    win._switch_stage(2)
    app.processEvents()
    assert hasattr(win._inspector_scrolls[2].widget(), "_sticky_header")
    assert hasattr(win._inspector_scrolls[3].widget(), "_sticky_header")
    assert win._sl_pre_blur.value() == pytest.approx(0.35, abs=1e-4) or win._sl_pre_blur.value() == pytest.approx(0.0, abs=1e-4)
    win._auto_prepare_stack()
    assert win._processed_rgb is not None
    win._estimate_auto_psf()
    assert 0.50 <= win._sl_rl_sigma.value() <= 3.80
    win._chk_rl.setChecked(False)
    win._sl_rl_tv.setValue(0.035)
    assert win._gather_darkroom_settings().rl_tv_weight == pytest.approx(0.035, abs=1e-4)
    win._seg_wav_kernel.setCurrentIndex(0)
    assert win._gather_darkroom_settings().wavelet_mode == "starlet"
    win._seg_wav_kernel.setCurrentIndex(1)
    assert win._gather_darkroom_settings().wavelet_mode == "edge_aware"
    win._seg_wav_kernel.setCurrentIndex(2)
    assert win._gather_darkroom_settings().wavelet_mode == "gaussian"
    win._seg_wav_kernel.setCurrentIndex(3)
    assert win._gather_darkroom_settings().wavelet_mode == "default"
    win._seg_wav_kernel.setCurrentIndex(0)

    win._on_wav_eq_band_changed(1, 44.5)
    assert win._wav_sliders[1].value() == pytest.approx(44.5, abs=1e-4)
    assert win._wav_eq._gains[1] == pytest.approx(44.5, abs=1e-4)
    win._wav_sliders[2].setValue(33.0)
    win._on_wav_card_changed()
    assert win._wav_eq._gains[2] == pytest.approx(33.0, abs=1e-4)

    # Also verify Compression Cleanup sliders, reset & Lock Layer Values
    win._sl_deblock.setValue(0.36)
    assert win._gather_darkroom_settings().deblock_strength == pytest.approx(0.36, abs=1e-4)
    win._reset_cleanup()
    assert win._gather_darkroom_settings().deblock_strength == pytest.approx(0.0, abs=1e-4)
    assert win._gather_darkroom_settings().chroma_denoise == pytest.approx(0.0, abs=1e-4)
    win._chk_hold_wavelets.setChecked(True)
    assert win._chk_hold_wavelets.isChecked()
    win._chk_hold_wavelets.setChecked(False)

    win._switch_stage(3)
    app.processEvents()
    win._on_color_wheel_changed(1.12, 0.98, 0.90)
    assert win._sl_gain_r.value() == pytest.approx(1.12, abs=1e-4)
    assert win._sl_gain_b.value() == pytest.approx(0.90, abs=1e-4)
    win._reset_rgb_gains()
    assert win._color_wheel._ux == pytest.approx(0.0, abs=1e-3)

    # Mutual exclusion Split vs 2-Up, plus Loupe and Flash Before
    win._btn_split.setChecked(True)
    win._btn_hud_2up.setChecked(True)
    assert win._btn_hud_2up.isChecked() and not win._btn_split.isChecked()
    assert win._viewport._side_by_side and not win._viewport._split_enabled
    win._btn_split.setChecked(True)
    assert win._btn_split.isChecked() and not win._btn_hud_2up.isChecked()
    win._btn_hud_loupe.setChecked(True)
    assert win._viewport._show_loupe
    win._toggle_flash_before()
    assert win._viewport._flash_before
    win._toggle_flash_before()
    assert not win._viewport._flash_before
    win._btn_hud_loupe.setChecked(False)

    # Also verify hscroll == 0 across all 4 stages in Std mode
    win._seg_ux_mode._group.button(0).click()
    for s_idx in range(4):
        win._switch_stage(s_idx)
        app.processEvents()
        assert win._inspector_scrolls[s_idx].horizontalScrollBar().maximum() == 0
    win._seg_ux_mode._group.button(1).click()

    # Verify removal resets empty-state card cleanly
    assert win._cap_stack.currentIndex() == 1
    while win._captures:
        win._remove_capture_row(0)
    app.processEvents()
    assert len(win._captures) == 0 and win._active_capture is None
    assert win._cap_stack.currentIndex() == 0
    win.close()
