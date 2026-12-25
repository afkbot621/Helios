"""Comprehensive mathematical and pipeline tests for Helios."""

from __future__ import annotations

import numpy as np
import pytest

from helios.engine.align_stack import CombineMethod, StackConfig, generate_ap_grid, stack_sequence
from helios.engine.calibration import (
    CalibrationMasters,
    CalibratedCaptureSequence,
    apply_calibration,
    build_master_bias,
    build_master_dark,
    build_master_flat,
)
from helios.engine.detect import CenterMethod, CropPreset, StabilizeMode, detect_target, stabilize_sequence
from helios.engine.identify import identify_target
from helios.engine.postprocess import (
    DarkroomSettings,
    apply_atrous_wavelets,
    apply_background_extraction,
    apply_ghs_stretch,
    apply_hdr_multiscale_transform,
    apply_mtf,
    apply_optics_correction,
    apply_richardson_lucy,
    apply_scnr,
    apply_unsharp_mask,
    apply_wiener_deconvolution,
    compute_tonal_mask,
    estimate_auto_ghs,
    measure_rgb_dispersion,
    process_darkroom,
    settings_from_dict,
    settings_to_dict,
)
from helios.engine.quality import QualityMetric, analyze_sequence_quality, estimate_fwhm_and_snr, score_patch_quality
from helios.io.media import export_image, open_capture
from helios.io.ser import SerColorID, SerReader, write_ser
from helios.io.synthetic import generate_synthetic_calibration_frames, generate_synthetic_capture


def test_ser_v3_roundtrip_16bit_rgb(tmp_path):
    frames = np.zeros((4, 32, 48, 3), dtype=np.uint16)
    frames[:, 10:20, 15:30, 0] = 42000
    frames[2, 12, 20, 1] = 60000
    ts = np.arange(4, dtype=np.uint64) * 100_000 + 1_000_000

    ser_path = write_ser(
        tmp_path / "test16.ser",
        frames,
        color_id=SerColorID.RGB,
        pixel_depth=16,
        instrument="ZWO ASI462MC",
        telescope="C11",
        timestamps=ts,
    )
    reader = SerReader(ser_path)
    try:
        assert len(reader) == 4
        assert reader.header.width == 48
        assert reader.header.height == 32
        assert reader.header.pixel_depth == 16
        assert reader.header.instrument == "ZWO ASI462MC"
        assert reader.timestamps is not None
        assert int(reader.timestamps[2]) == 1_200_000
        f2 = reader.get_float_frame(2)
        assert f2.shape == (32, 48, 3)
        assert f2[12, 20, 1] == pytest.approx(60000.0 / 65535.0, abs=1e-4)
    finally:
        reader.close()


def test_ser_v3_bayer_debayer_roundtrip(tmp_path):
    raw_bayer = np.full((2, 32, 32), 120, dtype=np.uint8)
    raw_bayer[:, ::2, ::2] = 220  # R sites in RGGB
    ser_path = write_ser(tmp_path / "bayer.ser", raw_bayer, color_id=SerColorID.BAYER_RGGB, pixel_depth=8)
    cap = open_capture(ser_path)
    try:
        rgb = cap.get_frame(0)
        assert rgb.shape == (32, 32, 3)
        assert float(np.mean(rgb[..., 0])) > float(np.mean(rgb[..., 2]))
    finally:
        cap.close()


def test_crescent_ransac_beats_cog_bias():
    # Generate synthetic thin crescent on a dark sky at known geometric center (160, 160)
    size = 320
    cx_true, cy_true, rad = 160.0, 160.0, 72.0
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = (x - cx_true) / rad, (y - cy_true) / rad
    r2 = dx * dx + dy * dy
    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
    lit = np.clip((0.78 * dx + 0.62 * nz) * 2.4, 0.0, 1.0)
    disk = np.where(r2 <= 1.0, lit * 0.9, 0.0)
    img = np.repeat(disk[..., None], 3, axis=-1).astype(np.float32)

    det_cog = detect_target(img, mode=StabilizeMode.PLANET, method=CenterMethod.COG)
    det_ransac = detect_target(img, mode=StabilizeMode.PLANET, method=CenterMethod.CRESCENT_RANSAC)

    err_cog = float(np.hypot(det_cog.center_x - cx_true, det_cog.center_y - cy_true))
    err_ransac = float(np.hypot(det_ransac.center_x - cx_true, det_ransac.center_y - cy_true))
    assert err_cog > 10.0  # COG is pulled far toward sunlit limb
    assert err_ransac < 3.0  # RANSAC limb circle recovers true geometric center


@pytest.mark.parametrize(
    "preset,expected_name",
    [
        ("jupiter", "Jupiter"),
        ("saturn", "Saturn"),
        ("mars", "Mars"),
        ("venus", "Venus / Mercury"),
        ("lunar", "Lunar Surface"),
    ],
)
def test_ai_target_identifier(preset, expected_name):
    seq, _ = generate_synthetic_capture(preset=preset, frame_count=8, size=320, seed=11)
    sample = np.mean([seq.get_frame(i) for i in range(6)], axis=0).astype(np.float32)
    tid = identify_target(sample)
    assert tid.target_name == expected_name
    assert tid.confidence >= 0.45


@pytest.mark.parametrize("metric", list(QualityMetric))
def test_quality_metrics_rank_sharp_above_blur_and_noise(metric):
    _, truth = generate_synthetic_capture(preset="jupiter", frame_count=2, size=256)
    luma_sharp = np.mean(truth, axis=2).astype(np.float32)
    import cv2

    luma_blur = cv2.GaussianBlur(luma_sharp, (0, 0), sigmaX=3.2)
    rng = np.random.default_rng(5)
    luma_blur_noisy = np.clip(luma_blur + rng.normal(0.0, 0.03, luma_blur.shape).astype(np.float32), 0.0, 1.0)

    q_sharp = score_patch_quality(luma_sharp, metric=metric, noise_robust=4)
    q_blur = score_patch_quality(luma_blur_noisy, metric=metric, noise_robust=4)
    assert q_sharp > q_blur


def test_full_end_to_end_stabilize_stack_drizzle_and_darkroom(tmp_path):
    seq, truth = generate_synthetic_capture(preset="jupiter", frame_count=20, size=256, seed=99)
    stab_seq, det, _ = stabilize_sequence(seq, mode=StabilizeMode.PLANET, method=CenterMethod.COG)
    assert len(stab_seq) == 20
    assert abs(det.center_x - stab_seq.metadata.width / 2.0) < 4.0

    rep = analyze_sequence_quality(stab_seq, metric=QualityMetric.MODIFIED_LAPLACIAN, noise_robust=4, active_mask=det.mask)
    assert len(rep.sorted_indices) == 20

    aps = generate_ap_grid(stab_seq.get_frame(0), ap_size=40, min_brightness=0.06)
    assert len(aps) >= 6

    cfg = StackConfig(
        keep_percent=40.0,
        ap_size=40,
        combine_method=CombineMethod.WINSORIZED_SIGMA,
        double_stack_ref=True,
        drizzle_scale=1.5,
    )
    stk = stack_sequence(stab_seq, rep, cfg)
    expected_h = int(round(stab_seq.metadata.height * 1.5))
    assert stk.raw_stack.shape[0] == expected_h
    assert stk.frames_used == 8

    # Test RGB dispersion measurement & darkroom post-processing
    sr, sb = measure_rgb_dispersion(stk.raw_stack)
    assert abs(sr[1]) > 0.3 and abs(sb[1]) > 0.3  # detects simulated vertical dispersion

    settings = DarkroomSettings(
        rl_enabled=True,
        rl_sigma=1.1,
        rl_iterations=6,
        wavelets_enabled=True,
        wavelet_gains=[1.3, 1.5, 1.3, 1.1, 1.0, 1.0],
        rgb_align_auto=True,
        auto_white_balance=True,
        gamma=1.05,
    )
    final_img = process_darkroom(stk.raw_stack, settings)
    assert final_img.shape == stk.raw_stack.shape
    assert float(np.min(final_img)) >= 0.0 and float(np.max(final_img)) <= 1.0

    # Test Tone Curve LUT monotonicity and darkroom S-curve application
    from helios.engine.postprocess import build_tone_lut

    s_curve = [(0.0, 0.0), (0.25, 0.18), (0.75, 0.85), (1.0, 1.0)]
    lut = build_tone_lut(s_curve, size=256)
    assert lut[0] == pytest.approx(0.0, abs=1e-3)
    assert lut[-1] == pytest.approx(1.0, abs=1e-3)
    assert lut[64] < 0.25 and lut[192] > 0.75

    # Test 16-bit TIFF & FITS export
    tif_out = export_image(tmp_path / "master.tiff", final_img, bit_depth=16)
    fits_out = export_image(tmp_path / "master.fits", final_img, bit_depth=16)
    assert tif_out.exists() and tif_out.stat().st_size > 1000
    assert fits_out.exists() and fits_out.stat().st_size > 1000


def test_calibration_dark_bias_flat_and_roi_crop():
    bias_seq, dark_seq, flat_seq = generate_synthetic_calibration_frames(size=448, count=8, seed=77)
    master_bias, b_count = build_master_bias(bias_seq)
    assert b_count == 8
    assert master_bias.shape == (448, 448, 3)

    master_dark, hot_mask, d_count = build_master_dark(dark_seq, master_bias=master_bias, hot_sigma=6.0)
    assert d_count == 8
    assert hot_mask.shape == (448, 448)
    assert 30 <= int(hot_mask.sum()) <= 60

    master_flat_norm, f_count = build_master_flat(flat_seq, master_bias=master_bias, master_dark=master_dark)
    assert f_count == 8
    assert master_flat_norm.shape == (448, 448, 3)
    # Corner illumination should be lower than center before flattening
    assert master_flat_norm[10, 10].mean() < master_flat_norm[224, 224].mean()

    masters = CalibrationMasters(
        master_bias=master_bias,
        master_dark=master_dark,
        master_flat_norm=master_flat_norm,
        hot_pixel_mask=hot_mask,
        bias_count=b_count,
        dark_count=d_count,
        flat_count=f_count,
        enabled=True,
    )

    # Construct a synthetic vignette + bias + dark + hot-pixel contaminated frame
    flat_bg = np.full((448, 448, 3), 0.5, dtype=np.float32)
    raw = np.clip(flat_bg * master_flat_norm + master_bias + master_dark, 0.0, 1.0)
    calibrated = apply_calibration(raw, masters)
    # Center vs corner flatness and hot-pixel removal
    assert calibrated[224, 224].mean() == pytest.approx(0.5, abs=0.04)
    assert calibrated[10, 10].mean() == pytest.approx(0.5, abs=0.05)
    assert float(calibrated[hot_mask].max()) < 0.70

    # Test CalibratedCaptureSequence wrapper & ROI crop
    light_seq, _ = generate_synthetic_capture("jupiter", frame_count=4, size=448, seed=11)
    cal_seq = CalibratedCaptureSequence(light_seq, masters=masters, roi_box=(80, 80, 256, 256))
    assert len(cal_seq) == 4
    assert cal_seq.metadata.width == 256
    assert cal_seq.metadata.height == 256
    cropped = cal_seq.get_frame(0)
    assert cropped.shape == (256, 256, 3)


def test_gradient_rgb_dispersion_subpixel_accuracy():
    from helios.engine.postprocess import apply_rgb_shift

    _, gt = generate_synthetic_capture("saturn", frame_count=4, size=448, seed=21)
    # Apply known atmospheric dispersion (+1.35px, -0.85px) on R and (-1.15px, +0.95px) on B
    dispersed = apply_rgb_shift(gt, (1.35, -0.85), (-1.15, 0.95))
    sr, sb = measure_rgb_dispersion(dispersed)
    assert sr[0] == pytest.approx(-1.35, abs=0.09)
    assert sr[1] == pytest.approx(0.85, abs=0.09)
    assert sb[0] == pytest.approx(1.15, abs=0.09)
    assert sb[1] == pytest.approx(-0.95, abs=0.09)


def test_pipp_crop_presets_and_crescent_margin():
    venus_seq, _ = generate_synthetic_capture("venus", frame_count=4, size=448, seed=31)
    kept_seq, _, _ = stabilize_sequence(venus_seq, crop_preset=CropPreset.CENTER_ONLY)
    assert kept_seq.metadata.width == 448 and kept_seq.metadata.height == 448

    box_seq, _, _ = stabilize_sequence(venus_seq, crop_preset=CropPreset.BOX_256)
    assert box_seq.metadata.width == 256 and box_seq.metadata.height == 256

    auto_seq, _, _ = stabilize_sequence(venus_seq, crop_preset=CropPreset.AUTO_AOI)
    assert auto_seq.metadata.width >= 240 and auto_seq.metadata.height >= 240

    # Wide / less-cropping presets keep noticeably larger sky area than tight crop
    tight_seq, _, _ = stabilize_sequence(venus_seq, crop_preset=CropPreset.AUTO_AOI_TIGHT)
    wide_seq, _, _ = stabilize_sequence(venus_seq, crop_preset=CropPreset.AUTO_AOI_WIDE)
    assert wide_seq.metadata.width >= tight_seq.metadata.width

    # Curved-mirror field curvature + vignette optics correction remain bounded & finite
    opt_out = apply_optics_correction(auto_seq.get_frame(0), curvature=0.12, vignette=0.45)
    assert opt_out.shape == auto_seq.get_frame(0).shape and np.isfinite(opt_out).all()


def test_target_id_rotated_and_mono_jupiter():
    import cv2

    j_seq, _ = generate_synthetic_capture("jupiter", frame_count=4, size=448, seed=19)
    fr = j_seq.get_frame(0)
    h, w = fr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 45.0, 1.0)
    rot_j = cv2.warpAffine(fr, mat, (w, h), flags=cv2.INTER_LINEAR)
    tid_rot = identify_target(rot_j)
    assert tid_rot.target_name == "Jupiter"

    # Monochrome camera feed should still identify Jupiter via banding
    gray = np.mean(rot_j, axis=2, keepdims=True)
    mono_j = np.repeat(gray, 3, axis=2)
    tid_mono = identify_target(mono_j)
    assert tid_mono.target_name == "Jupiter"


def test_lab_color_preservation_and_tone_sliders():
    _, gt = generate_synthetic_capture("jupiter", frame_count=4, size=448, seed=11)
    s = DarkroomSettings(
        rl_enabled=True,
        rl_sigma=1.15,
        rl_iterations=8,
        wavelets_enabled=True,
        wavelet_gains=[1.35, 1.75, 1.50, 1.20, 1.0, 1.0],
        exposure=0.20,
        contrast=0.15,
        highlights=-0.10,
        shadows=0.15,
        temperature=0.08,
        vibrance=0.25,
    )
    out = process_darkroom(gt, s)
    assert out.shape == gt.shape
    assert np.isfinite(out).all()
    # Warm color separation (R - B) on equatorial belts must remain strong, not washed to neutral grey
    belt_chroma = float(np.mean(np.abs(out[180:270, 150:300, 0] - out[180:270, 150:300, 2])))
    assert belt_chroma > 0.06


def test_pipp_autostakkert_and_registax_migration_options():
    j_seq, _ = generate_synthetic_capture("jupiter", frame_count=10, size=320, seed=41)
    # PIPP equalize brightness + worst-frame pre-discard
    stab, _, _ = stabilize_sequence(
        j_seq,
        crop_preset=CropPreset.BOX_256,
        equalize_brightness=True,
        keep_best_pct=70.0,
    )
    assert len(stab) == 7
    assert stab.metadata.width == 256

    # AutoStakkert Multi-Scale APs + Close to Edge + Normalize Stack 75%
    aps_base = generate_ap_grid(stab.get_frame(0), ap_size=40, min_brightness=0.08)
    aps_ms = generate_ap_grid(stab.get_frame(0), ap_size=40, min_brightness=0.08, close_to_edge=True, multiscale=True)
    assert len(aps_ms) > len(aps_base)

    rep = analyze_sequence_quality(stab)
    stk = stack_sequence(
        stab,
        rep,
        StackConfig(keep_percent=40.0, ap_size=40, multiscale_ap=True, close_to_edge=True, normalize_stack=True, normalize_percent=75.0),
    )
    peak = float(np.max(stk.raw_stack))
    assert peak == pytest.approx(0.75, abs=0.01)

    # RegiStax wavelet deringing bounds overshoot relative to raw neighborhood
    w_out = apply_atrous_wavelets(
        stk.raw_stack,
        gains=[1.5, 2.0, 1.4, 1.1, 1.0, 1.0],
        denoise=[0.25, 0.18, 0.06, 0.0, 0.0, 0.0],
        dyadic=False,
        linked=True,
        zerogauss=True,
        deringing=0.02,
    )
    assert float(w_out.max()) <= 1.0 and np.isfinite(w_out).all()


def test_pixinsight_abe_moffat_hdrmt_ghs_mtf_scnr():
    _, gt = generate_synthetic_capture("jupiter", frame_count=4, size=320, seed=17)

    # 1. ABE removes a tilted quadratic sky gradient cleanly while preserving planet center
    h, w, _ = gt.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (0.08 * (xx / w) + 0.06 * ((yy / h) ** 2))[..., None]
    tilted = np.clip(gt + grad, 0.0, 1.0)
    corner_std_before = float(np.std([tilted[10, 10, 0], tilted[-10, -10, 0]]))
    abe_out = apply_background_extraction(tilted, degree=2, amount=1.0, tolerance=2.5)
    corner_std_after = float(np.std([abe_out[10, 10, 0], abe_out[-10, -10, 0]]))
    assert corner_std_after < corner_std_before * 0.25

    # 2. SCNR eliminates both green cast and magenta/purple aberration fringes
    green_cast = np.array([[[0.4, 0.85, 0.4]]], dtype=np.float32)
    scnr_g = apply_scnr(green_cast, mode="Green", amount=1.0, preserve_lightness=False)
    assert scnr_g[0, 0, 1] == pytest.approx(0.4, abs=1e-4)

    purple_fringe = np.array([[[0.8, 0.3, 0.8]]], dtype=np.float32)
    scnr_m = apply_scnr(purple_fringe, mode="Magenta", amount=1.0, preserve_lightness=False)
    assert scnr_m[0, 0, 0] == pytest.approx(0.3, abs=1e-4)
    assert scnr_m[0, 0, 2] == pytest.approx(0.3, abs=1e-4)

    # 3. GHS is strictly monotonic, hits exact endpoints, and expands contrast at SP
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    ghs = apply_ghs_stretch(ramp, stretch_factor=3.5, local_intensity=2.5, symmetry_point=0.30, highlight_protect=0.85)
    assert ghs[0] == pytest.approx(0.0, abs=1e-5)
    assert ghs[-1] == pytest.approx(1.0, abs=1e-5)
    assert np.all(np.diff(ghs) >= -1e-6)
    assert float(apply_ghs_stretch(ramp, stretch_factor=0.0)[128]) == pytest.approx(float(ramp[128]), abs=1e-6)

    # 4. Exact PixInsight MTF: MTF(0.5, x) == x and MTF(0.25, 0.5) > 0.5
    assert apply_mtf(ramp, 0.50)[128] == pytest.approx(float(ramp[128]), abs=1e-5)
    assert apply_mtf(np.array([0.5], dtype=np.float32), 0.25)[0] == pytest.approx(0.75, abs=1e-4)

    # 5. Moffat Deconvolution + MLT Chroma NR + HDRMT + Auto-GHS end-to-end
    deconv = apply_richardson_lucy(gt, sigma=1.15, iterations=8, moffat_beta=2.5, wavelet_reg=0.4)
    assert np.isfinite(deconv).all() and deconv.shape == gt.shape

    hdr = apply_hdr_multiscale_transform(gt, scales=5, amount=0.65)
    assert np.isfinite(hdr).all() and float(hdr.max()) <= 1.0

    bp, d_auto, sp_auto, hp_auto = estimate_auto_ghs(gt)
    assert 0.0 <= bp <= 0.25 and d_auto > 0.5 and 0.08 <= sp_auto <= 0.55 and 0.72 <= hp_auto <= 0.96

    full_pi = process_darkroom(
        tilted,
        DarkroomSettings(
            abe_enabled=True,
            abe_degree=2,
            rl_enabled=True,
            rl_moffat_beta=3.0,
            chroma_denoise=0.35,
            hdrmt_enabled=True,
            hdrmt_amount=0.40,
            scnr_mode="Green",
            ghs_stretch=1.5,
            mtf_midtones=0.45,
            local_contrast=0.25,
        ),
    )
    assert full_pi.shape == tilted.shape and np.isfinite(full_pi).all()


def test_astrosurface_wiener_usm_mask_gains_invert_and_json_roundtrip():
    import cv2

    _, gt = generate_synthetic_capture("jupiter", frame_count=4, size=256, seed=71)
    blurred = cv2.GaussianBlur(gt, (0, 0), 1.35)
    wiener = apply_wiener_deconvolution(blurred, sigma=1.35, nsr=0.025)
    assert wiener.shape == gt.shape and np.isfinite(wiener).all()
    assert float(score_patch_quality(wiener, QualityMetric.MODIFIED_LAPLACIAN)) > float(score_patch_quality(blurred, QualityMetric.MODIFIED_LAPLACIAN))

    # Thresholded USM preserves flat low-amplitude sky while sharpening bright edges
    sky_patch = np.full((64, 64, 3), 0.01, dtype=np.float32)
    sky_patch[20:40, 20:40] = 0.02
    usm_sky = apply_unsharp_mask(sky_patch, amount=1.5, radius=1.2, threshold=0.05)
    assert np.allclose(usm_sky, sky_patch, atol=1e-5)

    # Tonal masks keep sky at minimum protection floor (~0.05) and planet disc high
    mask_target = compute_tonal_mask(gt, "Target Only")
    assert float(mask_target[4, 4]) <= 0.06 and float(mask_target[128, 128]) > 0.7

    # FWHM & SNR telemetry
    fwhm, snr_db = estimate_fwhm_and_snr(gt)
    assert fwhm > 0.5 and snr_db > 5.0

    # End-to-end AstroSurface/RegiStax features: Wiener + PreBlur + USM + Mask + RGB gains + Hue + SkyClean + FineRotate + EdgeTrim + DynamicCrop
    settings = DarkroomSettings(
        rl_enabled=True,
        deconv_mode="wiener",
        pre_blur_sigma=0.30,
        wiener_nsr=0.025,
        usm_amount=0.8,
        usm_radius=1.2,
        usm_threshold=0.01,
        mask_mode="Target Only",
        edge_trim_px=4,
        rgb_gains=(1.15, 1.0, 0.90),
        hue_shift=5.0,
        sky_floor_clean=0.04,
        rotate_angle=12.5,
        invert_negative=True,
        output_crop_rect=(32, 32, 160, 160),
    )
    out = process_darkroom(blurred, settings)
    assert out.shape == (160, 160, 3) and np.isfinite(out).all()
    # Negative invert puts cleaned sky corners near 1.0
    assert float(out[4, 4].mean()) > 0.85

    rehydrated = settings_from_dict(settings_to_dict(settings))
    assert rehydrated == settings

    # Verify improved target ID resists raw OSC Bayer green cast & light-pollution sky glow
    j_raw, _ = generate_synthetic_capture("jupiter", frame_count=2, size=256, seed=99)
    j_raw_bayer = np.clip(j_raw.get_frame(0) * np.array([0.85, 1.25, 0.80], dtype=np.float32) + 0.04, 0.0, 1.0)
    assert identify_target(j_raw_bayer).target_name == "Jupiter"

    sat_raw, _ = generate_synthetic_capture("saturn", frame_count=2, size=256, seed=55)
    sat_tilt = cv2.warpAffine(
        sat_raw.get_frame(0),
        cv2.getRotationMatrix2D((128.0, 128.0), 33.0, 1.0),
        (256, 256),
        flags=cv2.INTER_LINEAR,
    )
    assert identify_target(sat_tilt).target_name == "Saturn"


def test_streaming_video_multi_calibration_and_fits_metadata(tmp_path):
    import cv2
    from astropy.io import fits
    from helios.io.media import CaptureMetadata

    # 1. FITS export embeds OBJECT, INSTRUME, TELESCOP, DATE-OBS
    _, gt = generate_synthetic_capture("saturn", frame_count=2, size=128, seed=12)
    meta = CaptureMetadata(
        name="saturn_run",
        format_label="SER v3",
        width=128,
        height=128,
        frame_count=2,
        bit_depth=16,
        color_mode="RGB",
        fps=60.0,
        sensor="ZWO ASI678MC",
        telescope="C11 EdgeHD",
        object_name="Saturn",
        extra={"date_obs": "2026-12-17T05:30:00.000"},
    )
    fits_out = export_image(tmp_path / "saturn_master.fits", gt, metadata=meta)
    with fits.open(fits_out) as hdul:
        hdr = hdul[0].header
        assert hdr["OBJECT"] == "Saturn"
        assert hdr["INSTRUME"] == "ZWO ASI678MC"
        assert hdr["TELESCOP"] == "C11 EdgeHD"
        assert hdr["DATE-OBS"] == "2026-12-17T05:30:00.000"

    # 2. Multi-file open_capture supports list of calibration FITS/TIFF files
    p1 = export_image(tmp_path / "bias_1.tiff", gt * 0.1)
    p2 = export_image(tmp_path / "bias_2.tiff", gt * 0.1)
    multi_seq = open_capture([p1, p2])
    assert len(multi_seq) == 2

    # 3. Streaming VideoCaptureSequence reads frames without pre-loading full video in RAM
    vid_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (128, 128))
    assert writer.isOpened()
    for i in range(6):
        u8 = np.clip(np.round((gt * (0.6 + 0.05 * i)) * 255.0), 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    writer.release()

    vid_seq = open_capture(vid_path)
    assert len(vid_seq) >= 6
    f0 = vid_seq.get_frame(0)
    f4 = vid_seq.get_frame(4)
    assert f0.shape == (128, 128, 3) and float(f4.mean()) > float(f0.mean())

    # 4. Pre-debayer 2D Bayer CFA calibration on RGGB SER
    raw_bayer = np.full((3, 64, 64), 20000, dtype=np.uint16)
    ser_path = write_ser(tmp_path / "bayer.ser", raw_bayer, color_id=SerColorID.BAYER_RGGB, pixel_depth=16)
    ser_seq = open_capture(ser_path)
    bias_2d = np.full((64, 64), 0.10, dtype=np.float32)
    cal = CalibratedCaptureSequence(ser_seq, CalibrationMasters(master_bias=bias_2d, bias_count=1, enabled=True))
    cal_rgb = cal.get_frame(0)
    assert cal_rgb.shape == (64, 64, 3)
    assert float(cal_rgb.mean()) < (20000 / 65535.0)


def test_low_tilt_saturn_not_misidentified_as_venus():
    """Nearly edge-on 2024-2026 Saturn rings drop convexity to 0.72-0.84; 180-deg symmetry must distinguish it from crescent Venus."""
    import cv2

    h, w = 448, 448
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = 224.0, 224.0
    r_g = 48.0
    globe = ((x - cx) ** 2 + (y - cy) ** 2) <= r_g ** 2
    for ring_ry in (6.0, 10.0, 15.0):
        ring_r = np.hypot((x - cx) / 108.0, (y - cy) / ring_ry)
        rmask = (ring_r >= 0.62) & (ring_r <= 1.0)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[rmask] = np.array([0.46, 0.42, 0.34], dtype=np.float32)
        img[globe] = np.array([0.85, 0.77, 0.60], dtype=np.float32)
        rot = cv2.getRotationMatrix2D((cx, cy), 28.0, 1.0)
        sat_blur = cv2.warpAffine(cv2.GaussianBlur(img, (0, 0), 2.0), rot, (w, h))
        det = detect_target(sat_blur)
        assert det.method_used == CenterMethod.COG
        tid = identify_target(sat_blur, detection=det)
        assert tid.target_name == "Saturn"
        assert tid.features["sym_180"] >= 0.85

    # Thin & medium crescents must still stay Venus / Mercury
    r_v = 72.0
    crescent = ((x - cx) ** 2 + (y - cy) ** 2 <= r_v ** 2) & (((x - cx + 0.30 * r_v) ** 2 + (y - cy) ** 2) >= (r_v * 0.95) ** 2)
    v_img = np.zeros((h, w, 3), dtype=np.float32)
    v_img[crescent] = np.array([0.92, 0.89, 0.82], dtype=np.float32)
    v_blur = cv2.GaussianBlur(v_img, (0, 0), 1.8)
    v_tid = identify_target(v_blur)
    assert v_tid.target_name == "Venus / Mercury"
    assert v_tid.features["sym_180"] < 0.65


def test_registax6_wavelets_and_rgb_balance():
    import cv2

    from helios.engine.postprocess import compute_rgb_balance

    _, gt = generate_synthetic_capture("jupiter", frame_count=2, size=320, seed=19)
    blurred = cv2.GaussianBlur(gt, (0, 0), 1.4)
    sharpened = apply_atrous_wavelets(
        blurred,
        gains=[25.0, 30.0, 18.0, 10.0, 1.0, 1.0],
        denoise=[0.08, 0.04, 0.0, 0.0, 0.0, 0.0],
        dyadic=False,
        linked=True,
        zerogauss=True,
        init_layer=1,
        step_inc=0,
        sharpen=[0.20, 0.20, 0.12, 0.0, 0.0, 0.0],
    )
    assert sharpened.shape == blurred.shape and np.isfinite(sharpened).all()
    assert float(score_patch_quality(sharpened, QualityMetric.MODIFIED_LAPLACIAN)) > float(
        score_patch_quality(blurred, QualityMetric.MODIFIED_LAPLACIAN)
    ) * 1.8

    # Disabling specific wavelet layers bypasses their sharpening/denoise contribution cleanly
    bypass_l1 = apply_atrous_wavelets(
        blurred,
        gains=[40.0, 30.0, 18.0, 10.0, 1.0, 1.0],
        denoise=[0.10, 0.04, 0.0, 0.0, 0.0, 0.0],
        dyadic=False,
        linked=True,
        zerogauss=True,
        sharpen=[0.50, 0.20, 0.12, 0.0, 0.0, 0.0],
        layers_enabled=[False, True, True, True, True, True],
    )
    assert float(score_patch_quality(bypass_l1, QualityMetric.MODIFIED_LAPLACIAN)) < float(
        score_patch_quality(
            apply_atrous_wavelets(
                blurred,
                gains=[40.0, 30.0, 18.0, 10.0, 1.0, 1.0],
                denoise=[0.10, 0.04, 0.0, 0.0, 0.0, 0.0],
                dyadic=False,
                linked=True,
                zerogauss=True,
                sharpen=[0.50, 0.20, 0.12, 0.0, 0.0, 0.0],
                layers_enabled=[True, True, True, True, True, True],
            ),
            QualityMetric.MODIFIED_LAPLACIAN,
        )
    )

    # Synthetic heavy green/blue cast on bright planet disk -> Auto Balance restores balanced R/G/B gains
    cast = np.clip(gt * np.array([0.72, 1.28, 0.85], dtype=np.float32), 0.0, 1.0)
    gr, gg, gb = compute_rgb_balance(cast)
    assert gr > gg and gb > gg
    assert 0.50 <= gr <= 1.80 and 0.50 <= gg <= 1.80 and 0.50 <= gb <= 1.80


def test_calibrated_registax_contrast_linked_stability_and_noisy_rgb_align():
    import cv2

    from helios.engine.align_stack import _as4_sharpen_and_blend
    from helios.engine.postprocess import apply_rgb_shift, apply_tone_and_color

    _, gt = generate_synthetic_capture("saturn", frame_count=2, size=320, seed=77)
    # 1. RegiStax linear Contrast must scale dark Saturn pixels (0.20 -> 0.284), never crush to 0
    dim = np.clip(gt * 0.35, 0.0, 1.0).astype(np.float32)
    con = apply_tone_and_color(dim, contrast=0.42)
    fg = dim > 0.05
    assert float(np.mean(np.abs(con[fg] - np.clip(dim[fg] * 1.42, 0.0, 1.0)))) < 0.004

    # 2. RegiStax Linked Wavelets L1=50 + L2=25 on realistic seeing-blurred Saturn stays orthogonal & bounded
    blurred_dim = cv2.GaussianBlur(dim, (0, 0), 1.4)
    fg_b = blurred_dim > 0.05
    w_lnk = apply_atrous_wavelets(
        blurred_dim, gains=[50.0, 25.0, 1.0, 1.0, 1.0, 1.0], denoise=[0.0] * 6, dyadic=False, linked=True, zerogauss=True
    )
    assert float(w_lnk[fg_b].std() / max(1e-6, blurred_dim[fg_b].std())) < 1.80

    # 3. AS!4 exact 5x5 sharpened kernel increases sharpness strongly on realistic stack
    sharp = _as4_sharpen_and_blend(blurred_dim, blend_raw_pct=10.0)
    assert sharp.shape == blurred_dim.shape and np.isfinite(sharp).all()
    assert float(score_patch_quality(sharp, QualityMetric.MODIFIED_LAPLACIAN)) > float(
        score_patch_quality(blurred_dim, QualityMetric.MODIFIED_LAPLACIAN)
    ) * 2.0

    # 4. Robust NCC RGB Align stays accurate even with heavy sensor noise (where phase whitening jumped to ±10 px)
    rng = np.random.default_rng(123)
    disp = apply_rgb_shift(dim, (0.8, 3.0), (-0.7, -3.5))
    noisy = np.clip(disp + rng.normal(0.0, 0.025, size=disp.shape).astype(np.float32), 0.0, 1.0)
    sr, sb = measure_rgb_dispersion(noisy)
    assert sr[0] == pytest.approx(-0.8, abs=0.35)
    assert sr[1] == pytest.approx(-3.0, abs=0.35)
    assert sb[0] == pytest.approx(0.7, abs=0.35)
    assert sb[1] == pytest.approx(3.5, abs=0.35)


def test_pipp_full_parity_debayer_mono_median_and_exports(tmp_path):
    from helios.engine.detect import CropPreset, stabilize_sequence
    from helios.io.media import export_preprocessed_sequence, open_capture
    from helios.io.ser import DebayerAlgorithm, SerColorID, write_ser

    raw_bayer = np.full((6, 48, 48), 90, dtype=np.uint8)
    raw_bayer[:, ::2, ::2] = 210  # RGGB R sites
    ser_path = write_ser(tmp_path / "bayer_test.ser", raw_bayer, color_id=SerColorID.BAYER_RGGB, pixel_depth=8)

    cap = open_capture(ser_path)
    try:
        for algo in (DebayerAlgorithm.EDGE_AWARE, DebayerAlgorithm.BILINEAR, DebayerAlgorithm.VNG, DebayerAlgorithm.SUPERPIXEL):
            cap.set_debayer_algorithm(algo)
            fr = cap.get_frame(0)
            assert fr.shape == (48, 48, 3) and np.isfinite(fr).all()
            assert float(np.mean(fr[..., 0])) > float(np.mean(fr[..., 2]))
    finally:
        cap.close()

    # PIPP frame range + mono conversion + median clean + AVI / TIFF / Boomerang export
    seq, _ = generate_synthetic_capture("jupiter", frame_count=10, size=192, seed=21)
    stab, _, _ = stabilize_sequence(
        seq,
        crop_preset=CropPreset.BOX_256,
        frame_range=(1, 7),
        reject_bad_frames=True,
        convert_to_mono=True,
        mono_channel="Luminance",
        pre_median_filter=True,
        stretch_white_pct=85.0,
    )
    assert len(stab) == 7
    f0 = stab.get_frame(0)
    assert np.allclose(f0[..., 0], f0[..., 1], atol=1e-5)

    boom_ser = export_preprocessed_sequence(stab, tmp_path / "boom.ser", fmt="SER", boomerang=True)
    c_boom = open_capture(boom_ser)
    try:
        assert len(c_boom) == 7 + 5  # 0..6 then 5..1
    finally:
        c_boom.close()

    avi_out = export_preprocessed_sequence(stab, tmp_path / "out.avi", fmt="AVI", boomerang=False)
    assert avi_out.exists() and avi_out.stat().st_size > 1000
    tiff_dir = export_preprocessed_sequence(stab, tmp_path / "tiff_seq", fmt="TIFF")
    assert len(list(tiff_dir.glob("*.tiff"))) == 7


def test_as4_drizzle3x_sharpen_blend_multistack_and_registax_roi_scheme():
    from helios.engine.align_stack import StackConfig, stack_sequence
    from helios.engine.postprocess import (
        DarkroomSettings,
        apply_wavelet_scheme_dict,
        measure_rgb_dispersion,
        wavelet_scheme_to_dict,
    )
    from helios.engine.quality import QualityMetric, analyze_sequence_quality

    seq, _ = generate_synthetic_capture("saturn", frame_count=10, size=160, seed=31)
    qr = analyze_sequence_quality(seq, metric=QualityMetric.MODIFIED_LAPLACIAN)
    cfg = StackConfig(
        keep_percent=40.0,
        ap_size=32,
        drizzle_scale=3.0,
        sharpen_stack=True,
        sharpen_blend_raw_pct=40.0,
        rgb_align_on_stack=True,
        multi_cutoffs=[30.0, 60.0],
    )
    res = stack_sequence(seq, qr, cfg)
    assert res.raw_stack.shape == (480, 480, 3)
    assert res.sharpened_stack is not None and res.sharpened_stack.shape == (480, 480, 3)
    assert 30.0 in res.extra_stacks and 60.0 in res.extra_stacks
    assert float(score_patch_quality(res.sharpened_stack, QualityMetric.MODIFIED_LAPLACIAN)) >= float(
        score_patch_quality(res.raw_stack, QualityMetric.MODIFIED_LAPLACIAN)
    )

    # RegiStax ROI-box RGB dispersion + scheme export/import roundtrip
    sr, sb = measure_rgb_dispersion(res.raw_stack, roi_box=(120, 120, 240, 240))
    assert len(sr) == 2 and len(sb) == 2

    s1 = DarkroomSettings(
        wavelet_gains=[2.1, 1.9, 1.4, 1.1, 1.0, 1.0],
        wavelet_denoise=[0.18, 0.08, 0.0, 0.0, 0.0, 0.0],
        wavelet_sharpen=[0.25, 0.15, 0.05, 0.0, 0.0, 0.0],
        wavelet_dyadic=True,
        exposure=0.33,
    )
    sch = wavelet_scheme_to_dict(s1)
    s2 = apply_wavelet_scheme_dict(DarkroomSettings(exposure=-0.2), sch)
    assert s2.wavelet_gains[0] == pytest.approx(2.1, abs=1e-4)
    assert s2.wavelet_denoise[0] == pytest.approx(0.18, abs=1e-4)
    assert s2.wavelet_sharpen[0] == pytest.approx(0.25, abs=1e-4)
    assert s2.wavelet_dyadic is True
    assert s2.exposure == pytest.approx(-0.2, abs=1e-4)


def test_lna_video_exact_settings_pipp_as3_registax(tmp_path):
    from helios.engine.align_stack import StackConfig, generate_ap_grid, stack_sequence
    from helios.engine.detect import CropPreset, detect_target, stabilize_sequence
    from helios.engine.postprocess import DarkroomSettings, compute_rgb_balance, measure_rgb_dispersion, process_darkroom
    from helios.engine.quality import QualityMetric, analyze_sequence_quality
    from helios.io.media import export_preprocessed_sequence

    # PIPP: Manual Object Detect Threshold (1-255) lowers threshold to catch dim targets + AVI_RAW DIB export
    seq, _ = generate_synthetic_capture("saturn", frame_count=8, size=240, seed=55)
    dim_frames = np.stack([seq.get_frame(i) * 0.28 for i in range(len(seq))], axis=0).astype(np.float32)
    from helios.io.media import MemorySequence

    dim_seq = MemorySequence(dim_frames, seq.metadata)
    det_low = detect_target(dim_seq.get_frame(0), detect_threshold_u8=8)
    det_high = detect_target(dim_seq.get_frame(0), detect_threshold_u8=60)
    assert int(np.sum(det_low.mask)) > int(np.sum(det_high.mask))

    stab, _, _ = stabilize_sequence(dim_seq, crop_preset=CropPreset.AUTO_AOI, detect_threshold_u8=10)
    avi_raw = export_preprocessed_sequence(stab, tmp_path / "pipp_raw.avi", fmt="AVI_RAW")
    assert avi_raw.exists() and avi_raw.stat().st_size > 10_000

    # AutoStakkert! 3: Lowering Min Bright (25 -> 15 on 0..255) at AP=24 places significantly more APs + 50% stack
    ref = stab.get_frame(0)
    aps_25 = generate_ap_grid(ref, ap_size=24, min_brightness=25.0 / 255.0)
    aps_15 = generate_ap_grid(ref, ap_size=24, min_brightness=15.0 / 255.0)
    assert len(aps_15) >= len(aps_25)

    qr = analyze_sequence_quality(stab, metric=QualityMetric.MODIFIED_LAPLACIAN)
    stk = stack_sequence(stab, qr, StackConfig(keep_percent=50.0, ap_size=24, min_brightness=15.0 / 255.0))
    assert stk.frames_used == 4

    # RegiStax 6: Estimate RGB Align + Histogram White=200 + Auto Balance + Unlinked L1=50/L2=25/L3=12 Shp3=1.30 + Saturation
    sr, sb = measure_rgb_dispersion(stk.raw_stack)
    gr, gg, gb = compute_rgb_balance(stk.raw_stack)
    ds = DarkroomSettings(
        rgb_shift_r=sr,
        rgb_shift_b=sb,
        white_point=200.0 / 255.0,
        rgb_gains=(gr, gg, gb),
        wavelets_enabled=True,
        wavelet_dyadic=False,
        wavelet_linked=False,
        wavelet_zerogauss=True,
        wavelet_gains=[8.50, 4.75, 2.80, 1.0, 1.0, 1.0],
        wavelet_sharpen=[0.15, 0.12, 1.30, 0.0, 0.0, 0.0],
        wavelet_denoise=[0.10, 0.20, 0.15, 0.0, 0.0, 0.0],
        saturation=1.24,
    )
    out = process_darkroom(stk.raw_stack, ds)
    assert out.shape == stk.raw_stack.shape and np.isfinite(out).all()


def test_pipp_as4_registax_full_option_parity(tmp_path):
    from helios.engine.align_stack import StackConfig, _deband_frame, _has_abrupt_line_artifact, stack_sequence
    from helios.engine.detect import stabilize_sequence
    from helios.engine.postprocess import (
        DarkroomSettings,
        process_darkroom,
        settings_from_dict,
        settings_to_dict,
    )
    from helios.engine.quality import QualityMetric, analyze_sequence_quality
    from helios.io.media import (
        ConcatenatedCaptureSequence,
        MemorySequence,
        export_preprocessed_sequence,
    )

    # 1. PIPP Join Mode + Cloud-Dim Rejection + Pre-Orientation + Reverse/Overlay Export
    seq1, _ = generate_synthetic_capture("jupiter", frame_count=4, size=180, seed=11)
    seq2, _ = generate_synthetic_capture("jupiter", frame_count=4, size=180, seed=12)
    joined = ConcatenatedCaptureSequence([seq1, seq2], name="JoinedTest")
    assert len(joined) == 8

    # Inject a heavily cloud-dimmed frame at index 3 and test cloud drop + pre-flip/rotate
    frames_cloud = np.stack([joined.get_frame(i) for i in range(len(joined))], axis=0).astype(np.float32)
    frames_cloud[3] *= 0.15
    cloud_seq = MemorySequence(frames_cloud, joined.metadata)
    stab_cloud, _, _ = stabilize_sequence(
        cloud_seq,
        min_cloud_flux_pct=65.0,
        flip_h=True,
        rotate_steps=1,
    )
    assert len(stab_cloud) == 7

    rev_ser = export_preprocessed_sequence(
        stab_cloud,
        tmp_path / "pipp_rev_overlay.ser",
        fmt="SER",
        order="Reverse",
        fps=30.0,
        timestamp_overlay=True,
    )
    assert rev_ser.exists() and rev_ser.stat().st_size > 10_000
    loop_avi = export_preprocessed_sequence(
        stab_cloud,
        tmp_path / "pipp_loop2x.avi",
        fmt="AVI_RAW",
        order="Loop 2x",
        fps=30.0,
    )
    assert loop_avi.exists() and loop_avi.stat().st_size > 10_000

    # 2. AS!4 Abrupt Line-Tearing Artifact Rejection + Horizontal CMOS De-banding
    clean_frame = seq1.get_frame(0).copy()
    torn_frame = clean_frame.copy()
    torn_frame[90:92, :, :] = 0.95  # Bright camera USB line tear across frame
    assert not _has_abrupt_line_artifact(np.mean(clean_frame, axis=2))
    assert _has_abrupt_line_artifact(np.mean(torn_frame, axis=2))

    banded_frames = np.stack([seq1.get_frame(i).copy() for i in range(4)], axis=0)
    # Add synthetic horizontal row banding offset
    row_noise = (np.sin(np.arange(180) * 0.85) * 0.018).astype(np.float32)[:, None, None]
    banded_frames = np.clip(banded_frames + row_noise[None, ...], 0.0, 1.0)
    banded_frames[0] = torn_frame  # Corrupt best-indexed slot intentionally
    banded_seq = MemorySequence(banded_frames, seq1.metadata)
    qr = analyze_sequence_quality(banded_seq, metric=QualityMetric.MODIFIED_LAPLACIAN)
    stk = stack_sequence(
        banded_seq,
        qr,
        StackConfig(keep_percent=75.0, ap_size=32, detect_abrupt_artifacts=True, deband_mode="Horizontal"),
    )
    # Torn scanline row 90 must NOT blow up in stacked master
    assert float(np.mean(stk.raw_stack[90, :20, :])) < 0.25
    debanded = _deband_frame(banded_frames[1], "Horizontal")
    assert float(np.std(np.mean(debanded[:20, :20, :], axis=1))) < float(
        np.std(np.mean(banded_frames[1, :20, :20, :], axis=1))
    )

    # 3. RegiStax 6 Functions: Dark/Bright Deringing, Global Denoise/Gaussian, Brightness, Color Mixing & Resizing
    ds_full = DarkroomSettings(
        wavelet_gains=[1.6, 1.4, 1.2, 1.0, 1.0, 1.0],
        wavelet_deringing=0.05,
        wavelet_deringing_dark=0.04,
        global_denoise=0.25,
        global_gaussian=0.45,
        brightness_offset=0.06,
        channel_mix_rgb=(1.05, 1.0, 0.96),
        channel_sat=(1.35, 1.0, 0.85),
        output_scale_pct=150.0,
        resize_method="Lanczos4",
    )
    # Verify JSON roundtrip preserves new fields cleanly
    rt = settings_from_dict(settings_to_dict(ds_full))
    assert rt.wavelet_deringing_dark == pytest.approx(0.04, abs=1e-5)
    assert rt.channel_sat == pytest.approx((1.35, 1.0, 0.85), abs=1e-4)
    assert rt.output_scale_pct == pytest.approx(150.0, abs=1e-4)

    out_150 = process_darkroom(stk.raw_stack, ds_full)
    assert out_150.shape == (270, 270, 3) and np.isfinite(out_150).all()
    ds_50 = DarkroomSettings(wavelets_enabled=False, output_scale_pct=50.0, resize_method="Area")
    out_50 = process_darkroom(stk.raw_stack, ds_50)
    assert out_50.shape == (90, 90, 3) and np.isfinite(out_50).all()


def test_jpg_deblock_mlt_denoise_and_mp4_fast_io(tmp_path):
    import cv2

    from helios.engine.align_stack import StackConfig, stack_sequence
    from helios.engine.detect import to_luminance
    from helios.engine.postprocess import (
        DarkroomSettings,
        apply_jpeg_deblock,
        process_darkroom,
        settings_from_dict,
        settings_to_dict,
    )
    from helios.engine.quality import QualityMetric, analyze_sequence_quality
    from helios.io.media import ImageSequenceCapture, VideoCaptureSequence, export_image

    def _block_ratio(img: np.ndarray) -> float:
        y = to_luminance(img)
        gx = np.abs(np.diff(y, axis=1))
        gy = np.abs(np.diff(y, axis=0))
        mx = np.ones(gx.shape[1], dtype=bool)
        mx[7::8] = False
        my = np.ones(gy.shape[0], dtype=bool)
        my[7::8] = False
        return 0.5 * (
            float(gx[:, 7::8].mean()) / max(1e-8, float(gx[:, mx].mean()))
            + float(gy[7::8, :].mean()) / max(1e-8, float(gy[my, :].mean()))
        )

    # 1. Noisy JPEG Q42 deblock removes 8x8 DCT grid & dark-sky hot specks while preserving ring edges
    seq, _ = generate_synthetic_capture("saturn", frame_count=12, size=256, seed=19)
    clean = seq.get_frame(0)
    rng = np.random.default_rng(123)
    noisy = np.clip(clean + rng.normal(0.0, 0.015, clean.shape).astype(np.float32), 0.0, 1.0)
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor((noisy * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 42],
    )
    assert ok
    jpg = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    # Inject isolated bright single-pixel sky specks
    jpg[10, 10] = 0.65
    jpg[12, 240] = 0.55

    deblocked = apply_jpeg_deblock(jpg, strength=0.65)
    assert _block_ratio(deblocked) < min(_block_ratio(jpg) * 0.72, 1.25)
    assert float(np.max(deblocked[:24, :24])) < 0.12
    assert float(np.max(deblocked[:24, -24:])) < 0.12

    # 2. Foreground-aware MLT global_denoise + chroma_denoise + sky_floor_clean cuts bright-disk grain & sky noise
    noisy_sat = np.clip(clean + rng.normal(0.0, 0.018, clean.shape).astype(np.float32), 0.0, 1.0)
    ds_raw = DarkroomSettings(
        wavelets_enabled=True,
        wavelet_gains=[35.0, 20.0, 10.0, 1.0, 1.0, 1.0],
        wavelet_denoise=[0.0] * 6,
        chroma_denoise=0.0,
        deblock_strength=0.0,
        global_denoise=0.0,
        sky_floor_clean=0.0,
    )
    ds_clean = DarkroomSettings(
        wavelets_enabled=True,
        wavelet_gains=[35.0, 20.0, 10.0, 1.0, 1.0, 1.0],
        wavelet_denoise=[0.28, 0.15, 0.05, 0.0, 0.0, 0.0],
        chroma_denoise=0.78,
        deblock_strength=0.65,
        global_denoise=0.48,
        sky_floor_clean=0.06,
    )
    assert settings_from_dict(settings_to_dict(ds_clean)).deblock_strength == pytest.approx(0.65, abs=1e-5)

    out_raw = process_darkroom(noisy_sat, ds_raw)
    out_clean = process_darkroom(noisy_sat, ds_clean)
    fg = to_luminance(clean) > 0.15
    y_raw, y_cln = to_luminance(out_raw), to_luminance(out_clean)
    hf_raw = float(np.std((y_raw - cv2.GaussianBlur(y_raw, (0, 0), 1.0))[fg]))
    hf_cln = float(np.std((y_cln - cv2.GaussianBlur(y_cln, (0, 0), 1.0))[fg]))
    assert hf_cln < hf_raw * 0.55
    sky_raw = float(np.std(out_raw[:40, :40, 0] - out_raw[:40, :40, 2]))
    sky_cln = float(np.std(out_clean[:40, :40, 0] - out_clean[:40, :40, 2]))
    assert sky_cln < sky_raw * 0.15

    # 3. JPEG Q96 export roundtrip + ImageSequenceCapture bounded LRU cache
    jpg_paths = []
    for i in range(3):
        p = tmp_path / f"img_{i}.jpg"
        export_image(p, seq.get_frame(i))
        jpg_paths.append(p)
    img_seq = ImageSequenceCapture(jpg_paths, "jpg_test")
    assert len(img_seq) == 3
    img_seq._cache_size = 2
    _ = img_seq.get_frame(0)
    _ = img_seq.get_frame(1)
    _ = img_seq.get_frame(2)
    assert len(img_seq._cache) <= 2

    # 4. VideoCaptureSequence forward grab() skipping + sequential MP4 stack_sequence
    mp4_path = tmp_path / "saturn_test.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (256, 256))
    assert writer.isOpened()
    for i in range(len(seq)):
        bgr = cv2.cvtColor((np.clip(seq.get_frame(i), 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()

    vid = VideoCaptureSequence(mp4_path)
    assert len(vid) == 12
    f0 = vid.get_frame(0)
    f9_grab = vid.get_frame(9)  # forward grab() skip path (gap=9 <= 120)
    vid2 = VideoCaptureSequence(mp4_path)
    f9_seek = vid2.get_frame(9)
    assert float(np.mean(np.abs(f9_grab - f9_seek))) < 1e-4
    assert f0.shape == (256, 256, 3)

    qr = analyze_sequence_quality(vid, metric=QualityMetric.MODIFIED_LAPLACIAN)
    stk = stack_sequence(vid, qr, StackConfig(keep_percent=50.0, ap_size=32, detect_abrupt_artifacts=True))
    assert stk.frames_used == 6 and stk.raw_stack.shape == (256, 256, 3)
    vid.close()
    vid2.close()


def test_native_c_kernels_raw_and_lrgb_channels():
    import cv2

    from helios.engine.channels import compose_lrgb
    from helios.engine.fast_kernels import (
        has_native_kernels,
        native_atrous_3tap,
        native_drizzle_splat,
        native_winsorized_stack,
    )
    from helios.io.media import IMAGE_EXTENSIONS, RAW_EXTENSIONS

    # 1. RAW extensions registered cleanly
    for ext in (".raw", ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".rw2", ".orf"):
        assert ext in RAW_EXTENSIONS and ext in IMAGE_EXTENSIONS

    # 2. Native C kernels match OpenCV/NumPy reference tightly when compiled
    rng = np.random.default_rng(7)
    if has_native_kernels():
        img = rng.random((128, 128, 3), dtype=np.float32)
        k = np.array([0.05, 0.90, 0.05], dtype=np.float32)
        kd = np.zeros(2 * 8 + 1, dtype=np.float32)
        kd[::8] = k
        u = np.array([1.0], dtype=np.float32)
        ref = cv2.sepFilter2D(cv2.sepFilter2D(img, cv2.CV_32F, kd, u, borderType=cv2.BORDER_REFLECT_101), cv2.CV_32F, u, kd, borderType=cv2.BORDER_REFLECT_101)
        got = native_atrous_3tap(img, 0.05, 0.90, 8)
        assert got is not None and float(np.max(np.abs(ref - got))) < 1e-5

        patches = rng.random((12, 20, 20, 3), dtype=np.float32)
        ws = np.linspace(0.5, 1.0, 12, dtype=np.float32)
        w_out = native_winsorized_stack(patches, ws, 2.5, 2.5)
        assert w_out is not None and w_out.shape == (20, 20, 3) and np.isfinite(w_out).all()

        acc = np.zeros((48, 48, 3), dtype=np.float32)
        wacc = np.zeros((48, 48), dtype=np.float32)
        assert native_drizzle_splat(patches[0], 0.3, -0.2, 1.5, 0.9, 1.0, acc, wacc, 0, 0)
        assert float(np.max(wacc)) > 0.0

    # 3. Mono LRGB / IR-SynG-B combiner with deliberate channel shifts
    seq, _ = generate_synthetic_capture("jupiter", frame_count=1, size=256, seed=3)
    base = seq.get_frame(0)
    r_ch = cv2.warpAffine(base[..., 0], np.float32([[1, 0, -2.5], [0, 1, 1.5]]), (256, 256))
    g_ch = base[..., 1]
    b_ch = cv2.warpAffine(base[..., 2], np.float32([[1, 0, 2.0], [0, 1, -1.5]]), (256, 256))
    l_ch = np.clip(0.3 * base[..., 0] + 0.59 * base[..., 1] + 0.11 * base[..., 2], 0.0, 1.0)
    comp, shifts = compose_lrgb(r_ch, green=g_ch, blue=b_ch, luminance=l_ch, auto_align=True, l_mix=0.9)
    assert comp.shape == (256, 256, 3) and np.isfinite(comp).all()
    assert abs(shifts["R"][0] - 2.5) < 0.7 and abs(shifts["B"][0] + 2.0) < 0.7
    comp_syng, _ = compose_lrgb(r_ch, blue=b_ch, synth_green=True, auto_align=True)
    assert comp_syng.shape == (256, 256, 3) and np.isfinite(comp_syng).all()


def test_starlet_pro_wavelets_and_mode_roundtrip():
    import cv2

    from helios.engine.postprocess import (
        DarkroomSettings,
        apply_wavelet_scheme_dict,
        process_darkroom_stage3,
        settings_from_dict,
        settings_to_dict,
        wavelet_scheme_to_dict,
    )

    seq, _ = generate_synthetic_capture("saturn", frame_count=1, size=256, seed=11)
    rng = np.random.default_rng(42)
    raw = np.clip(seq.get_frame(0).astype(np.float32) + rng.normal(0.0, 0.004, (256, 256, 3)).astype(np.float32), 0.0, 1.0)
    lum = 0.2126 * raw[..., 0] + 0.7152 * raw[..., 1] + 0.0722 * raw[..., 2]
    fg = lum > 0.12
    # Interior smooth globe region away from strong edges (where 1px hiss shows up worst)
    grad = np.hypot(cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1))
    smooth_fg = fg & (grad < float(np.percentile(grad[fg], 50)))

    s_r6 = DarkroomSettings(
        wavelets_enabled=True,
        wavelet_mode="gaussian",
        wavelet_zerogauss=True,
        wavelet_gains=[22.0, 28.0, 20.0, 10.0, 4.0, 1.0],
        wavelet_sharpen=[0.15, 0.25, 0.15, 0.0, 0.0, 0.0],
        wavelet_denoise=[0.18, 0.10, 0.04, 0.0, 0.0, 0.0],
    )
    s_star = DarkroomSettings(
        wavelets_enabled=True,
        wavelet_mode="starlet",
        wavelet_gains=[22.0, 28.0, 20.0, 10.0, 4.0, 1.0],
        wavelet_sharpen=[0.15, 0.25, 0.15, 0.0, 0.0, 0.0],
        wavelet_denoise=[0.18, 0.10, 0.04, 0.0, 0.0, 0.0],
    )

    out_r6 = process_darkroom_stage3(raw, s_r6)
    out_star = process_darkroom_stage3(raw, s_star)

    def _metrics(img: np.ndarray) -> tuple[float, float, float]:
        lm = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        g = np.hypot(cv2.Sobel(lm, cv2.CV_32F, 1, 0), cv2.Sobel(lm, cv2.CV_32F, 0, 1))
        hf = np.abs(lm - cv2.GaussianBlur(lm, (0, 0), 0.8))
        edge90 = float(np.percentile(g[fg], 90))
        globe_hf = float(np.mean(hf[smooth_fg]))
        delta = float(np.mean(np.abs(img[fg] - raw[fg]))) * 255.0
        return edge90, globe_hf, delta

    e_raw, _, _ = _metrics(raw)
    e_r6, hf_r6, _ = _metrics(out_r6)
    e_st, hf_st, d_st = _metrics(out_star)
    # Starlet Pro must beat raw clearly, stay much cleaner on smooth globe than R6 Linear, and deliver strong detail
    assert e_st > e_raw * 1.15
    assert d_st > 3.0
    assert hf_st < hf_r6 * 0.55

    # Project & wavelet scheme roundtrip preserves wavelet_mode
    assert settings_from_dict(settings_to_dict(s_star)).wavelet_mode == "starlet"
    sch = wavelet_scheme_to_dict(s_star)
    assert sch["wavelet_mode"] == "starlet"
    assert apply_wavelet_scheme_dict(DarkroomSettings(), sch).wavelet_mode == "starlet"
    # Default dataclass stays "gaussian" for calibrated classic 3-tap parity
    assert DarkroomSettings().wavelet_mode == "gaussian"


def test_cross_platform_fallback_and_packaging_specs():
    import ast
    from pathlib import Path

    from helios.engine import fast_kernels as fk
    from helios.engine.align_stack import StackConfig, _assemble_stack_for_k
    from helios.engine.postprocess import DarkroomSettings, process_darkroom_stage3

    root = Path(__file__).resolve().parents[1]
    # 1. All platform specs and launchers exist and compile cleanly
    for fname in ("HeliosAstro.spec", "HeliosAstro_Windows.spec", "HeliosAstro_Linux.spec"):
        src = (root / fname).read_text(encoding="utf-8")
        ast.parse(src, filename=fname)
    for fname in ("build_windows.bat", "launch_windows.bat", "build_linux.sh", "launch_linux.sh", "helios-astro.desktop", ".github/workflows/build.yml"):
        assert (root / fname).exists(), f"Missing {fname}"

    # 2. Simulate Windows/Linux machine without compiled C library: pure-Python/NumPy fallback must match cleanly
    seq, _ = generate_synthetic_capture("saturn", frame_count=8, size=192, seed=5)
    raw = seq.get_frame(0).astype(np.float32)
    s = DarkroomSettings(wavelets_enabled=True, wavelet_mode="starlet", wavelet_gains=[28.0, 38.0, 26.0, 10.0, 4.0, 1.0])
    out_native = process_darkroom_stage3(raw, s)

    saved_lib, saved_tried = fk._LIB, fk._TRIED
    try:
        fk._LIB = None
        fk._TRIED = True
        assert not fk.has_native_kernels()
        out_fallback = process_darkroom_stage3(raw, s)
        assert float(np.max(np.abs(out_native - out_fallback))) < 1e-5
    finally:
        fk._LIB, fk._TRIED = saved_lib, saved_tried

    # 3. Verify zero third-party copyrighted software names remain in UI source labels
    import re
    pat = re.compile(r"\b(pipp|autostakkert|registax|pixinsight|imppg|astrosurface|winjupos|davinci|lightroom|photoshop)\b", re.I)
    ui_dir = root / "src" / "helios" / "ui"
    for pyf in ui_dir.rglob("*.py"):
        for lineno, line in enumerate(pyf.read_text(encoding="utf-8").splitlines(), 1):
            if "self._" in line and ("pipp" in line or "as_" in line):
                continue
            if "def _on_pipp" in line or "def _export_pipp" in line or "pipp_fh" in line or "pipp_fv" in line or "pipp_rot" in line:
                continue
            if "s_pipp_adv" in line:
                continue
            assert not pat.search(line), f"Found third-party name in {pyf.name}:{lineno}: {line}"


def test_edge_aware_wavelets_rltv_auto_psf_and_parallel_quality():
    import cv2
    from helios.engine.postprocess import (
        DarkroomSettings,
        _richardson_lucy_luma,
        estimate_seeing_psf_sigma,
        process_darkroom_stage3,
    )
    from helios.io.media import MemorySequence

    # 1. Edge-Avoiding BayesShrink wavelets preserve detail while reducing extreme limb ringing vs un-gated starlet
    seq, _ = generate_synthetic_capture("saturn", frame_count=30, size=224, seed=19)
    raw = seq.get_frame(0).astype(np.float32)
    s_ea = DarkroomSettings(wavelets_enabled=True, wavelet_mode="edge_aware", wavelet_gains=[28.0, 38.0, 24.0, 8.0, 1.0, 1.0], wavelet_denoise=[0.1, 0.05, 0.0, 0.0, 0.0, 0.0])
    s_st = DarkroomSettings(wavelets_enabled=True, wavelet_mode="starlet", wavelet_gains=[28.0, 38.0, 24.0, 8.0, 1.0, 1.0], wavelet_denoise=[0.1, 0.05, 0.0, 0.0, 0.0, 0.0])
    out_ea = process_darkroom_stage3(raw, s_ea)
    out_st = process_darkroom_stage3(raw, s_st)
    assert out_ea.shape == raw.shape and np.isfinite(out_ea).all()
    assert settings_from_dict(settings_to_dict(s_ea)).wavelet_mode == "edge_aware"
    # Sky noise variance on background remains clean & foreground detail increases strongly over clean raw
    clean_raw = cv2.GaussianBlur(raw, (0, 0), sigmaX=0.8)
    out_ea_c = process_darkroom_stage3(clean_raw, s_ea)
    bg = np.max(raw, axis=2) < 0.02
    fg = np.max(clean_raw, axis=2) > 0.12
    assert float(np.std(out_ea[bg])) <= float(np.std(out_st[bg])) + 0.015
    assert float(np.std(cv2.Laplacian(out_ea_c, cv2.CV_32F)[fg])) > float(np.std(cv2.Laplacian(clean_raw, cv2.CV_32F)[fg])) * 1.15

    # 2. Automatic limb seeing PSF estimator tracks heavier blur accurately
    sharp_img = np.clip(raw, 0.0, 1.0)
    blur_lo = cv2.GaussianBlur(sharp_img, (0, 0), sigmaX=0.9)
    blur_hi = cv2.GaussianBlur(sharp_img, (0, 0), sigmaX=2.3)
    sig_lo = estimate_seeing_psf_sigma(blur_lo)
    sig_hi = estimate_seeing_psf_sigma(blur_hi)
    assert 0.55 <= sig_lo < sig_hi <= 3.80

    # 3. RL-TV regularization suppresses high-frequency noise compared to unregularized RL
    rng = np.random.default_rng(7)
    noisy_l = np.clip(cv2.cvtColor(blur_lo, cv2.COLOR_RGB2GRAY) + rng.normal(0.0, 0.015, blur_lo.shape[:2]).astype(np.float32), 0.0, 1.0)
    rl_plain = _richardson_lucy_luma(noisy_l, sigma=1.1, iterations=12, deringing=0.0, wavelet_reg=0.0, tv_weight=0.0)
    rl_tv = _richardson_lucy_luma(noisy_l, sigma=1.1, iterations=12, deringing=0.0, wavelet_reg=0.0, tv_weight=0.045)
    assert settings_from_dict(settings_to_dict(DarkroomSettings(rl_tv_weight=0.045))).rl_tv_weight == pytest.approx(0.045, abs=1e-5)
    assert float(np.std(cv2.Laplacian(rl_tv[bg], cv2.CV_32F))) < float(np.std(cv2.Laplacian(rl_plain[bg], cv2.CV_32F)))

    # 4. Parallel quality analysis (n>=24) with normalize_brightness ranks sharp dim frame ahead of blurry bright frame
    frames = np.stack([seq.get_frame(i) for i in range(28)], axis=0).astype(np.float32)
    frames[5] = np.clip(sharp_img * 0.55, 0.0, 1.0)  # sharp but cloud-dimmed
    frames[6] = np.clip(cv2.GaussianBlur(sharp_img, (0, 0), sigmaX=3.2) * 1.1, 0.0, 1.0)  # blurry but bright
    mem = MemorySequence(frames, metadata=seq.metadata)
    rep = analyze_sequence_quality(mem, normalize_brightness=True)
    assert float(rep.absolute_scores[5]) > float(rep.absolute_scores[6])

    # 5. Lucky Weight Power parameter works in StackConfig
    stk_pow = stack_sequence(mem, rep, StackConfig(keep_percent=40.0, ap_size=32, quality_weight_exp=2.5))
    assert stk_pow.raw_stack.shape == raw.shape and np.isfinite(stk_pow.raw_stack).all()
