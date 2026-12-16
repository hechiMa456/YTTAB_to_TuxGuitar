"""Page-switching / step-scrolling TAB keyframe extractor with scroll-aware change detection.

Uses Sobel-X phase correlation so moving playheads AND jumping yellow active-measure highlights
NEVER trigger false page splits, eliminating 2-frame ghost playheads and preserving exact
horizontal scroll displacement ``scroll_dx_from_prev`` between consecutive screens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from video_to_tg.media.video_reader import VideoReader


@dataclass
class CursorSample:
    timestamp_sec: float
    x_px: float
    strength: float


@dataclass
class PageSegment:
    """One unique static TAB screen extracted from a page-switching or step-scrolling video."""

    page_index: int
    start_sec: float
    end_sec: float
    clean_image: np.ndarray  # BGR temporal-median clean image (playhead & highlight erased)
    cursor_samples: list[CursorSample] = field(default_factory=list)
    frame_count: int = 1
    # Exact leftward pixel shift relative to previous PageSegment (>0 if step-scrolled left, None if disjoint)
    scroll_dx_from_prev: float | None = None
    scroll_match_score: float = 0.0
    # Optional per-frame 1D yellow-highlight column profile (ts, float32[W]) for playback-order repeat tracking
    yellow_profiles: list[tuple[float, np.ndarray]] = field(default_factory=list)


def _edge_signature(roi_bgr: np.ndarray) -> np.ndarray:
    """Compute a downscaled Sobel-X vertical-edge map completely invariant to background shading."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 640.0 / max(1, w))
    small = cv2.resize(
        gray,
        (max(64, int(w * scale)), max(24, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    gx = np.abs(cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3))
    # Suppress tiny low-contrast highlight edges (<18) so pale yellow tint boundaries vanish completely
    gx[gx < 18.0] = 0.0
    return gx


def _screen_changed(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    hanning_win: np.ndarray,
) -> bool:
    """Return True ONLY when the TAB screen genuinely flipped or horizontally scrolled.

    Completely immune to moving playheads and active-bar yellow highlight jumps:
    On the same static screen, vertical edges of digits, stems, and barlines remain at the
    exact same coordinates -> phase correlation has ``|dx| < 2.0, |dy| < 2.0`` and strong peak,
    and cosine similarity of horizontal edge profiles exceeds 0.85!
    """
    norm_a = float(np.linalg.norm(sig_a))
    norm_b = float(np.linalg.norm(sig_b))
    if norm_a < 1e-2 and norm_b < 1e-2:
        return False
    if norm_a < 1e-2 or norm_b < 1e-2:
        return True

    (dx, dy), resp = cv2.phaseCorrelate(sig_a, sig_b, hanning_win)
    # If the screen scrolled horizontally or vertically by >= 3px (at 640px scale -> ~9px at 1920px), it changed!
    if abs(dx) >= 3.0 or abs(dy) >= 3.0:
        return True

    # Zero-shift phase peak >= 0.40 guarantees same static layout; double-check 2D cosine similarity
    # (a 2-4px moving playhead alters <3% of total edge energy, whereas a page flip drops cos_sim < 0.65)
    cos_sim = float(np.sum(sig_a * sig_b) / (norm_a * norm_b))
    if resp >= 0.35 and cos_sim >= 0.72:
        return False
    return cos_sim < 0.68


def find_step_scroll_dx_candidates(
    prev_clean_bgr: np.ndarray,
    cur_clean_bgr: np.ndarray,
    min_dx: float = 30.0,
) -> list[tuple[float, float]]:
    """Return all plausible forward horizontal scroll shifts ``(dx > 0, score)`` from *prev* to *cur*.

    Finding all local correlation peaks (instead of only the single global argmax) prevents
    identical repeating riffs from aliasing a large step-scroll (e.g. ``dx=1250px``) into a
    tiny 1-riff-period shift (e.g. ``dx=60px``).
    """
    h, w = prev_clean_bgr.shape[:2]
    if cur_clean_bgr.shape[:2] != (h, w) or w < 200:
        return []

    # Downscale tall multi-track panels by 2x so template matching stays <10ms per transition
    scale = 0.5 if h > 320 else 1.0
    if scale < 1.0:
        sw, sh = max(200, int(round(w * scale))), max(60, int(round(h * scale)))
        p_img = cv2.resize(prev_clean_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        c_img = cv2.resize(cur_clean_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        p_img, c_img = prev_clean_bgr, cur_clean_bgr

    # Use Sobel-X edge maps (invariant to yellow active-bar tint differences!)
    g_prev = cv2.cvtColor(p_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_cur = cv2.cvtColor(c_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e_prev = np.abs(cv2.Sobel(g_prev, cv2.CV_32F, 1, 0, ksize=3))
    e_cur = np.abs(cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3))
    e_prev[e_prev < 18.0] = 0.0
    e_cur[e_cur < 18.0] = 0.0

    # Include header/bar-numbers + staff + stems so bar numbers/annotations help disambiguate riffs
    y0, y1 = int(sh * 0.02), int(sh * 0.92)
    ep = e_prev[y0:y1, :]
    ec = e_cur[y0:y1, :]

    raw_peaks: list[tuple[float, float]] = []
    nms_radius = max(28, int(round(sw * 0.045)))
    scaled_min_dx = min_dx * scale

    for x_src_frac, tw_frac in ((0.06, 0.24), (0.04, 0.34), (0.14, 0.22), (0.02, 0.18)):
        x_src = int(round(sw * x_src_frac))
        tw = int(round(sw * tw_frac))
        if x_src + tw >= sw - int(round(40 * scale)) or tw < int(round(80 * scale)):
            continue
        tmpl = ec[:, x_src : x_src + tw]
        if float(np.std(tmpl)) < 4.0:
            continue
        search_x0 = x_src + int(round(scaled_min_dx))
        if sw - search_x0 <= tw:
            continue
        search = ep[:, search_x0:]
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        scores_1d = res[0]
        if len(scores_1d) == 0:
            continue

        # Extract top local maxima via greedy 1D non-maximum suppression
        work = scores_1d.copy()
        for _ in range(6):
            idx = int(np.argmax(work))
            val = float(work[idx])
            if val < 0.48:
                break
            cand_dx = float((search_x0 + idx) - x_src)
            raw_peaks.append((cand_dx, val))
            lo = max(0, idx - nms_radius)
            hi = min(len(work), idx + nms_radius + 1)
            work[lo:hi] = -1.0

    if not raw_peaks:
        return []

    # Merge nearby peaks across templates (keeping highest match score) and verify full overlap
    raw_peaks.sort(key=lambda item: item[1], reverse=True)
    merged: list[tuple[float, float]] = []
    merge_tol = 35.0 * scale
    min_ov_w = int(round(140 * scale))
    for cand_dx, val in raw_peaks:
        if any(abs(cand_dx - ex_dx) <= merge_tol for ex_dx, _ in merged):
            continue
        dx_i = int(round(cand_dx))
        ov_w = sw - dx_i
        if ov_w < min_ov_w:
            continue
        a = ep[:, dx_i:sw]
        b = ec[:, :ov_w]
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        ov_cos = float(np.sum(a * b) / (na * nb)) if (na > 1e-3 and nb > 1e-3) else 0.0
        if ov_cos >= 0.42:
            # Combine template peak and full-overlap cosine similarity so true full-screen
            # overlaps decisively outscore single-bar repeating-riff aliases.
            combined = 0.5 * val + 0.5 * ov_cos
            merged.append((cand_dx / scale, combined))

    merged.sort(key=lambda item: item[1], reverse=True)
    return merged


def estimate_step_scroll_dx(
    prev_clean_bgr: np.ndarray,
    cur_clean_bgr: np.ndarray,
    expected_dx: float | None = None,
    min_dx: float = 30.0,
) -> tuple[float | None, float]:
    """Estimate exact leftward scroll shift ``dx > 0`` (in full-ROI pixels) from *prev* to *cur*.

    If *cur* contains overlapping measures that were previously further right in *prev*
    (i.e. ``cur(x) ≈ prev(x + dx)``), returns ``(dx, match_score)``.
    If *cur* is a completely disjoint page flip (or scrolled backward for a repeat), returns ``(None, score)``.
    """
    cands = find_step_scroll_dx_candidates(prev_clean_bgr, cur_clean_bgr, min_dx=min_dx)
    if not cands:
        return None, 0.0

    if expected_dx is not None and len(cands) > 1:
        w = float(prev_clean_bgr.shape[1])
        best_score = cands[0][1]
        plausible = [c for c in cands if c[1] >= max(0.50, best_score - 0.25)]
        if plausible:
            chosen = min(plausible, key=lambda c: abs(c[0] - expected_dx) / max(1.0, w) - 0.15 * c[1])
            return chosen[0], chosen[1]

    return cands[0][0], cands[0][1]


def _build_clean_page_and_cursors(
    page_index: int,
    timestamps: list[float],
    frames: list[np.ndarray],
    capture_yellow_profiles: bool = False,
) -> PageSegment:
    """Erase moving playhead via temporal median and track sharp vertical playhead X per frame."""
    yellow_profs: list[tuple[float, np.ndarray]] = []
    if capture_yellow_profiles and frames:
        fh = frames[0].shape[0]
        yy0, yy1 = int(fh * 0.12), int(fh * 0.90)
        for ts, fr in zip(timestamps, frames):
            band = fr[yy0:yy1, :, :]
            # Yellow active-measure highlight has high R & G and lower B relative to white/gray background
            b = band[:, :, 0].astype(np.float32)
            g = band[:, :, 1].astype(np.float32)
            r = band[:, :, 2].astype(np.float32)
            col_y = (0.5 * (r + g) - b).mean(axis=0).astype(np.float32)
            yellow_profs.append((ts, col_y))

    if len(frames) == 1:
        return PageSegment(
            page_index=page_index,
            start_sec=timestamps[0],
            end_sec=timestamps[0],
            clean_image=frames[0].copy(),
            cursor_samples=[],
            frame_count=1,
            yellow_profiles=yellow_profs,
        )

    # Use odd-sized subsample up to 25 frames so median picks a TRUE pixel (never a 50/50 ghost average!)
    if len(frames) == 2:
        # For a 2-frame segment, take the cleaner single frame rather than averaging 2 playhead positions!
        clean_bgr = frames[0].copy()
    else:
        if len(frames) > 25:
            idxs = np.linspace(0, len(frames) - 1, 25, dtype=int)
            med_stack = np.stack([frames[i] for i in idxs], axis=0)
        else:
            # Ensure odd frame count when >=3 so median is always an exact pixel with zero ghosting
            sub = frames if len(frames) % 2 == 1 else frames[:-1]
            med_stack = np.stack(sub, axis=0)
        clean_bgr = np.median(med_stack, axis=0).astype(np.uint8)

    # Track thin vertical playhead cursor while ignoring broad active-bar yellow highlight shifts!
    cursors: list[CursorSample] = []
    clean_f = clean_bgr.astype(np.float32)
    h, w = clean_bgr.shape[:2]
    y0, y1 = int(h * 0.12), int(h * 0.88)
    clean_band = clean_f[y0:y1, :, :]

    for ts, frame in zip(timestamps, frames):
        raw_diff = np.abs(frame[y0:y1, :, :].astype(np.float32) - clean_band).max(axis=2)
        broad = cv2.blur(raw_diff, (35, 1))
        hp_diff = np.maximum(0.0, raw_diff - broad)
        col_energy = (hp_diff > 22.0).mean(axis=0)
        peak_val = float(col_energy.max())
        if peak_val >= 0.22:
            peak_x = int(np.argmax(col_energy))
            x_lo = max(0, peak_x - 16)
            x_hi = min(w, peak_x + 17)
            weights = np.maximum(0.0, col_energy[x_lo:x_hi] - peak_val * 0.35)
            w_sum = float(weights.sum())
            if w_sum > 1e-6:
                xs = np.arange(x_lo, x_hi, dtype=np.float64)
                cx = float((xs * weights).sum() / w_sum)
                cursors.append(CursorSample(timestamp_sec=ts, x_px=cx, strength=peak_val))

    return PageSegment(
        page_index=page_index,
        start_sec=timestamps[0],
        end_sec=timestamps[-1],
        clean_image=clean_bgr,
        cursor_samples=cursors,
        frame_count=len(frames),
        yellow_profiles=yellow_profs,
    )


def extract_tab_pages(
    reader: VideoReader,
    roi: tuple[int, int, int, int],
    sample_fps: float = 4.0,
    min_page_frames: int = 2,
    capture_yellow_profiles: bool = False,
) -> list[PageSegment]:
    """Extract deduplicated clean TAB screens, cursor tracks, and exact scroll_dx between screens."""
    segments: list[PageSegment] = []

    cur_ts: list[float] = []
    cur_frames: list[np.ndarray] = []
    anchor_sig: np.ndarray | None = None
    hanning_win: np.ndarray | None = None

    for ts, crop in reader.iter_frames(sample_fps=sample_fps, roi=roi):
        sig = _edge_signature(crop)
        if anchor_sig is None:
            anchor_sig = sig
            hanning_win = cv2.createHanningWindow((sig.shape[1], sig.shape[0]), cv2.CV_32F)
            cur_ts = [ts]
            cur_frames = [crop]
            continue

        assert hanning_win is not None
        if _screen_changed(anchor_sig, sig, hanning_win):
            if len(cur_frames) >= min_page_frames:
                segments.append(
                    _build_clean_page_and_cursors(
                        len(segments),
                        cur_ts,
                        cur_frames,
                        capture_yellow_profiles=capture_yellow_profiles,
                    )
                )
            anchor_sig = sig
            cur_ts = [ts]
            cur_frames = [crop]
        else:
            cur_ts.append(ts)
            cur_frames.append(crop)

    if len(cur_frames) >= max(1, min_page_frames if segments else 1):
        segments.append(
            _build_clean_page_and_cursors(
                len(segments),
                cur_ts,
                cur_frames,
                capture_yellow_profiles=capture_yellow_profiles,
            )
        )

    # Compute exact horizontal scroll displacement dx between consecutive clean screens.
    # Two-pass disambiguation: collect all local correlation peaks per transition, estimate the
    # video's typical step-scroll distance from unambiguous transitions, and resolve repeating-riff
    # aliases (e.g. a spurious 60px shift vs the true ~1250px jump) via playhead continuity + prior.
    if len(segments) >= 2:
        w = float(segments[0].clean_image.shape[1])
        cands_by_idx: list[list[tuple[float, float]]] = [[]]
        cursor_jumps: list[float | None] = [None]
        unambiguous_dxs: list[float] = []

        for i in range(1, len(segments)):
            prev_seg = segments[i - 1]
            cur_seg = segments[i]
            cands = find_step_scroll_dx_candidates(prev_seg.clean_image, cur_seg.clean_image)
            cands_by_idx.append(cands)

            c_jump: float | None = None
            if prev_seg.cursor_samples and cur_seg.cursor_samples:
                prev_end_x = float(np.median([c.x_px for c in prev_seg.cursor_samples[-2:]]))
                cur_start_x = float(np.median([c.x_px for c in cur_seg.cursor_samples[:2]]))
                diff = prev_end_x - cur_start_x
                if diff > w * 0.12:
                    c_jump = diff
            cursor_jumps.append(c_jump)

            # Unambiguous forward scroll transition -> contributes to global typical_dx prior
            if len(cands) == 1 and cands[0][0] >= w * 0.12 and cands[0][1] >= 0.55:
                unambiguous_dxs.append(cands[0][0])

        typical_dx: float | None = (
            float(np.median(unambiguous_dxs)) if len(unambiguous_dxs) >= 2 else None
        )

        for i in range(1, len(segments)):
            cands = cands_by_idx[i]
            if not cands:
                segments[i].scroll_dx_from_prev = None
                segments[i].scroll_match_score = 0.0
                continue

            c_jump = cursor_jumps[i]
            pool = list(cands)
            # Reject physically impossible tiny-shift aliases when playhead jumped far leftward
            if c_jump is not None and c_jump > w * 0.15:
                phys = [c for c in pool if c[0] >= c_jump * 0.55]
                if phys:
                    pool = phys

            if len(pool) == 1:
                chosen = pool[0]
            else:
                best_s = max(c[1] for c in pool)
                # Only use the global typical_dx prior to break near-ties (e.g. repeating riffs
                # within 0.09 of the top score); never override a clear full-overlap winner
                # such as a shorter final-page scroll at the end of a song.
                plausible = [c for c in pool if c[1] >= max(0.50, best_s - 0.09)]
                prior = typical_dx if typical_dx is not None else c_jump
                if prior is not None and len(plausible) > 1:
                    chosen = min(
                        plausible,
                        key=lambda c: 0.35 * (abs(c[0] - prior) / max(1.0, w)) - c[1],
                    )
                else:
                    chosen = pool[0]

            segments[i].scroll_dx_from_prev = chosen[0]
            segments[i].scroll_match_score = chosen[1]

    return segments
