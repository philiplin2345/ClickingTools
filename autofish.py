from collections import deque
import math
import os
import random
import threading
import time
import cv2
import numpy as np
import pyautogui

running = False
worker_thread = None
status_text = "OFF"

FISHING_SPOT_SHRIMP_PATH = os.path.join("images", "fishing_spot_shrimp.png")
RAW_SHRIMPS_PATH = os.path.join("images", "raw_shrimps.png")
SMALL_FISHING_NET_PATH = os.path.join("images", "small_fishing_net.png")
XP_TOTAL_ICON_PATH = os.path.join("images", "xp_total_icon.png")
FISHING_XP_ICON_PATH = os.path.join("images", "fishing_xp_icon.png")
CHAT_YOU_CAST_NET_PATH = os.path.join("images", "chat_you_cast_net.png")
CHAT_YOU_CATCH_SOME_PATH = os.path.join("images", "chat_you_catch_some.png")
CHAT_YOU_CATCH_PATH = os.path.join("images", "chat_you_catch.png")

_rgba_template_cache = {}
_gray_template_cache = {}


def compute_fish_timeout_90(fish_intervals, confidence=0.90, roll_sec=3.0, prior_mean=6.5, prior_weight=3):
    """
    Compute an adaptive per-fish timeout based on the OSRS 5-tick (3.0s) geometric
    fishing-roll model (matching autowoodcut.compute_chop_timeout_90 and
    automine.compute_mine_timeout_90) such that
    P(at least 1 fish caught within timeout) >= `confidence` (90%):

      1. Bayesian-smoothed mean inter-fish duration:
           mean_sec = (prior_weight * prior_mean + sum(fish_intervals)) / (prior_weight + len(fish_intervals))
      2. Estimated per-5-tick success probability:
           p_roll = clip(roll_sec / mean_sec, 0.06, 0.92)
      3. Exact rolls needed for 90% cumulative probability:
           1 - (1 - p_roll)^k = confidence  =>  k = ln(1 - confidence) / ln(1 - p_roll)
      4. Timeout in seconds (+ 2 OSRS tick 1.2s buffer):
           timeout = clip(k * roll_sec + 1.2, 6.0, 48.0)

    Automatically adapts to any Fishing level and fish type (Shrimps / Anchovies / etc.)!
    Returns (timeout_sec, mean_sec, p_roll).
    """
    n = len(fish_intervals)
    mean_sec = (prior_weight * float(prior_mean) + float(sum(fish_intervals))) / float(prior_weight + n)
    p_roll = max(0.06, min(0.92, float(roll_sec) / max(1.5, mean_sec)))
    k_rolls = math.log(1.0 - float(confidence)) / math.log(1.0 - p_roll)
    timeout_sec = max(6.0, min(48.0, k_rolls * float(roll_sec) + 1.2))
    return timeout_sec, mean_sec, p_roll


def _load_gray_template(path, ui_scale=1.0):
    """Load a grayscale chatbox text template resized to `ui_scale`."""
    scale_key = round(float(ui_scale), 2)
    cache_key = (path, scale_key)
    if cache_key in _gray_template_cache:
        return _gray_template_cache[cache_key]
    if not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None
    if scale_key != 1.0:
        th, tw = img.shape[:2]
        rw = max(6, int(round(tw * scale_key)))
        rh = max(6, int(round(th * scale_key)))
        interp = cv2.INTER_AREA if scale_key < 1.0 else cv2.INTER_LINEAR
        img = cv2.resize(img, (rw, rh), interpolation=interp)
    _gray_template_cache[cache_key] = img
    return img


def _load_rgba_template(path, ui_scale=1.0):
    """
    Load an RGBA sprite template (BGR + alpha mask) and resize to `ui_scale`.
    Returns (tmpl_bgr, mask_u8) or (None, None).
    """
    scale_key = round(float(ui_scale), 2)
    cache_key = (path, scale_key)
    if cache_key in _rgba_template_cache:
        return _rgba_template_cache[cache_key]
    if not os.path.exists(path):
        return None, None

    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.size == 0:
        return None, None

    if raw.ndim == 3 and raw.shape[2] == 4:
        bgr = raw[:, :, :3]
        mask = (raw[:, :, 3] > 127).astype(np.uint8) * 255
    else:
        bgr = raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        mask = np.full(bgr.shape[:2], 255, dtype=np.uint8)

    if scale_key != 1.0:
        th, tw = bgr.shape[:2]
        rw = max(6, int(round(tw * scale_key)))
        rh = max(6, int(round(th * scale_key)))
        interp = cv2.INTER_AREA if scale_key < 1.0 else cv2.INTER_LINEAR
        bgr = cv2.resize(bgr, (rw, rh), interpolation=interp)
        mask = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)

    _rgba_template_cache[cache_key] = (bgr, mask)
    return bgr, mask


def _match_masked_template(patch_bgr, tmpl_bgr, mask):
    """Match an RGBA-masked template inside `patch_bgr`. Returns float score (or -1.0)."""
    if patch_bgr is None or tmpl_bgr is None or mask is None or patch_bgr.size == 0:
        return -1.0
    sh, sw = patch_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]
    if sh < th or sw < tw:
        pad_y = max(0, (th - sh + 1) // 2 + 1)
        pad_x = max(0, (tw - sw + 1) // 2 + 1)
        patch_bgr = cv2.copyMakeBorder(patch_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(patch_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    return float(res.max())


# ---------------------------------------------------------------------------
# Player Tile & Fishing Spot Detection
# ---------------------------------------------------------------------------

def _build_viewport_ui_mask(sh, sw, panel_left):
    """Return a uint8 mask (255 = valid 3D game viewport, 0 = UI/HUD/chatbox/side-panel excluded)."""
    mask = np.full((sh, sw), 255, dtype=np.uint8)
    right_cut = max(400, min(sw, int(panel_left)))
    mask[:, right_cut:] = 0
    # Bottom-left chatbox
    chat_top = int(round(sh * 0.76))
    chat_right = int(round(sw * 0.44))
    mask[chat_top:, :chat_right] = 0
    # Top-left RuneLite Fishing plugin overlay / HUD
    mask[:145, :220] = 0
    # Window title bar & thin screen edge margins
    mask[:50, :] = 0
    mask[sh - 20:, :] = 0
    mask[:, :20] = 0
    return mask


def locate_player_tile(screen_bgr, panel_left=1400):
    """
    Locate the player's bright Cyan true-tile border (#00FFFF) in the 3D game viewport.
    Strictly filters for bright pure cyan (B >= 215, G >= 215, R <= 45) so dimmer translucent
    cyan RuneLite fishing-spot tile borders (~BGR 165, 165, 10) NEVER merge with or mimic
    the player's tile even when standing directly adjacent to a fishing spot!
    Returns (x1, y1, x2, y2) or None.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    sh, sw = screen_bgr.shape[:2]
    vx1 = 20
    vy1 = 60
    vx2 = min(sw - 20, max(500, int(panel_left) - 10))
    vy2 = max(vy1 + 100, sh - 60)

    roi = screen_bgr[vy1:vy2, vx1:vx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Pure bright player cyan (#00FFFF) — cleanly rejects translucent fishing spot cyan (~165)
    bright_cyan = ((b >= 215) & (g >= 215) & (r <= 45) & (np.abs(b - g) <= 25)).astype(np.uint8)
    # Exclude bottom-left chatbox region inside ROI
    chat_rel_y = max(0, int(round(sh * 0.76)) - vy1)
    chat_rel_x = max(0, int(round(sw * 0.44)) - vx1)
    bright_cyan[chat_rel_y:, :chat_rel_x] = 0

    closed = cv2.morphologyEx(bright_cyan, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(closed)

    best_tile = None
    best_area = 0
    for i in range(1, num):
        tx, ty, tw, th, area = stats[i]
        if 24 <= tw <= 260 and 22 <= th <= 260 and area >= 60:
            aspect = tw / float(max(1, th))
            if 0.55 <= aspect <= 1.75 and area > best_area:
                best_area = area
                best_tile = (vx1 + int(tx), vy1 + int(ty), vx1 + int(tx + tw), vy1 + int(ty + th))

    return best_tile


def _get_player_tile_with_fallback(screen_bgr, panel_left, last_tile_box):
    """Locate player cyan tile, falling back to last known tile or viewport center. Returns (tile_box, is_fresh)."""
    tile = locate_player_tile(screen_bgr, panel_left=panel_left)
    if tile is not None:
        return tile, True
    if last_tile_box is not None:
        return last_tile_box, False
    sh, _ = screen_bgr.shape[:2]
    cx = max(200, int(panel_left) // 2)
    cy = sh // 2
    return (cx - 32, cy - 26, cx + 32, cy + 26), False


def detect_shrimp_fishing_spots(
    screen_bgr,
    tile_box,
    panel_left=1400,
    ui_scale=1.0,
    blacklist=None,
    threshold=0.70,
):
    """
    Detect all visible Shrimp / Small-Net fishing spots in the 3D viewport:
      1. Primary: Masked RGBA template matching of RuneLite's Shrimp fishing spot icon
         (`images/fishing_spot_shrimp.png`), which matches every active shrimp/anchovies spot
         at 0.88..1.00 confidence with zero false positives and zero overlap confusion with the
         player's cyan tile!
      2. Fallback: If RuneLite spot icons are disabled (0 icon matches), detects translucent
         cyan fishing-spot tile borders (~BGR 165, 165, 10) while excluding the player's
         bright #00FFFF tile.

    Returns a list of dicts sorted by `dist_tiles` ascending:
      {"center": (cx, cy), "click_box": (x1, y1, x2, y2), "dist_tiles": float, "score": float, "source": str}
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return []

    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(24, tx2 - tx1)
    th = max(24, ty2 - ty1)
    s = float(ui_scale)

    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left)

    now = time.time()
    active_bl = [(bx, by) for (bx, by, exp) in (blacklist or []) if exp > now]
    bl_radius = max(28.0, 0.65 * min(tw, th))

    spots = []

    # --- Primary: RuneLite Shrimp Fishing Spot Icon (masked RGBA template) ---
    tmpl_bgr, tmpl_mask = _load_rgba_template(FISHING_SPOT_SHRIMP_PATH, ui_scale=ui_scale)
    if tmpl_bgr is not None:
        masked_vp = cv2.bitwise_and(screen_bgr, screen_bgr, mask=vp_mask)
        th_t, tw_t = tmpl_bgr.shape[:2]
        if masked_vp.shape[0] >= th_t and masked_vp.shape[1] >= tw_t:
            res = cv2.matchTemplate(masked_vp, tmpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tmpl_mask)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            res_work = res.copy()

            hw = max(8, int(round(12 * s)))
            hh = max(7, int(round(10 * s)))
            for _ in range(16):
                _, max_val, _, max_loc = cv2.minMaxLoc(res_work)
                if float(max_val) < threshold:
                    break
                mx, my = int(max_loc[0]), int(max_loc[1])
                cx = mx + tw_t // 2
                cy = my + th_t // 2

                # Suppress neighborhood around matched spot
                sup_x1 = max(0, mx - tw_t)
                sup_y1 = max(0, my - th_t)
                sup_x2 = min(res_work.shape[1], mx + tw_t)
                sup_y2 = min(res_work.shape[0], my + th_t)
                res_work[sup_y1:sup_y2, sup_x1:sup_x2] = -1.0

                if vp_mask[min(sh - 1, cy), min(sw - 1, cx)] == 0:
                    continue
                if any(math.hypot(cx - bx, cy - by) < bl_radius for bx, by in active_bl):
                    continue

                dist_tiles = float(math.hypot((cx - pcx) / tw, (cy - pcy) / th))
                click_box = (
                    max(0, cx - hw),
                    max(0, cy - hh),
                    min(sw - 1, cx + hw),
                    min(sh - 1, cy + hh),
                )
                spots.append(
                    {
                        "center": (cx, cy),
                        "click_box": click_box,
                        "dist_tiles": dist_tiles,
                        "score": float(max_val),
                        "source": "shrimp_icon",
                    }
                )

    # --- Fallback: Translucent Cyan Fishing Spot Tiles (if user disabled RuneLite spot icons) ---
    if not spots:
        b = screen_bgr[:, :, 0].astype(np.int16)
        g = screen_bgr[:, :, 1].astype(np.int16)
        r = screen_bgr[:, :, 2].astype(np.int16)
        # Translucent fishing spot cyan (~145..210) excluding bright #00FFFF player tile (>=215)
        spot_cyan = (
            (b >= 140) & (b <= 212)
            & (g >= 140) & (g <= 212)
            & (r <= 45)
            & (np.abs(b - g) <= 32)
        ).astype(np.uint8) * 255
        spot_cyan = cv2.bitwise_and(spot_cyan, vp_mask)
        # Mask out player tile itself (+6px margin)
        spot_cyan[max(0, ty1 - 6):min(sh, ty2 + 6), max(0, tx1 - 6):min(sw, tx2 + 6)] = 0

        closed = cv2.morphologyEx(spot_cyan, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        num, _, stats, centroids = cv2.connectedComponentsWithStats(closed)
        hw = max(8, int(round(12 * s)))
        hh = max(7, int(round(10 * s)))
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if not (28 <= bw <= 160 and 24 <= bh <= 140 and area >= 120):
                continue
            aspect = bw / float(max(1, bh))
            if not (0.55 <= aspect <= 2.2):
                continue
            cx, cy = int(round(centroids[i][0])), int(round(centroids[i][1]))
            if any(math.hypot(cx - bx, cy - by) < bl_radius for bx, by in active_bl):
                continue
            dist_tiles = float(math.hypot((cx - pcx) / tw, (cy - pcy) / th))
            spots.append(
                {
                    "center": (cx, cy),
                    "click_box": (
                        max(0, cx - hw),
                        max(0, cy - hh),
                        min(sw - 1, cx + hw),
                        min(sh - 1, cy + hh),
                    ),
                    "dist_tiles": dist_tiles,
                    "score": 0.80,
                    "source": "cyan_tile",
                }
            )

    spots.sort(key=lambda sp: sp["dist_tiles"])
    return spots


def has_fishing_spot_near_player(screen_bgr, tile_box, panel_left=1400, ui_scale=1.0):
    """
    Robustly check whether an active fishing spot is STILL adjacent to the player's cyan tile.
    Immune to temporary occlusion of the shrimp icon by the player's fishing net, water splashes,
    hover tooltips, or mouse cursor!

    Returns True if EITHER:
      1. A shrimp fishing-spot icon matches within ~2.5 tiles of the player (relaxed threshold 0.62
         so a net or cursor overlapping part of the sprite still passes), OR
      2. Translucent cyan fishing-spot tile border pixels (~BGR 140..212, R <= 50) are present in
         the immediate adjacent ring around the player tile (excluding the player tile itself).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return True

    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    s = float(ui_scale)
    tw = max(int(round(48 * s)), tx2 - tx1)
    th = max(int(round(40 * s)), ty2 - ty1)

    # Local search window strictly covering the adjacent tiles around the player (~1.85 tiles)
    rx1 = max(20, int(round(pcx - 1.85 * tw)))
    ry1 = max(50, int(round(pcy - 1.85 * th)))
    rx2 = min(int(panel_left), sw - 20, int(round(pcx + 1.85 * tw)))
    ry2 = min(sh - 20, int(round(pcy + 1.85 * th)))
    if rx2 <= rx1 + 20 or ry2 <= ry1 + 20:
        return True

    local_bgr = screen_bgr[ry1:ry2, rx1:rx2]

    # 1. Relaxed shrimp icon check inside the local ring around the player
    tmpl_bgr, tmpl_mask = _load_rgba_template(FISHING_SPOT_SHRIMP_PATH, ui_scale=ui_scale)
    if tmpl_bgr is not None and local_bgr.shape[0] >= tmpl_bgr.shape[0] and local_bgr.shape[1] >= tmpl_bgr.shape[1]:
        res = cv2.matchTemplate(local_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tmpl_mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        if float(res.max()) >= 0.62:
            return True

    # 2. Translucent cyan fishing-spot tile border check strictly inside the cardinal adjacent ellipse
    #    (radius 1.65 tiles — covers all 4 adjacent N/S/E/W tiles while excluding diagonal spots >2t away
    #    and masking out the player's own cyan tile + 8px anti-alias margin!)
    ax1 = max(20, int(round(pcx - 1.70 * tw)))
    ay1 = max(50, int(round(pcy - 1.70 * th)))
    ax2 = min(int(panel_left), sw - 20, int(round(pcx + 1.70 * tw)))
    ay2 = min(sh - 20, int(round(pcy + 1.70 * th)))
    if ax2 > ax1 + 10 and ay2 > ay1 + 10:
        adj_bgr = screen_bgr[ay1:ay2, ax1:ax2]
        ah, aw = adj_bgr.shape[:2]
        b = adj_bgr[:, :, 0].astype(np.int16)
        g = adj_bgr[:, :, 1].astype(np.int16)
        r = adj_bgr[:, :, 2].astype(np.int16)
        spot_cyan = (
            (b >= 135) & (b <= 214)
            & (g >= 135) & (g <= 214)
            & (r <= 50)
            & (np.abs(b - g) <= 35)
        )
        # Keep only pixels within radial ellipse <= 1.65 tiles of player center
        yy, xx = np.ogrid[:ah, :aw]
        ell = (((ax1 + xx - pcx) / (1.65 * tw)) ** 2 + ((ay1 + yy - pcy) / (1.65 * th)) ** 2) <= 1.0
        spot_cyan &= ell
        # Mask out the player's own tile (+8px margin for anti-aliased cyan edges)
        px1 = max(0, (tx1 - 8) - ax1)
        py1 = max(0, (ty1 - 8) - ay1)
        px2 = min(aw, (tx2 + 8) - ax1)
        py2 = min(ah, (ty2 + 8) - ay1)
        if px2 > px1 and py2 > py1:
            spot_cyan[py1:py2, px1:px2] = False
        if int(np.count_nonzero(spot_cyan)) >= max(45, int(round(65 * s * s))):
            return True

    return False


# ---------------------------------------------------------------------------
# RuneLite Top-Left Fishing Plugin Status Overlay Detector (Green "Fishing" / Red "NOT fishing")
# ---------------------------------------------------------------------------

def locate_runelite_fishing_hud(screen_bgr, panel_left=1400, chat_info=None, ui_scale=1.0):
    """
    Dynamically locate the RuneLite Fishing plugin top-left overlay ("Fishing" in bright green
    or "NOT fishing" in bright red inside a dark translucent box).

    Scans the entire left column of the game viewport (from y=0 down to above the chatbox),
    so it works reliably in fullscreen AND windowed RuneLite positioned anywhere on any monitor!
    Returns dict {"box": (hx1, hy1, hx2, hy2), "state": "fishing" | "not_fishing"} or None.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None

    sh, sw = screen_bgr.shape[:2]
    s = float(ui_scale)
    scale_sq = max(0.45, s * s)

    if chat_info is not None:
        left_x = max(0, chat_info["box"][0] - int(round(25 * s)))
        max_y = max(120, chat_info["box"][1] - int(round(20 * s)))
        right_x = min(int(panel_left) - 40, sw, left_x + int(round(360 * s)))
    else:
        left_x = 0
        max_y = min(sh, int(round(sh * 0.72)))
        right_x = min(int(panel_left) - 40, sw, max(int(round(420 * s)), int(panel_left) // 2))

    if right_x <= left_x + 40 or max_y <= 40:
        return None

    strip = screen_bgr[0:max_y, left_x:right_x]
    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)

    green_mask = ((g >= 180) & (r <= 65) & (b <= 65)).astype(np.uint8)
    red_mask = ((r >= 180) & (g <= 65) & (b <= 65)).astype(np.uint8)

    kx = max(11, int(round(19 * s)) | 1)
    ky = max(5, int(round(7 * s)) | 1)
    kernel = np.ones((ky, kx), dtype=np.uint8)

    min_w = max(28, int(round(35 * s)))
    max_w = max(120, int(round(190 * s)))
    min_h = max(8, int(round(10 * s)))
    max_h = max(24, int(round(36 * s)))
    min_raw_px = max(35, int(round(50 * scale_sq)))

    best = None
    for state_name, mask in (("fishing", green_mask), ("not_fishing", red_mask)):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
        for i in range(1, num):
            x, y, bw, bh, _ = stats[i]
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            raw_px = int(np.count_nonzero(mask[y:y + bh, x:x + bw]))
            if raw_px < min_raw_px:
                continue
            # Confirm dark translucent RuneLite overlay box behind/around the header text
            pad_y1 = max(0, y - int(round(8 * s)))
            pad_y2 = min(strip.shape[0], y + bh + int(round(26 * s)))
            pad_x1 = max(0, x - int(round(15 * s)))
            pad_x2 = min(strip.shape[1], x + bw + int(round(25 * s)))
            bg = strip[pad_y1:pad_y2, pad_x1:pad_x2]
            if bg.size == 0:
                continue
            dark_frac = float(np.mean(bg.max(axis=2) < 120))
            if dark_frac < 0.55:
                continue
            # Prefer highest top-left / strongest text match inside a dark overlay box
            score = raw_px * dark_frac
            if best is None or score > best[0]:
                abs_x = left_x + int(x)
                abs_y = int(y)
                # Pad horizontally so both narrower "Fishing" and wider "NOT fishing" fit comfortably
                hx1 = max(0, abs_x - int(round(50 * s)))
                hy1 = max(0, abs_y - int(round(16 * s)))
                hx2 = min(sw, abs_x + max(int(bw), int(round(135 * s))) + int(round(50 * s)))
                hy2 = min(sh, abs_y + int(bh) + int(round(20 * s)))
                best = (score, {"box": (hx1, hy1, hx2, hy2), "state": state_name})

    return best[1] if best is not None else None


def read_runelite_fishing_hud(hud_box, screen_bgr=None, ui_scale=1.0):
    """
    Fast region check on an anchored RuneLite Fishing HUD `hud_box` = (hx1, hy1, hx2, hy2):
      - Returns "fishing"     if bright green "Fishing" header text is present
      - Returns "not_fishing" if bright red "NOT fishing" header text is present
      - Returns None          if neither is present (e.g. overlay hidden/moved).
    """
    if hud_box is None:
        return None
    hx1, hy1, hx2, hy2 = hud_box
    if screen_bgr is None:
        shot = pyautogui.screenshot(region=(hx1, hy1, max(10, hx2 - hx1), max(10, hy2 - hy1)))
        roi = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    else:
        sh, sw = screen_bgr.shape[:2]
        roi = screen_bgr[max(0, min(sh, hy1)):max(0, min(sh, hy2)), max(0, min(sw, hx1)):max(0, min(sw, hx2))]

    if roi is None or roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    scale_sq = max(0.45, float(ui_scale) ** 2)
    green_px = int(np.count_nonzero((g >= 180) & (r <= 65) & (b <= 65)))
    red_px = int(np.count_nonzero((r >= 180) & (g <= 65) & (b <= 65)))

    min_green = max(35, int(round(55 * scale_sq)))
    min_red = max(45, int(round(70 * scale_sq)))

    if green_px >= min_green and green_px > red_px * 1.5:
        return "fishing"
    if red_px >= min_red and red_px > green_px * 1.5:
        return "not_fishing"
    return None


def detect_runelite_fishing_hud(screen_bgr=None, ui_scale=1.0, anchor_left_x=0):
    """
    Convenience wrapper that locates & reads the RuneLite Fishing plugin status box on `screen_bgr`
    (or a fresh screenshot). Returns "fishing", "not_fishing", or None.
    """
    if screen_bgr is None:
        shot = pyautogui.screenshot()
        screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    fake_chat = {"box": (max(0, int(anchor_left_x)), int(screen_bgr.shape[0] * 0.78), 700, screen_bgr.shape[0])}
    res = locate_runelite_fishing_hud(screen_bgr, panel_left=screen_bgr.shape[1], chat_info=fake_chat, ui_scale=ui_scale)
    return res["state"] if res is not None else None


# ---------------------------------------------------------------------------
# XP Counter Bar & Floating Fishing XP Drop Detection
# ---------------------------------------------------------------------------

def locate_xp_counter_bar(screen_bgr, ui_scale=1.0, threshold=0.78):
    """
    Locate the OSRS XP Total Counter bar across the top of the screen using `images/xp_total_icon.png`.
    Works whether the XP bar is top-left, top-center, or top-right beside the minimap!
    Returns dict {"icon_box", "digits_box", "drop_column", "score"} or None.
    """
    tmpl_bgr, _ = _load_rgba_template(XP_TOTAL_ICON_PATH, ui_scale=ui_scale)
    if tmpl_bgr is None or screen_bgr is None or screen_bgr.size == 0:
        return None

    sh, sw = screen_bgr.shape[:2]
    search_h = min(sh, max(220, int(round(sh * 0.55))))
    top_strip = screen_bgr[:search_h, :]
    th, tw = tmpl_bgr.shape[:2]
    if top_strip.shape[0] < th or top_strip.shape[1] < tw:
        return None

    res = cv2.matchTemplate(top_strip, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < threshold:
        return None

    ix, iy = int(max_loc[0]), int(max_loc[1])
    s = float(ui_scale)
    digits_box = (
        max(0, ix + int(round(62 * s))),
        max(0, iy + int(round(2 * s))),
        min(sw, ix + int(round(182 * s))),
        min(sh, iy + int(round(32 * s))),
    )
    drop_column = (
        max(0, ix - int(round(10 * s))),
        min(sh - 20, iy + int(round(36 * s))),
        min(sw, ix + int(round(215 * s))),
        min(sh, iy + int(round(340 * s))),
    )
    return {
        "icon_box": (ix, iy, ix + tw, iy + th),
        "digits_box": digits_box,
        "drop_column": drop_column,
        "score": float(max_val),
    }


def _snapshot_xp_digits_white_mask(digits_box):
    """Capture crisp white digit pixels (R,G,B > 195) inside the XP counter bar."""
    x1, y1, x2, y2 = digits_box
    shot = pyautogui.screenshot(region=(x1, y1, max(4, x2 - x1), max(4, y2 - y1)))
    bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return (bgr[:, :, 0] > 195) & (bgr[:, :, 1] > 195) & (bgr[:, :, 2] > 195)


def _get_fallback_xp_drop_boxes(screen_w, screen_h, panel_left, ui_scale=1.0):
    """
    If the XP total bar isn't expanded, return fallback drop-column regions where RuneLite
    renders floating XP drops (top-right left of minimap & top-left of viewport).
    """
    s = float(ui_scale)
    return [
        (
            max(0, int(panel_left) - int(round(230 * s))),
            int(round(48 * s)),
            min(screen_w, int(panel_left) + int(round(40 * s))),
            min(screen_h, int(round(360 * s))),
        ),
        (
            int(round(210 * s)),
            int(round(48 * s)),
            min(screen_w, int(round(470 * s))),
            min(screen_h, int(round(360 * s))),
        ),
    ]


def detect_fishing_xp_icon_in_box(screen_or_box, ui_scale=1.0, threshold=0.76, is_bgr=False):
    """
    Optional exact floating Fishing XP icon match if `images/fishing_xp_icon.png` is present.
    Returns (score, rel_x, rel_y) or None.
    """
    icon_bgr, icon_mask = _load_rgba_template(FISHING_XP_ICON_PATH, ui_scale=ui_scale)
    if icon_bgr is None:
        return None
    if is_bgr:
        roi = screen_or_box
    else:
        x1, y1, x2, y2 = screen_or_box
        shot = pyautogui.screenshot(region=(x1, y1, max(4, x2 - x1), max(4, y2 - y1)))
        roi = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    if roi is None or roi.shape[0] < icon_bgr.shape[0] or roi.shape[1] < icon_bgr.shape[1]:
        return None
    res = cv2.matchTemplate(roi, icon_bgr, cv2.TM_CCOEFF_NORMED, mask=icon_mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) >= threshold:
        return float(max_val), int(max_loc[0]), int(max_loc[1])
    return None


def detect_floating_xp_text_blobs(roi_bgr, ui_scale=1.0):
    """
    Detect crisp white OSRS floating XP drop number clusters (e.g. '10', '40') with dark 1-2px
    drop shadows inside an XP drop column patch.
    Works for ANY skill even when the XP total bar is hidden and no skill-icon template exists!
    Returns list of (rel_x, rel_y) centers of candidate floating XP drop numbers.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return []

    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)

    vmax = np.maximum(np.maximum(r, g), b)
    vmin = np.minimum(np.minimum(r, g), b)

    # Crisp bright neutral-white XP digits (allows slight anti-aliasing tint over grass/water)
    white = ((vmin >= 180) & ((vmax - vmin) <= 45)).astype(np.uint8)
    dark = ((b <= 70) & (g <= 70) & (r <= 70)).astype(np.uint8)

    # OSRS font drop shadow sits +1..+2px down-right of the white text
    dark_near = np.zeros_like(dark)
    dark_near[:-1, :-1] |= dark[1:, 1:]
    dark_near[:-2, :-2] |= dark[2:, 2:]
    dark_near[:-1, :] |= dark[1:, :]
    dark_near[:, :-1] |= dark[:, 1:]

    s = float(ui_scale)
    kx = max(5, int(round(7 * s)) | 1)
    ky = max(5, int(round(5 * s)) | 1)
    grouped = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(grouped)

    min_w_px = max(12, int(round(16 * s * s)))
    min_sh_px = max(5, int(round(7 * s * s)))
    blobs = []
    for i in range(1, num):
        x, y, bw, bh, _ = stats[i]
        if not (int(round(7 * s)) <= bw <= int(round(65 * s)) and int(round(6 * s)) <= bh <= int(round(20 * s))):
            continue
        sub_w = white[y:y + bh, x:x + bw]
        sub_sh = dark_near[y:y + bh, x:x + bw]
        w_px = int(np.count_nonzero(sub_w))
        sh_px = int(np.count_nonzero(sub_w & sub_sh))
        if w_px >= min_w_px and sh_px >= min_sh_px and (sh_px / float(max(1, w_px))) >= 0.25:
            blobs.append((int(x + bw // 2), int(y + bh // 2)))
    return blobs


def _poll_rising_floating_xp_drop(drop_boxes, prev_blobs_by_box, ui_scale=1.0):
    """
    Poll each drop box for a floating XP drop moving UPWARD (same x ± 14px, y decreased by 3..48px
    between consecutive ~100ms polls). Requiring upward vertical motion guarantees zero false
    positives on static background scenery!
    Returns (detected: bool, info_str: str, updated_blobs_by_box: list).
    """
    s = float(ui_scale)
    max_dx = max(10, int(round(14 * s)))
    min_dy = max(2, int(round(3 * s)))
    max_dy = max(35, int(round(48 * s)))

    updated = []
    detected_info = None
    for idx, box in enumerate(drop_boxes):
        x1, y1, x2, y2 = box
        shot = pyautogui.screenshot(region=(x1, y1, max(4, x2 - x1), max(4, y2 - y1)))
        roi = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
        cur_blobs = detect_floating_xp_text_blobs(roi, ui_scale=ui_scale)
        updated.append(cur_blobs)

        prev_blobs = prev_blobs_by_box[idx] if idx < len(prev_blobs_by_box) else []
        if detected_info is None and prev_blobs and cur_blobs:
            for cx, cy in cur_blobs:
                for px, py in prev_blobs:
                    dy = py - cy  # positive when floating UPWARD!
                    if abs(cx - px) <= max_dx and min_dy <= dy <= max_dy:
                        detected_info = f"floating_xp_drop (x={x1 + cx}, y={y1 + py}->{y1 + cy})"
                        break
                if detected_info is not None:
                    break

    return (detected_info is not None), (detected_info or ""), updated


# ---------------------------------------------------------------------------
# Chatbox Message Detection ("You cast out your net..." / "You catch some...")
# ---------------------------------------------------------------------------

def locate_chatbox_bounds(screen_bgr, panel_left=1400):
    """
    Dynamically locate the bottom-left OSRS chatbox parchment area.
    Works for BOTH fullscreen and windowed RuneLite positioned anywhere on screen.
    Returns dict {"box": (cx1, cy1, cx2, cy2), "bottom_line_box": (bx1, by1, bx2, by2), "width": cw}
    or None if chatbox parchment is not visible.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    sh, sw = screen_bgr.shape[:2]
    ry1 = 80
    ry2 = max(ry1 + 40, sh - 20)
    rx2 = min(sw, max(520, int(panel_left) + 40))

    roi = screen_bgr[ry1:ry2, 0:rx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    parch = (
        (r >= 160) & (r <= 225)
        & (g >= 145) & (g <= 210)
        & (b >= 115) & (b <= 178)
        & ((r - b) >= 20) & ((r - b) <= 58)
    ).astype(np.uint8)

    num, _, stats, _ = cv2.connectedComponentsWithStats(parch)
    if num <= 1:
        return None

    best_i = None
    best_area = 0
    for i in range(1, num):
        px, py, pw, ph, area = stats[i]
        if pw < 300 or ph < 90 or ph > 320 or area < 25000:
            continue
        aspect = pw / float(max(1, ph))
        if aspect < 2.2 or aspect > 7.5:
            continue
        if area > best_area:
            best_area = area
            best_i = i

    if best_i is None:
        return None

    px, py, pw, ph, _ = stats[best_i]
    cx1 = int(px)
    cy1 = int(ry1 + py)
    cx2 = int(px + pw)
    cy2 = int(ry1 + py + ph)

    bx1 = cx1
    bx2 = max(bx1 + 100, cx2 - 24)
    by1 = cy1 + int(round(ph * 0.84))
    by2 = min(sh, cy2)

    return {
        "box": (cx1, cy1, cx2, cy2),
        "bottom_line_box": (bx1, by1, bx2, by2),
        "width": int(pw),
    }


def classify_fishing_chat_line(line_gray, ui_scale=1.0, threshold=0.72):
    """
    Classify a game chatbox line during Fishing:
      - Returns "cast_net"   if it matches "You cast out your net..."
      - Returns "catch_fish" if it matches "You catch some ..." (raw shrimps, anchovies, etc.)
                             or "You catch ..." (future fish types!)
      - Returns None otherwise.
    """
    if line_gray is None or line_gray.size == 0:
        return None
    lh, lw = line_gray.shape[:2]
    s = float(ui_scale)
    max_x = int(round(20 * s))

    # 1. Check "You cast out your net..." first (distinctive long template)
    t_cast = _load_gray_template(CHAT_YOU_CAST_NET_PATH, ui_scale=ui_scale)
    if t_cast is not None and lh >= t_cast.shape[0] and lw >= t_cast.shape[1]:
        r_c = cv2.matchTemplate(line_gray, t_cast, cv2.TM_CCOEFF_NORMED)
        _, v_c, _, loc_c = cv2.minMaxLoc(r_c)
        if float(v_c) >= threshold and loc_c[0] <= max_x:
            return "cast_net"

    # 2. Check "You catch some" (matches "You catch some raw shrimps.", "You catch some anchovies.", etc.)
    t_some = _load_gray_template(CHAT_YOU_CATCH_SOME_PATH, ui_scale=ui_scale)
    if t_some is not None and lh >= t_some.shape[0] and lw >= t_some.shape[1]:
        r_s = cv2.matchTemplate(line_gray, t_some, cv2.TM_CCOEFF_NORMED)
        _, v_s, _, loc_s = cv2.minMaxLoc(r_s)
        if float(v_s) >= max(threshold, 0.74) and loc_s[0] <= max_x:
            return "catch_fish"

    # 3. General fallback: "You catch" (higher threshold 0.80 so "You cast" at ~0.69 never matches)
    t_catch = _load_gray_template(CHAT_YOU_CATCH_PATH, ui_scale=ui_scale)
    if t_catch is not None and lh >= t_catch.shape[0] and lw >= t_catch.shape[1]:
        r_g = cv2.matchTemplate(line_gray, t_catch, cv2.TM_CCOEFF_NORMED)
        _, v_g, _, loc_g = cv2.minMaxLoc(r_g)
        if float(v_g) >= 0.80 and loc_g[0] <= max_x:
            return "catch_fish"

    return None


def _inspect_chatbox_patch(chat_bgr, bottom_rel_y1, bottom_rel_y2):
    """
    Inspect a captured chatbox parchment image for:
      - `line_gray`: grayscale image of the newest bottom message line
      - `prev_line_gray`: grayscale image of the second-to-last message line
      - `full_ink_mask`: dark ink mask across the entire message history (detects scroll even when
        the exact same message "You catch some raw shrimps." repeats 3+ times in a row!)
      - `two_lines_ink_mask`: dark ink mask of bottom 2 lines
      - `total_blue_px`: blue pixels across the chatbox
      - `levelup_blue_px`: centered blue dialogue pixels ("Congratulations..." / "Click here to continue")
        which cleanly rejects left-aligned public chat or blue quest messages!
    """
    blue_all = (chat_bgr[:, :, 0] > 140) & (chat_bgr[:, :, 1] < 45) & (chat_bgr[:, :, 2] < 45)
    total_blue_px = int(np.count_nonzero(blue_all))

    bh, bw = chat_bgr.shape[:2]
    # OSRS Level-Up dialogue places "Click here to continue" centered near the bottom (x=30%..75%, y=72%..100%)
    cb_y1 = max(0, int(round(bh * 0.72)))
    cb_x1 = max(0, int(round(bw * 0.30)))
    cb_x2 = min(bw, int(round(bw * 0.75)))
    center_bottom_blue_px = int(np.count_nonzero(blue_all[cb_y1:bh, cb_x1:cb_x2]))

    y1 = max(0, min(bh - 2, bottom_rel_y1))
    y2 = max(y1 + 2, min(bh, bottom_rel_y2))
    x2 = max(20, bw - 24)

    full_gray = cv2.cvtColor(chat_bgr[:, 0:x2], cv2.COLOR_BGR2GRAY)
    full_ink_mask = full_gray < 95

    line_gray = full_gray[y1:y2, :]
    two_y1 = max(0, min(y1, int(round(bh * 0.68))))
    two_lines_ink_mask = full_ink_mask[two_y1:y2, :]

    prev_y1 = max(0, int(round(bh * 0.71)))
    prev_y2 = max(prev_y1 + 2, min(bh, int(round(bh * 0.89))))
    prev_line_gray = full_gray[prev_y1:prev_y2, :]

    return {
        "line_gray": line_gray,
        "prev_line_gray": prev_line_gray,
        "two_lines_ink_mask": two_lines_ink_mask,
        "full_ink_mask": full_ink_mask,
        "total_blue_px": total_blue_px,
        "center_bottom_blue_px": center_bottom_blue_px,
    }


def _snapshot_chatbox_state(chat_info):
    """Capture the chatbox region in one small screenshot and inspect lines + level-up blue pixels."""
    if chat_info is None:
        return None
    cx1, cy1, cx2, cy2 = chat_info["box"]
    _, by1, _, by2 = chat_info["bottom_line_box"]
    shot = pyautogui.screenshot(region=(cx1, cy1, max(4, cx2 - cx1), max(4, cy2 - cy1)))
    chat_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return _inspect_chatbox_patch(chat_bgr, by1 - cy1, by2 - cy1)


# ---------------------------------------------------------------------------
# Player Walking Motion Check (for Phase 1 Arrival Detection)
# ---------------------------------------------------------------------------

def _capture_player_surround_gray(tile_box, screen_w, screen_h):
    """
    Capture a small grayscale ring around the player's cyan tile (masking out the player tile itself)
    to detect walking (3D ground/water scrolling) vs stopped.
    """
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) // 2
    pcy = (ty1 + ty2) // 2
    hw, hh = 110, 85
    rx1 = max(0, pcx - hw)
    ry1 = max(0, pcy - hh)
    rx2 = min(screen_w, pcx + hw)
    ry2 = min(screen_h, pcy + hh)
    if (rx2 - rx1) < 40 or (ry2 - ry1) < 40:
        return None
    shot = pyautogui.screenshot(region=(rx1, ry1, rx2 - rx1, ry2 - ry1))
    gray = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2GRAY)
    px1 = max(0, (tx1 - 12) - rx1)
    py1 = max(0, (ty1 - 16) - ry1)
    px2 = min(gray.shape[1], (tx2 + 12) - rx1)
    py2 = min(gray.shape[0], (ty2 + 12) - ry1)
    gray[py1:py2, px1:px2] = 0
    return gray


# ---------------------------------------------------------------------------
# Inventory Occupancy, Raw Shrimps / Net Recognition & Safe Shift-Drop
# ---------------------------------------------------------------------------

def _slot_is_occupied(slot_bgr, ui_scale=1.0):
    """
    Return True if an OSRS inventory slot contains an item.
    Works reliably on BOTH transparent side panels AND classic opaque dark-brown stone panels.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return False

    b = slot_bgr[:, :, 0].astype(np.int16)
    g = slot_bgr[:, :, 1].astype(np.int16)
    r = slot_bgr[:, :, 2].astype(np.int16)
    scale_sq = max(0.45, float(ui_scale) ** 2)

    dark25 = int(np.count_nonzero((b < 25) & (g < 25) & (r < 25)))
    if dark25 >= max(12, int(round(18 * scale_sq))):
        edges = cv2.Canny(cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        edge_px = int(np.count_nonzero(edges))
        if edge_px >= max(65, int(round(105 * scale_sq))):
            return True

    med_b = float(np.median(b))
    med_g = float(np.median(g))
    med_r = float(np.median(r))
    if abs(med_b - 41) <= 12 and abs(med_g - 53) <= 12 and abs(med_r - 62) <= 12:
        fg = (np.abs(b - 41) > 15) | (np.abs(g - 53) > 15) | (np.abs(r - 62) > 15)
        return int(np.count_nonzero(fg)) >= max(45, int(round(80 * scale_sq)))

    return False


def _slot_has_stack_count(slot_bgr):
    """Return True if an inventory slot displays OSRS stack count digits (coins, runes, feathers, etc.)."""
    if slot_bgr is None or slot_bgr.size == 0:
        return False
    h, w = slot_bgr.shape[:2]
    tl = slot_bgr[:max(8, int(h * 0.40)), :max(10, int(w * 0.65))]
    b = tl[:, :, 0].astype(np.int16)
    g = tl[:, :, 1].astype(np.int16)
    r = tl[:, :, 2].astype(np.int16)
    yellow = (r >= 220) & (g >= 220) & (b <= 40)
    white = (r >= 235) & (g >= 235) & (b >= 235)
    green = (g >= 220) & (r <= 40) & (b <= 150)
    return int(np.count_nonzero(yellow | white | green)) >= 6


def is_raw_shrimps_slot(slot_bgr, ui_scale=1.0, threshold=0.72):
    """Return True if `slot_bgr` contains Raw shrimps (`images/raw_shrimps.png`)."""
    tmpl_bgr, tmpl_mask = _load_rgba_template(RAW_SHRIMPS_PATH, ui_scale=ui_scale)
    if tmpl_bgr is None:
        return False
    return _match_masked_template(slot_bgr, tmpl_bgr, tmpl_mask) >= threshold


def is_small_fishing_net_slot(slot_bgr, ui_scale=1.0, threshold=0.72):
    """Return True if `slot_bgr` contains a Small fishing net (`images/small_fishing_net.png`)."""
    tmpl_bgr, tmpl_mask = _load_rgba_template(SMALL_FISHING_NET_PATH, ui_scale=ui_scale)
    if tmpl_bgr is None:
        return False
    return _match_masked_template(slot_bgr, tmpl_bgr, tmpl_mask) >= threshold


def _extract_item_signature(slot_bgr):
    """Extract normalized (32x32 BGR, 32x32 gray) signature of an inventory item for sprite comparison."""
    h, w = slot_bgr.shape[:2]
    my = max(1, int(h * 0.08))
    mx = max(1, int(w * 0.08))
    crop = slot_bgr[my:max(my + 4, h - my), mx:max(mx + 4, w - mx)]
    bgr32 = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    gray32 = cv2.cvtColor(bgr32, cv2.COLOR_BGR2GRAY)
    return bgr32, gray32


def _sprites_match(sig_a, sig_b, corr_thresh=0.88, color_thresh=18.0):
    """Return True if two inventory slot signatures represent the same item sprite."""
    bgr_a, gray_a = sig_a
    bgr_b, gray_b = sig_b
    res = cv2.matchTemplate(gray_a, gray_b, cv2.TM_CCOEFF_NORMED)
    if float(res[0, 0]) < corr_thresh:
        return False
    color_diff = float(np.mean(np.abs(bgr_a.astype(np.float32) - bgr_b.astype(np.float32))))
    return color_diff <= color_thresh


def capture_inventory_occupancy(get_slots_fn, ui_scale=1.0, screen_bgr=None):
    """
    Capture the 28-slot inventory grid and return a dict:
      {(row, col): (is_occupied, click_box, slot_bgr)}
    """
    slots = get_slots_fn(zigzag=False, detect_hw_base=24, detect_hh_base=22)
    ux1 = max(0, min(s[2][0] for s in slots) - 4)
    uy1 = max(0, min(s[2][1] for s in slots) - 4)
    ux2 = max(s[2][2] for s in slots) + 4
    uy2 = max(s[2][3] for s in slots) + 4

    if screen_bgr is not None:
        sh, sw = screen_bgr.shape[:2]
        inv_bgr = screen_bgr[uy1:min(sh, uy2), ux1:min(sw, ux2)]
    else:
        shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
        inv_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    inner_hw = max(10, int(round(20 * ui_scale)))
    inner_hh = max(9, int(round(18 * ui_scale)))
    ih, iw = inv_bgr.shape[:2]

    state = {}
    for row, col, (dx1, dy1, dx2, dy2), click_box in slots:
        rx1 = max(0, dx1 - ux1)
        ry1 = max(0, dy1 - uy1)
        rx2 = min(iw, dx2 - ux1)
        ry2 = min(ih, dy2 - uy1)
        slot_bgr = inv_bgr[ry1:ry2, rx1:rx2]

        scx = (rx1 + rx2) // 2
        scy = (ry1 + ry2) // 2
        inner_bgr = inv_bgr[
            max(0, scy - inner_hh):min(ih, scy + inner_hh),
            max(0, scx - inner_hw):min(iw, scx + inner_hw),
        ]
        occ = _slot_is_occupied(inner_bgr, ui_scale=ui_scale)
        state[(row, col)] = (occ, click_box, slot_bgr.copy())
    return state


def _unlock_matching_preexisting_fish(inv_state, locked_slots, caught_fish_sigs, ui_scale=1.0):
    """
    Unlock any pre-existing non-stackable slots in `locked_slots` whose sprite matches
    Raw shrimps or a newly caught fish (e.g. Raw anchovies), while NEVER unlocking the
    Small fishing net or stackable items!
    """
    if not locked_slots:
        return 0
    to_unlock = []
    for rc in list(locked_slots):
        occ, _, slot_bgr = inv_state.get(rc, (False, None, None))
        if not occ or slot_bgr is None or _slot_has_stack_count(slot_bgr):
            continue
        if is_small_fishing_net_slot(slot_bgr, ui_scale=ui_scale):
            continue
        if is_raw_shrimps_slot(slot_bgr, ui_scale=ui_scale):
            to_unlock.append(rc)
            continue
        if caught_fish_sigs:
            sig = _extract_item_signature(slot_bgr)
            if any(_sprites_match(sig, fs, corr_thresh=0.88, color_thresh=18.0) for fs in caught_fish_sigs):
                to_unlock.append(rc)
    for rc in to_unlock:
        locked_slots.discard(rc)
    if to_unlock:
        print(f"[AutoFish] Unlocked {len(to_unlock)} pre-existing fish slot(s) for dropping.")
    return len(to_unlock)


def _unlock_dominant_full_inventory_fish(inv_state, locked_slots, ui_scale=1.0, min_cluster_size=8):
    """
    If F2 is started with a 28/28 full inventory, unlock any Raw shrimps slots AND any dominant
    cluster of >= `min_cluster_size` identical non-stackable fish slots (never touching the net!).
    """
    unlocked = _unlock_matching_preexisting_fish(inv_state, locked_slots, [], ui_scale=ui_scale)
    if len(locked_slots) < 28:
        return unlocked

    candidates = []
    for rc in sorted(locked_slots):
        occ, _, slot_bgr = inv_state.get(rc, (False, None, None))
        if (
            occ
            and slot_bgr is not None
            and not _slot_has_stack_count(slot_bgr)
            and not is_small_fishing_net_slot(slot_bgr, ui_scale=ui_scale)
        ):
            candidates.append((rc, _extract_item_signature(slot_bgr)))

    clusters = []
    for rc, sig in candidates:
        placed = False
        for cluster in clusters:
            if _sprites_match(sig, cluster[0][1], corr_thresh=0.90, color_thresh=15.0):
                cluster.append((rc, sig))
                placed = True
                break
        if not placed:
            clusters.append([(rc, sig)])

    for cluster in clusters:
        if len(cluster) >= min_cluster_size:
            for rc, _ in cluster:
                locked_slots.discard(rc)
                unlocked += 1
    if unlocked:
        print(
            f"[AutoFish] Full 28/28 inventory at start: unlocked {unlocked} fish slot(s) "
            f"(keeping {len(locked_slots)} gear/net/stack slots)."
        )
    return unlocked


def shift_drop_fish_slots(
    get_slots_fn,
    locked_slots,
    click_fn,
    ui_scale=1.0,
    ensure_inv_open_fn=None,
    caught_fish_sigs=None,
):
    """
    Ensure Inventory tab is open, learn any newly caught fish sprites (shrimps/anchovies/etc.),
    unlock any pre-existing fish slots (never the Small fishing net!), then hold Shift and
    rapidly click all fish slots in zigzag order.
    """
    global status_text
    if ensure_inv_open_fn is not None:
        if not ensure_inv_open_fn():
            print("[AutoFish] Could not open Inventory tab before dropping; skipping drop.")
            return 0
        time.sleep(random.uniform(0.06, 0.11))

    inv_state = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)

    # Learn sprites of newly caught fish in unlocked slots (e.g. raw shrimps & raw anchovies)
    if caught_fish_sigs is not None:
        for rc, (occ, _, slot_bgr) in inv_state.items():
            if (
                occ
                and rc not in locked_slots
                and slot_bgr is not None
                and not _slot_has_stack_count(slot_bgr)
                and not is_small_fishing_net_slot(slot_bgr, ui_scale=ui_scale)
            ):
                sig = _extract_item_signature(slot_bgr)
                if not any(_sprites_match(sig, s, corr_thresh=0.90, color_thresh=15.0) for s in caught_fish_sigs):
                    caught_fish_sigs.append(sig)
        _unlock_matching_preexisting_fish(inv_state, locked_slots, caught_fish_sigs, ui_scale=ui_scale)

    to_drop = []
    for row, col, _, click_box in get_slots_fn(zigzag=True, detect_hw_base=24, detect_hh_base=22):
        rc = (row, col)
        occ, _, slot_bgr = inv_state.get(rc, (False, click_box, None))
        if not occ:
            continue
        # Safety belt: NEVER drop the Small fishing net or stackable items!
        if slot_bgr is not None and (
            is_small_fishing_net_slot(slot_bgr, ui_scale=ui_scale) or _slot_has_stack_count(slot_bgr)
        ):
            locked_slots.add(rc)
            continue
        if rc in locked_slots:
            continue
        to_drop.append((row, col, click_box))

    if not to_drop:
        return 0

    status_text = f"DROPPING ({len(to_drop)})"
    print(f"[AutoFish] Inventory full -> Shift-dropping {len(to_drop)} fish slot(s) (preserving {len(locked_slots)} locked slots)...")

    pyautogui.keyDown("shift", _pause=False)
    time.sleep(random.uniform(0.035, 0.055))
    try:
        for idx, (row, col, click_box) in enumerate(to_drop):
            if not running:
                break
            if idx > 0:
                time.sleep(random.uniform(0.025, 0.045))
            click_fn(click_box)
    finally:
        time.sleep(random.uniform(0.03, 0.05))
        pyautogui.keyUp("shift", _pause=False)
        pyautogui.keyUp("shiftleft", _pause=False)

    time.sleep(random.uniform(0.18, 0.26))
    return len(to_drop)


# ---------------------------------------------------------------------------
# Main Shrimp Fishing + Power-Dropping Loop
# ---------------------------------------------------------------------------

def autofish_worker(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """
    Main Shrimp Fishing + Shift-Drop loop (toggled by F2):
      1. Opens the Inventory tab if needed and snapshots starting slots:
         - Locks your Small fishing net (`images/small_fishing_net.png`) and all starting gear/stackables.
         - Automatically unlocks any pre-existing Raw shrimps (`images/raw_shrimps.png`) so they get dropped too!
      2. Anchors:
         - Bottom-left chatbox for `"You cast out your net..."`, `"You catch some ..."`, and Fishing Level-Up dialogue.
         - Top XP counter bar (`images/xp_total_icon.png`) AND floating XP drop region (works even if XP bar is hidden!).
         - Optional RuneLite top-left Fishing plugin overlay (Green `"Fishing"` -> Red `"NOT fishing"` instant spot-moved detector).
      3. Locates your Bright Cyan Player Tile (#00FFFF) and all visible Shrimp/Net fishing spots
         (`images/fishing_spot_shrimp.png`, with cyan-tile fallback), and clicks the nearest spot!
      4. Monitors fishing with multi-signal confirmation (Game messages + XP bar + Floating XP drop + Inv +1)
         and adaptive 90%-confidence timeout (`compute_fish_timeout_90`).
         Immediately re-clicks if the spot moves or a Fishing Level-Up interrupts fishing.
      5. Whenever inventory reaches 28/28, Shift-drops all caught fish (shrimps, anchovies, etc.)
         in zigzag order and immediately resumes fishing!
    """
    global running, status_text
    status_text = "STARTING"
    ui_scale = get_ui_scale_fn()

    # 0. Ensure Inventory tab is open BEFORE snapshotting starting items
    if ensure_inv_open_fn is not None:
        if not ensure_inv_open_fn():
            print("[AutoFish] Warning: Could not verify Inventory tab is open. Please open your Inventory tab!")
        else:
            time.sleep(random.uniform(0.08, 0.14))

    # 1. Snapshot starting inventory slots (protect net & gear; unlock any pre-existing raw shrimps!)
    init_inv = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
    locked_slots = set()
    preexisting_shrimps = 0
    net_slot = None
    for rc, (occ, _, slot_bgr) in init_inv.items():
        if not occ:
            continue
        if slot_bgr is not None and is_small_fishing_net_slot(slot_bgr, ui_scale=ui_scale):
            net_slot = rc
            locked_slots.add(rc)
        elif slot_bgr is not None and not _slot_has_stack_count(slot_bgr) and is_raw_shrimps_slot(slot_bgr, ui_scale=ui_scale):
            preexisting_shrimps += 1
        else:
            locked_slots.add(rc)

    caught_fish_sigs = []

    if len(locked_slots) >= 28:
        unlocked = _unlock_dominant_full_inventory_fish(init_inv, locked_slots, ui_scale=ui_scale, min_cluster_size=8)
        if unlocked == 0:
            print("[AutoFish] Warning: Inventory is 28/28 full with no obvious fish cluster; free at least 1 slot.")
    else:
        print(
            f"[AutoFish] Locked {len(locked_slots)} gear/tool slots "
            f"(net={net_slot}, pre-existing shrimps={preexisting_shrimps}, free/fish slots={28 - len(locked_slots)})."
        )

    last_tile_box = None
    blacklist = []
    xp_bar_info = None
    chat_info = None
    hud_box = None
    fish_intervals = deque(maxlen=20)

    while running:
        try:
            ui_scale = get_ui_scale_fn()
            panel_left = get_panel_left_fn()

            # Check inventory fullness first (always ensure Inventory tab is open)
            if len(locked_slots) < 28:
                inv_tab_ok = True
                if is_inv_open_fn is not None and not is_inv_open_fn():
                    inv_tab_ok = bool(ensure_inv_open_fn()) if ensure_inv_open_fn is not None else False
                    if inv_tab_ok:
                        time.sleep(random.uniform(0.06, 0.10))

                if inv_tab_ok:
                    inv_now = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                    occupied_count = sum(1 for occ, _, _ in inv_now.values() if occ)

                    # Learn newly caught fish sprites (e.g. raw shrimps, raw anchovies) as soon as they appear
                    for rc, (occ, _, slot_bgr) in inv_now.items():
                        if (
                            occ
                            and rc not in locked_slots
                            and slot_bgr is not None
                            and not _slot_has_stack_count(slot_bgr)
                            and not is_small_fishing_net_slot(slot_bgr, ui_scale=ui_scale)
                        ):
                            sig = _extract_item_signature(slot_bgr)
                            if not any(_sprites_match(sig, s, corr_thresh=0.90, color_thresh=15.0) for s in caught_fish_sigs):
                                caught_fish_sigs.append(sig)
                                _unlock_matching_preexisting_fish(inv_now, locked_slots, caught_fish_sigs, ui_scale=ui_scale)

                    if occupied_count >= 28:
                        dropped = shift_drop_fish_slots(
                            get_slots_fn=get_slots_fn,
                            locked_slots=locked_slots,
                            click_fn=click_fn,
                            ui_scale=ui_scale,
                            ensure_inv_open_fn=ensure_inv_open_fn,
                            caught_fish_sigs=caught_fish_sigs,
                        )
                        if not running:
                            break
                        inv_now = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                        occupied_count = sum(1 for occ, _, _ in inv_now.values() if occ)
                        print(f"[AutoFish] Dropped {dropped} fish (inv={occupied_count}/28) -> resuming fishing.")
                        if dropped == 0:
                            time.sleep(1.5)
                            continue
                else:
                    occupied_count = None
            else:
                occupied_count = None

            # Capture full screen to locate player tile, XP bar, chatbox, and nearest shrimp fishing spot
            shot = pyautogui.screenshot()
            screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
            sh, sw = screen_bgr.shape[:2]

            if xp_bar_info is None:
                xp_bar_info = locate_xp_counter_bar(screen_bgr, ui_scale=ui_scale)
                if xp_bar_info is not None:
                    print(f"[AutoFish] Anchored XP counter bar at {xp_bar_info['icon_box']} for Fishing XP detection.")

            if chat_info is None:
                cand_chat = locate_chatbox_bounds(screen_bgr, panel_left=panel_left)
                if cand_chat is not None and (cand_chat["box"][3] - cand_chat["box"][1]) <= int(round(200 * ui_scale)):
                    chat_info = cand_chat
                    print(f"[AutoFish] Anchored chatbox at {chat_info['box']} for 'You cast out your net...' & 'You catch some...' detection.")

            # Dynamically anchor RuneLite's top-left Fishing plugin overlay ("Fishing" green / "NOT fishing" red)
            if hud_box is None:
                hud_found = locate_runelite_fishing_hud(
                    screen_bgr, panel_left=panel_left, chat_info=chat_info, ui_scale=ui_scale
                )
                if hud_found is not None:
                    hud_box = hud_found["box"]
                    print(f"[AutoFish] Anchored RuneLite Fishing HUD at {hud_box} (state={hud_found['state']!r}).")

            fish_drop_boxes = (
                [xp_bar_info["drop_column"]]
                if xp_bar_info is not None
                else _get_fallback_xp_drop_boxes(sw, sh, panel_left, ui_scale=ui_scale)
            )

            tile_box, found_fresh = _get_player_tile_with_fallback(screen_bgr, panel_left, last_tile_box)
            if found_fresh:
                last_tile_box = tile_box

            # Snapshot XP bar digits, floating XP icon/text, and chatbox BEFORE clicking/monitoring
            prev_digits_mask = (
                _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                if xp_bar_info is not None
                else None
            )
            prev_fish_icon_y = None
            for box in fish_drop_boxes:
                m = detect_fishing_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
                if m is not None:
                    prev_fish_icon_y = m[2]
                    break
            _, _, prev_floating_blobs = _poll_rising_floating_xp_drop(fish_drop_boxes, [], ui_scale=ui_scale)

            prev_chat_state = _snapshot_chatbox_state(chat_info) if chat_info is not None else None
            prev_blue_px = prev_chat_state["total_blue_px"] if prev_chat_state is not None else 0
            prev_cb_blue_px = prev_chat_state["center_bottom_blue_px"] if prev_chat_state is not None else 0

            # If RuneLite Fishing HUD ALREADY shows green "Fishing", stay fishing instead of interrupting!
            already_fishing = (
                hud_box is not None
                and read_runelite_fishing_hud(hud_box, screen_bgr=screen_bgr, ui_scale=ui_scale) == "fishing"
            )
            inv_label = f"{occupied_count}/28" if occupied_count is not None else "?/28"

            if already_fishing:
                target = None
                tx, ty = int((tile_box[0] + tile_box[2]) / 2), int((tile_box[1] + tile_box[3]) / 2)
                dist_to_spot = 0.0
                status_text = f"FISH ({inv_label})"
                print(f"[AutoFish] RuneLite HUD already shows green 'Fishing' -> staying at spot (inv={inv_label}).")
            else:
                # Prune expired blacklist entries
                now = time.time()
                blacklist = [(bx, by, exp) for (bx, by, exp) in blacklist if exp > now]

                spots = detect_shrimp_fishing_spots(
                    screen_bgr,
                    tile_box,
                    panel_left=panel_left,
                    ui_scale=ui_scale,
                    blacklist=blacklist,
                )
                if not spots and blacklist:
                    blacklist.clear()
                    spots = detect_shrimp_fishing_spots(
                        screen_bgr,
                        tile_box,
                        panel_left=panel_left,
                        ui_scale=ui_scale,
                        blacklist=None,
                    )

                if not spots:
                    status_text = "WAIT SPOT"
                    time.sleep(0.35)
                    continue

                # Click the nearest shrimp fishing spot!
                target = spots[0]
                tx, ty = target["center"]
                dist_to_spot = target["dist_tiles"]
                status_text = f"WALK SPOT ({inv_label})"
                click_fn(target["click_box"])
                print(
                    f"[AutoFish] Clicking nearest shrimp spot ({target['source']}) at ({tx},{ty}) "
                    f"dist={dist_to_spot:.1f}t conf={target['score']:.3f} (inv={inv_label})"
                )

            # Two-Phase Fishing Monitor:
            #   Phase 1 (Walking -> Casting net):
            #     Gives a generous multi-tick grace period (6.0s..14.0s, >= 10 OSRS ticks) for the
            #     player to path around the coastline before any walk timeout can fire.
            #     As soon as RuneLite HUD turns green "Fishing" (or chat prints "You cast out your net..."),
            #     transitions immediately into Phase 2!
            #   Phase 2 (Actively Fishing):
            #     Primary truth when RuneLite Fishing HUD is anchored:
            #       - Stays patiently fishing as long as HUD shows green "Fishing"!
            #       - Logs every XP drop, game message ("You catch some..."), and inventory count.
            #       - Breaks immediately at 28/28 (Shift-drop!), on Fishing Level-Up, or when RuneLite
            #         HUD switches from green "Fishing" -> red "NOT fishing" for 3 consecutive checks (~0.75s).
            cast_start = time.time()
            last_progress_time = cast_start
            last_spot_check = cast_start
            last_inv_poll = cast_start
            last_hud_poll = 0.0
            casting = already_fishing
            gained_any_fish = False
            saw_hud_fishing = already_fishing
            last_hud_state = "fishing" if already_fishing else None
            hud_not_fishing_streak = 0
            hud_missing_streak = 0
            spot_vanished_streak = 0
            last_occ = occupied_count if occupied_count is not None else 0
            digits_changed_streak = 0
            fish_icon_absent_frames = 0 if prev_fish_icon_y is not None else 2
            last_xp_event_time = 0.0

            # Generous multi-tick walk-and-cast grace period (min 6.0s = 10 OSRS ticks, up to 14.0s for far spots)
            walk_timeout = min(14.0, max(6.0, 4.2 + dist_to_spot * 0.85))
            fish_per_catch_timeout, est_mean, est_p = compute_fish_timeout_90(fish_intervals, confidence=0.90)
            hard_max_cycle = 240.0
            time.sleep(random.uniform(0.35, 0.45))

            while running:
                now = time.time()
                if (now - cast_start) >= hard_max_cycle:
                    break

                fish_caught_reason = None
                leveled_up = False

                # --- Signal A: Chatbox ("You cast out your net..." / "You catch some ..." / Level-Up) ---
                if chat_info is not None and prev_chat_state is not None:
                    cur_chat = _snapshot_chatbox_state(chat_info)
                    if cur_chat is not None:
                        scale_sq = max(0.45, float(ui_scale) ** 2)
                        min_lvl_total = int(round(200 * scale_sq))
                        min_lvl_cb = int(round(45 * scale_sq))
                        is_levelup_now = (
                            cur_chat["total_blue_px"] >= max(min_lvl_total, prev_blue_px + int(round(140 * scale_sq)))
                            and cur_chat["center_bottom_blue_px"] >= min_lvl_cb
                            and prev_cb_blue_px < min_lvl_cb
                        )
                        if is_levelup_now:
                            fish_caught_reason = (
                                f"fishing_levelup (blue={cur_chat['total_blue_px']}px, "
                                f"cb={cur_chat['center_bottom_blue_px']}px)"
                            )
                            leveled_up = True
                            prev_chat_state = cur_chat
                            prev_blue_px = cur_chat["total_blue_px"]
                            prev_cb_blue_px = cur_chat["center_bottom_blue_px"]
                        else:
                            # Compare full chatbox ink mask so even 3+ consecutive identical
                            # "You catch some raw shrimps." lines still register as a scroll!
                            prev_full = prev_chat_state["full_ink_mask"]
                            cur_full = cur_chat["full_ink_mask"]
                            full_diff = (
                                int(np.count_nonzero(cur_full != prev_full))
                                if cur_full.shape == prev_full.shape
                                else 999
                            )
                            if full_diff >= 35:
                                kind = classify_fishing_chat_line(cur_chat["line_gray"], ui_scale=ui_scale)
                                if kind is None:
                                    # Check second-to-last line in case 2 messages printed in one tick
                                    prev_line_kind = classify_fishing_chat_line(cur_chat["prev_line_gray"], ui_scale=ui_scale)
                                    old_bot_kind = classify_fishing_chat_line(prev_chat_state["line_gray"], ui_scale=ui_scale)
                                    if prev_line_kind == "catch_fish" and old_bot_kind != "catch_fish":
                                        kind = "catch_fish"

                                if kind == "cast_net" and not casting:
                                    casting = True
                                    stopped_since = None
                                    last_progress_time = now
                                    prev_chat_state = cur_chat
                                    prev_blue_px = cur_chat["total_blue_px"]
                                    prev_cb_blue_px = cur_chat["center_bottom_blue_px"]
                                    status_text = f"FISH ({last_occ}/28)"
                                    print(
                                        f"[AutoFish] Chat: 'You cast out your net...' -> waiting for fish/XP "
                                        f"(mean={est_mean:.1f}s, t90={fish_per_catch_timeout:.1f}s)"
                                    )
                                elif kind == "catch_fish":
                                    fish_caught_reason = "chat_you_catch_some"
                                    prev_chat_state = cur_chat
                                    prev_blue_px = cur_chat["total_blue_px"]
                                    prev_cb_blue_px = cur_chat["center_bottom_blue_px"]

                # --- Signal B: XP Counter Bar white digits changed ---
                if fish_caught_reason is None and xp_bar_info is not None and prev_digits_mask is not None:
                    cur_mask = _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                    if cur_mask.shape == prev_digits_mask.shape:
                        diff_px = int(np.count_nonzero(cur_mask != prev_digits_mask))
                        if diff_px >= 6:
                            digits_changed_streak += 1
                            if digits_changed_streak >= 2:
                                fish_caught_reason = f"xp_bar_changed (diff={diff_px}px)"
                                prev_digits_mask = cur_mask
                                digits_changed_streak = 0
                                last_xp_event_time = now
                        else:
                            digits_changed_streak = 0

                # --- Signal C: Floating Fishing XP Drop (exact icon if present, OR rising white XP number) ---
                if fish_caught_reason is None and (now - last_xp_event_time) >= 1.1:
                    found_icon_y = None
                    for box in fish_drop_boxes:
                        m = detect_fishing_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
                        if m is not None:
                            found_icon_y = m[2]
                            break
                    if found_icon_y is None:
                        fish_icon_absent_frames += 1
                        if fish_icon_absent_frames >= 2:
                            prev_fish_icon_y = None
                    else:
                        fish_icon_absent_frames = 0
                        if prev_fish_icon_y is None or found_icon_y > prev_fish_icon_y + 18:
                            fish_caught_reason = f"fishing_xp_icon (y={found_icon_y})"
                            last_xp_event_time = now
                        prev_fish_icon_y = found_icon_y

                    if fish_caught_reason is None:
                        got_float, float_info, prev_floating_blobs = _poll_rising_floating_xp_drop(
                            fish_drop_boxes, prev_floating_blobs, ui_scale=ui_scale
                        )
                        if got_float:
                            fish_caught_reason = float_info
                            last_xp_event_time = now

                # --- Signal D: Inventory +1 occupied slot (also catches 28/28 full instantly!) ---
                cur_occ = last_occ
                if (now - last_inv_poll) >= 0.22:
                    last_inv_poll = now
                    if is_inv_open_fn is None or is_inv_open_fn():
                        inv_poll = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                        cur_occ = sum(1 for occ, _, _ in inv_poll.values() if occ)
                        if cur_occ >= 28:
                            print("[AutoFish] Inventory reached 28/28! Starting Shift-drop...")
                            break
                        if cur_occ > last_occ and fish_caught_reason is None:
                            fish_caught_reason = f"inv_gained ({last_occ}->{cur_occ})"

                # --- Handle Fish Caught! ---
                if fish_caught_reason is not None:
                    if casting:
                        fish_dt = max(1.5, min(40.0, now - last_progress_time))
                        fish_intervals.append(fish_dt)
                        fish_per_catch_timeout, est_mean, est_p = compute_fish_timeout_90(fish_intervals, confidence=0.90)
                    gained_any_fish = True
                    casting = True
                    stopped_since = None
                    spot_vanished_streak = 0
                    last_progress_time = now

                    if cur_occ > last_occ:
                        last_occ = cur_occ
                    else:
                        time.sleep(0.16)
                        if is_inv_open_fn is None or is_inv_open_fn():
                            inv_chk = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                            last_occ = sum(1 for occ, _, _ in inv_chk.values() if occ)

                    status_text = f"FISH ({last_occ}/28)"
                    print(
                        f"[AutoFish] Fish caught! ({fish_caught_reason}, inv={last_occ}/28, "
                        f"mean={est_mean:.1f}s, p={est_p*100:.0f}%, t90={fish_per_catch_timeout:.1f}s)"
                    )

                    if last_occ >= 28:
                        print("[AutoFish] Inventory reached 28/28! Starting Shift-drop...")
                        break

                    # Fishing Level-Up interrupts fishing in OSRS -> break immediately to re-click the spot!
                    if leveled_up:
                        print("[AutoFish] Fishing Level-Up detected -> re-clicking fishing spot immediately.")
                        time.sleep(random.uniform(0.25, 0.40))
                        break

                    # Refresh XP bar & chatbox baselines for detecting the next fish at this same spot
                    if xp_bar_info is not None:
                        prev_digits_mask = _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                        digits_changed_streak = 0
                    if chat_info is not None:
                        ref_chat = _snapshot_chatbox_state(chat_info)
                        if ref_chat is not None:
                            prev_chat_state = ref_chat
                            prev_blue_px = ref_chat["total_blue_px"]
                            prev_cb_blue_px = ref_chat["center_bottom_blue_px"]
                    continue

                # --- Signal E: RuneLite Fishing Plugin Overlay (Green "Fishing" / Red "NOT fishing") ---
                if (now - last_hud_poll) >= 0.22:
                    last_hud_poll = now
                    if hud_box is not None:
                        hud_state = read_runelite_fishing_hud(hud_box, ui_scale=ui_scale)
                        if hud_state is None:
                            hud_missing_streak += 1
                            # If the user moved the RuneLite window/overlay, re-anchor automatically
                            if hud_missing_streak >= 8:
                                hud_box = None
                                hud_missing_streak = 0
                        else:
                            hud_missing_streak = 0
                    else:
                        hud_state = None

                    last_hud_state = hud_state
                    if hud_state == "fishing":
                        saw_hud_fishing = True
                        hud_not_fishing_streak = 0
                        spot_vanished_streak = 0
                        if not casting:
                            casting = True
                            last_progress_time = now
                            status_text = f"FISH ({last_occ}/28)"
                            print(f"[AutoFish] RuneLite HUD: GREEN 'Fishing' -> actively fishing (inv={last_occ}/28)")
                    elif hud_state == "not_fishing":
                        # Only treat RED "NOT fishing" as spot-moved AFTER we already saw GREEN "Fishing",
                        # OR once the multi-tick walk grace period has passed (so walking around the shore is never interrupted!)
                        if saw_hud_fishing:
                            hud_not_fishing_streak += 1
                            if hud_not_fishing_streak >= 3:
                                print("[AutoFish] RuneLite HUD: RED 'NOT fishing' (spot moved or interrupted) -> clicking next spot!")
                                break
                        elif casting and (now - cast_start) >= walk_timeout:
                            hud_not_fishing_streak += 1
                            if hud_not_fishing_streak >= 3:
                                print("[AutoFish] RuneLite HUD: RED 'NOT fishing' after walk grace -> rescanning spots!")
                                break

                # --- Periodic Spot-Still-Beside-Us Fallback (ONLY when RuneLite Fishing HUD is not available) ---
                if (
                    hud_box is None
                    and casting
                    and (now - last_spot_check) >= 2.0
                    and (now - last_progress_time) >= 3.0
                ):
                    last_spot_check = now
                    chk_shot = pyautogui.screenshot()
                    chk_bgr = cv2.cvtColor(np.array(chk_shot), cv2.COLOR_RGB2BGR)
                    chk_tile, found_fresh = _get_player_tile_with_fallback(chk_bgr, panel_left, last_tile_box)
                    if found_fresh:
                        last_tile_box = chk_tile
                    if has_fishing_spot_near_player(chk_bgr, chk_tile, panel_left=panel_left, ui_scale=ui_scale):
                        spot_vanished_streak = 0
                    else:
                        spot_vanished_streak += 1
                        if spot_vanished_streak >= 2:
                            print("[AutoFish] Fishing spot beside player vanished (moved) -> clicking next nearest spot.")
                            break

                # --- Phase-aware timeout ---
                # When RuneLite HUD actively shows GREEN "Fishing", NEVER prematurely time out on a slow catch roll!
                elapsed_since_progress = now - last_progress_time
                if not casting:
                    if (now - cast_start) >= walk_timeout:
                        if target is not None:
                            blacklist.append((tx, ty, now + 6.0))
                        print(
                            f"[AutoFish] Did not start fishing after {walk_timeout:.1f}s walk grace -> "
                            f"rescanning spots."
                        )
                        break
                elif last_hud_state != "fishing" and elapsed_since_progress >= fish_per_catch_timeout:
                    print(
                        f"[AutoFish] Fish wait reached 90%-catch-chance timeout "
                        f"({elapsed_since_progress:.1f}s / t90={fish_per_catch_timeout:.1f}s, p={est_p*100:.0f}%) -> rescanning spots."
                    )
                    break

                time.sleep(0.10)

        except pyautogui.FailSafeException:
            print("[AutoFish] PyAutoGUI fail-safe triggered (mouse in corner). Stopping.")
            running = False
            break
        except Exception as exc:
            print(f"[AutoFish] Error in loop: {exc}")
            time.sleep(0.25)

    status_text = "OFF"
    print("[AutoFish] Stopped.")


def toggle_autofish(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """Start or stop the F2 auto-fishing worker thread."""
    global running, worker_thread, status_text
    if not running:
        running = True
        status_text = "STARTING"
        worker_thread = threading.Thread(
            target=autofish_worker,
            args=(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn, is_inv_open_fn, ensure_inv_open_fn),
            daemon=True,
        )
        worker_thread.start()
        print("[AutoFish] STARTED! Press F2 again to stop.")
    else:
        running = False
        status_text = "OFF"
        print("[AutoFish] Stopping...")
