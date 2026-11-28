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

# Woodcutting + Firemaking mode:
#   "auto"   -> Chop nearest standing trees & use longest straight-line firemaking runway
#   "marked" -> Chop trees nearest to Green (#00FF00) marked tiles, start Firemaking on Red (#FF0000)
#               marked tiles, and walk back to the Green tiles after Firemaking!
mode = "auto"


def compute_chop_timeout_90(log_intervals, confidence=0.90, roll_sec=2.4, prior_mean=5.5, prior_weight=3):
    """
    Compute an adaptive per-log woodcutting timeout based on the exact OSRS 4-tick (2.4s)
    geometric chop-roll model such that P(at least 1 log chopped within timeout) >= `confidence` (90%):

      1. Bayesian-smoothed mean inter-log duration:
           mean_sec = (prior_weight * prior_mean + sum(log_intervals)) / (prior_weight + len(log_intervals))
      2. Estimated per-4-tick success probability:
           p_roll = clip(roll_sec / mean_sec, 0.06, 0.92)
      3. Exact rolls needed for 90% cumulative probability:
           1 - (1 - p_roll)^k = confidence  =>  k = ln(1 - confidence) / ln(1 - p_roll)
      4. Timeout in seconds (+ 1 OSRS tick 0.6s tick-alignment buffer):
           timeout = clip(k * roll_sec + 0.6, 4.8, 45.0)

    Automatically adapts to any Woodcutting level, axe tier, and tree type (Normal/Oak/Willow/Yew/Magic)!
    Returns (timeout_sec, mean_sec, p_roll).
    """
    n = len(log_intervals)
    mean_sec = (prior_weight * float(prior_mean) + float(sum(log_intervals))) / float(prior_weight + n)
    p_roll = max(0.06, min(0.92, float(roll_sec) / max(1.2, mean_sec)))
    k_rolls = math.log(1.0 - float(confidence)) / math.log(1.0 - p_roll)
    timeout_sec = max(4.8, min(45.0, k_rolls * float(roll_sec) + 0.6))
    return timeout_sec, mean_sec, p_roll


def toggle_mode():
    """Toggle Woodcut+FM mode between 'auto' and 'marked' (Green trees + Red fire start tiles)."""
    global mode
    mode = "marked" if mode == "auto" else "auto"
    label = "MARKED (Green trees -> Red fire starts -> Return)" if mode == "marked" else "AUTO (Nearest trees + Best fireline)"
    print(f"[AutoWoodcut] Mode switched to: {label}")
    return mode

TINDERBOX_TEMPLATE_PATH = os.path.join("images", "tinderbox.png")
LOGS_TEMPLATE_PATH = os.path.join("images", "logs.png")
AXE_SILHOUETTE_PATH = os.path.join("images", "axe_silhouette.png")
FM_XP_ICON_PATH = os.path.join("images", "fm_xp_icon.png")
WC_XP_ICON_PATH = os.path.join("images", "wc_xp_icon.png")
XP_TOTAL_ICON_PATH = os.path.join("images", "xp_total_icon.png")
CHAT_YOU_SWING_PATH = os.path.join("images", "chat_you_swing.png")
CHAT_YOU_GET_SOME_PATH = os.path.join("images", "chat_you_get_some.png")
CHAT_LOGS_SUFFIX_PATH = os.path.join("images", "chat_logs_suffix.png")
CHAT_FIRE_CATCHES_PATH = os.path.join("images", "chat_fire_catches.png")
CHAT_CANT_LIGHT_FIRE_PATH = os.path.join("images", "chat_cant_light_fire.png")

_template_cache = {}
_gray_template_cache = {}


def _load_gray_template(path, ui_scale=1.0):
    """Load a grayscale template (e.g. chatbox text snippet) resized to `ui_scale`."""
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
    Load an RGBA sprite template (BGR + alpha interior/outline mask) and resize to `ui_scale`.
    Returns (tmpl_bgr, mask_u8) or (None, None).
    """
    scale_key = round(float(ui_scale), 2)
    cache_key = (path, scale_key)
    if cache_key in _template_cache:
        return _template_cache[cache_key]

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

    _template_cache[cache_key] = (bgr, mask)
    return bgr, mask


def locate_player_tile(screen_bgr, panel_left=1400):
    """
    Locate the RuneLite cyan true-tile / player-tile border (#00FFFF) in the 3D game viewport.
    Supports normal and zoomed-out camera distances (tile sizes 24..260px).
    Returns (x1, y1, x2, y2) or None.
    """
    sh, sw = screen_bgr.shape[:2]
    vx1 = 100
    vy1 = 70
    vx2 = min(sw - 40, max(500, int(panel_left) - 10))
    vy2 = max(vy1 + 100, sh - 100)

    roi = screen_bgr[vy1:vy2, vx1:vx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    cyan_mask = ((b >= 200) & (g >= 200) & (r <= 50) & (np.abs(b - g) <= 28)).astype(np.uint8)
    kernel = np.ones((7, 7), dtype=np.uint8)
    closed = cv2.morphologyEx(cyan_mask, cv2.MORPH_CLOSE, kernel)

    num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    best_tile = None
    best_area = 0

    for i in range(1, num):
        tx, ty, tw, th, area = stats[i]
        if 24 <= tw <= 260 and 22 <= th <= 260 and area >= 80:
            aspect = tw / float(max(1, th))
            if 0.55 <= aspect <= 1.75 and area > best_area:
                best_area = area
                best_tile = (vx1 + int(tx), vy1 + int(ty), vx1 + int(tx + tw), vy1 + int(ty + th))

    return best_tile


def slot_is_occupied(slot_bgr, ui_scale=1.0):
    """
    Return True if an OSRS inventory slot contains an item.
    Works reliably on BOTH transparent side panels (where empty slots show grass/walls/fences behind them)
    AND classic opaque dark-brown stone inventory panels.

    Every OSRS item sprite has a crisp 1px pure-black silhouette border (B,G,R < 25) and strong internal edges,
    whereas empty slots (transparent or opaque) have 0 pure-black outline pixels.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return False

    b = slot_bgr[:, :, 0].astype(np.int16)
    g = slot_bgr[:, :, 1].astype(np.int16)
    r = slot_bgr[:, :, 2].astype(np.int16)

    scale_sq = max(0.45, float(ui_scale) ** 2)

    # 1. Pure-black OSRS 1px item outline + edge energy (works on BOTH transparent and opaque panels)
    dark25 = int(np.count_nonzero((b < 25) & (g < 25) & (r < 25)))
    if dark25 >= max(12, int(round(18 * scale_sq))):
        edges = cv2.Canny(cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        edge_px = int(np.count_nonzero(edges))
        if edge_px >= max(65, int(round(105 * scale_sq))):
            return True

    # 2. Fallback for opaque brown-stone inventory (~BGR 41, 53, 62)
    med_b = float(np.median(b))
    med_g = float(np.median(g))
    med_r = float(np.median(r))
    if abs(med_b - 41) <= 12 and abs(med_g - 53) <= 12 and abs(med_r - 62) <= 12:
        fg = (np.abs(b - 41) > 15) | (np.abs(g - 53) > 15) | (np.abs(r - 62) > 15)
        return int(np.count_nonzero(fg)) >= max(45, int(round(80 * scale_sq)))

    return False


def match_masked_template_in_slot(slot_bgr, tmpl_bgr, mask):
    """
    Match an opaque-interior masked OSRS item template inside an inventory slot patch.
    Immune to transparent inventory background variations.
    Returns float confidence score (or -1.0 if invalid).
    """
    if slot_bgr is None or tmpl_bgr is None or mask is None:
        return -1.0
    sh, sw = slot_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]
    if sh < th or sw < tw:
        pad_y = max(0, (th - sh + 1) // 2 + 1)
        pad_x = max(0, (tw - sw + 1) // 2 + 1)
        slot_bgr = cv2.copyMakeBorder(slot_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(slot_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    return float(res.max())


def capture_inventory_state(get_slots_fn, ui_scale=1.0, screen_bgr=None):
    """
    Capture the 28-slot inventory grid (either from a provided full `screen_bgr` or a fresh
    single region screenshot) and return a dict:
      {(row, col): {"occupied": bool, "click_box": (x1,y1,x2,y2), "detect_box": (x1,y1,x2,y2), "bgr": ndarray}}
    """
    slots = get_slots_fn(zigzag=False, detect_hw_base=26, detect_hh_base=24)
    ux1 = max(0, min(s[2][0] for s in slots) - 2)
    uy1 = max(0, min(s[2][1] for s in slots) - 2)
    ux2 = max(s[2][2] for s in slots) + 2
    uy2 = max(s[2][3] for s in slots) + 2

    if screen_bgr is not None:
        sh, sw = screen_bgr.shape[:2]
        inv_bgr = screen_bgr[uy1:min(sh, uy2), ux1:min(sw, ux2)]
    else:
        shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
        inv_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    inner_hw = max(10, int(round(20 * ui_scale)))
    inner_hh = max(9, int(round(18 * ui_scale)))

    state = {}
    ih, iw = inv_bgr.shape[:2]
    for row, col, detect_box, click_box in slots:
        dx1, dy1, dx2, dy2 = detect_box
        rx1 = max(0, dx1 - ux1)
        ry1 = max(0, dy1 - uy1)
        rx2 = min(iw, dx2 - ux1)
        ry2 = min(ih, dy2 - uy1)
        slot_bgr = inv_bgr[ry1:ry2, rx1:rx2]

        scx = (rx1 + rx2) // 2
        scy = (ry1 + ry2) // 2
        ix1 = max(0, scx - inner_hw)
        iy1 = max(0, scy - inner_hh)
        ix2 = min(iw, scx + inner_hw)
        iy2 = min(ih, scy + inner_hh)
        inner_bgr = inv_bgr[iy1:iy2, ix1:ix2]

        occ = slot_is_occupied(inner_bgr, ui_scale=ui_scale)
        state[(row, col)] = {
            "occupied": occ,
            "click_box": click_box,
            "detect_box": detect_box,
            "bgr": slot_bgr.copy(),
        }
    return state


def find_tinderbox_slot(inv_state, ui_scale=1.0, threshold=0.72):
    """Find the inventory slot containing the Tinderbox via masked RGBA template matching."""
    tb_bgr, tb_mask = _load_rgba_template(TINDERBOX_TEMPLATE_PATH, ui_scale=ui_scale)
    if tb_bgr is None:
        return None

    best = None
    best_score = threshold
    for rc, info in inv_state.items():
        if not info["occupied"]:
            continue
        score = match_masked_template_in_slot(info["bgr"], tb_bgr, tb_mask)
        if score >= best_score:
            best_score = score
            best = (rc, info["click_box"], score)
    return best


def _extract_item_silhouette(slot_bgr):
    """
    Extract the binary silhouette mask (filled interior + 1px black outline) of an OSRS item
    in an inventory slot patch. Immune to both item color tier (e.g. Bronze..Dragon axe,
    Normal..Magic logs) and transparent inventory backgrounds.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return None
    b = slot_bgr[:, :, 0]
    g = slot_bgr[:, :, 1]
    r = slot_bgr[:, :, 2]
    outline = ((b < 38) & (g < 38) & (r < 38)).astype(np.uint8) * 255
    closed = cv2.dilate(outline, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best_c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best_c) < 80:
        return None
    filled = np.zeros_like(outline)
    cv2.drawContours(filled, [best_c], -1, 255, thickness=cv2.FILLED)
    return cv2.erode(filled, np.ones((3, 3), np.uint8), iterations=1)


def _match_silhouette(slot_mask, tmpl_mask):
    """Match a binary silhouette template against an extracted item silhouette. Returns float score."""
    if slot_mask is None or tmpl_mask is None:
        return -1.0
    sh, sw = slot_mask.shape[:2]
    th, tw = tmpl_mask.shape[:2]
    if sh < th or sw < tw:
        pad_y = max(0, (th - sh + 1) // 2 + 1)
        pad_x = max(0, (tw - sw + 1) // 2 + 1)
        slot_mask = cv2.copyMakeBorder(slot_mask, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    res = cv2.matchTemplate(slot_mask, tmpl_mask, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    return float(res.max())


def is_axe_slot(slot_bgr, ui_scale=1.0, threshold=0.78):
    """
    Return True if `slot_bgr` contains ANY OSRS axe (Bronze, Iron, Steel, Black, Mithril,
    Adamant, Rune, Dragon, etc.) by matching the universal OSRS axe silhouette (`images/axe_silhouette.png`).
    Prevents Firemaking from EVER clicking Tinderbox on an axe even if you equip/swap axes mid-session!
    """
    axe_tmpl = _load_gray_template(AXE_SILHOUETTE_PATH, ui_scale=ui_scale)
    if axe_tmpl is None:
        return False
    axe_bin = (axe_tmpl > 127).astype(np.uint8) * 255
    slot_mask = _extract_item_silhouette(slot_bgr)
    return _match_silhouette(slot_mask, axe_bin) >= threshold


def classify_log_tier(slot_bgr, ui_scale=1.0, color_threshold=0.72, sil_threshold=0.82):
    """
    Classify whether `slot_bgr` contains burnable OSRS logs:
      - Returns "regular" if it matches regular Logs by color+mask (`images/logs.png`) AND close wood hue/brightness
      - Returns "special" if it matches the universal 3-log bundle silhouette (Oak/Willow/Teak/Maple/Yew/Magic)
      - Returns None if it is an axe or any non-log item.
    """
    if is_axe_slot(slot_bgr, ui_scale=ui_scale):
        return None
    lg_bgr, lg_mask = _load_rgba_template(LOGS_TEMPLATE_PATH, ui_scale=ui_scale)
    if lg_bgr is None:
        return None

    sh, sw = slot_bgr.shape[:2]
    th, tw = lg_bgr.shape[:2]
    sbgr = slot_bgr
    if sh < th or sw < tw:
        pad_y = max(0, (th - sh + 1) // 2 + 1)
        pad_x = max(0, (tw - sw + 1) // 2 + 1)
        sbgr = cv2.copyMakeBorder(slot_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)

    res = cv2.matchTemplate(sbgr, lg_bgr, cv2.TM_CCOEFF_NORMED, mask=lg_mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) >= color_threshold:
        mx, my = int(max_loc[0]), int(max_loc[1])
        sub = sbgr[my:my + th, mx:mx + tw]
        mae = float(np.mean(np.abs(sub[lg_mask > 0].astype(np.float32) - lg_bgr[lg_mask > 0].astype(np.float32))))
        if mae <= 14.0:
            return "regular"
        return "special"

    slot_mask = _extract_item_silhouette(slot_bgr)
    if _match_silhouette(slot_mask, lg_mask) >= sil_threshold:
        return "special"
    return None


def is_logs_slot(slot_bgr, ui_scale=1.0, threshold=0.72):
    """
    Return True if `slot_bgr` contains ANY burnable OSRS logs (Normal, Oak, Willow, Teak,
    Maple, Mahogany, Yew, Magic, etc.) — and NEVER an axe or tinderbox.
    """
    return classify_log_tier(slot_bgr, ui_scale=ui_scale, color_threshold=threshold) is not None


def _check_single_slot_occupied(detect_box, ui_scale=1.0):
    """Fast single-slot screenshot check."""
    dx1, dy1, dx2, dy2 = detect_box
    cx = (dx1 + dx2) // 2
    cy = (dy1 + dy2) // 2
    hw = max(10, int(round(20 * ui_scale)))
    hh = max(9, int(round(18 * ui_scale)))
    shot = pyautogui.screenshot(region=(max(0, cx - hw), max(0, cy - hh), hw * 2, hh * 2))
    bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return slot_is_occupied(bgr, ui_scale=ui_scale)


# ---------------------------------------------------------------------------
# XP Counter Bar & Floating Firemaking XP Drop Detection
# ---------------------------------------------------------------------------

def locate_xp_counter_bar(screen_bgr, ui_scale=1.0, threshold=0.78):
    """
    Locate the OSRS XP Total Counter bar across the top of the screen using `images/xp_total_icon.png`
    (the 3-color red/green/blue skill bars icon).
    Works regardless of whether the XP bar is positioned top-left, top-center, or top-right beside the minimap!

    Returns dict or None:
      {
        "icon_box": (x1, y1, x2, y2),
        "digits_box": (dx1, dy1, dx2, dy2),     # The white total-XP number inside the XP bar (e.g. '2,168')
        "drop_column": (cx1, cy1, cx2, cy2),    # The vertical column directly beneath the XP bar where XP drops float up
        "score": float,
      }
    """
    tmpl_bgr, _ = _load_rgba_template(XP_TOTAL_ICON_PATH, ui_scale=ui_scale)
    if tmpl_bgr is None or screen_bgr is None or screen_bgr.size == 0:
        return None

    sh, sw = screen_bgr.shape[:2]
    search_h = min(sh, max(120, int(round(150 * ui_scale))))
    top_strip = screen_bgr[:search_h, :]
    th, tw = tmpl_bgr.shape[:2]
    if top_strip.shape[0] < th or top_strip.shape[1] < tw:
        return None

    res = cv2.matchTemplate(top_strip, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < threshold:
        return None

    ix, iy = int(max_loc[0]), int(max_loc[1])
    s = float(ui_scale)

    # At 1.0x scale: icon is at (1271, 25) 34x33; white XP digits are at dx=+65..+178, dy=+4..+30
    digits_box = (
        max(0, ix + int(round(62 * s))),
        max(0, iy + int(round(2 * s))),
        min(sw, ix + int(round(182 * s))),
        min(sh, iy + int(round(32 * s))),
    )
    # Floating XP drops rise directly below the XP bar (fm icon appeared at dx=+131, dy=+233)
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
    w = max(4, x2 - x1)
    h = max(4, y2 - y1)
    shot = pyautogui.screenshot(region=(x1, y1, w, h))
    bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return (bgr[:, :, 0] > 195) & (bgr[:, :, 1] > 195) & (bgr[:, :, 2] > 195)


def detect_skill_xp_icon_in_box(icon_path, screen_or_box, ui_scale=1.0, threshold=0.76, is_bgr=False):
    """
    Search for a floating skill XP drop icon (e.g. `images/fm_xp_icon.png` or `images/wc_xp_icon.png`)
    inside either a provided BGR patch (`is_bgr=True`) or a screen region box `(x1, y1, x2, y2)`.
    Returns (score, rel_x, rel_y) if found, else None.
    """
    icon_bgr, icon_mask = _load_rgba_template(icon_path, ui_scale=ui_scale)
    if icon_bgr is None:
        return None

    if is_bgr:
        roi = screen_or_box
    else:
        x1, y1, x2, y2 = screen_or_box
        w = max(4, x2 - x1)
        h = max(4, y2 - y1)
        shot = pyautogui.screenshot(region=(x1, y1, w, h))
        roi = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    if roi is None or roi.shape[0] < icon_bgr.shape[0] or roi.shape[1] < icon_bgr.shape[1]:
        return None

    res = cv2.matchTemplate(roi, icon_bgr, cv2.TM_CCOEFF_NORMED, mask=icon_mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) >= threshold:
        return float(max_val), int(max_loc[0]), int(max_loc[1])
    return None


def detect_fm_xp_icon_in_box(screen_or_box, ui_scale=1.0, threshold=0.76, is_bgr=False):
    """Search for the floating Firemaking XP drop icon (`images/fm_xp_icon.png`)."""
    return detect_skill_xp_icon_in_box(FM_XP_ICON_PATH, screen_or_box, ui_scale=ui_scale, threshold=threshold, is_bgr=is_bgr)


def detect_wc_xp_icon_in_box(screen_or_box, ui_scale=1.0, threshold=0.76, is_bgr=False):
    """Search for the floating Woodcutting XP drop icon (`images/wc_xp_icon.png`)."""
    return detect_skill_xp_icon_in_box(WC_XP_ICON_PATH, screen_or_box, ui_scale=ui_scale, threshold=threshold, is_bgr=is_bgr)


def _get_fallback_xp_drop_boxes(screen_w, screen_h, panel_left, ui_scale=1.0):
    """
    If the XP total bar isn't toggled on, return fallback search boxes where RuneLite draws
    floating XP drops (both top-left of viewport and top-right beside the minimap).
    """
    s = float(ui_scale)
    boxes = [
        # Top-right of 3D viewport (immediately left of minimap / XP orb — default RuneLite location)
        (
            max(0, int(panel_left) - int(round(220 * s))),
            int(round(40 * s)),
            min(screen_w, int(panel_left) + int(round(90 * s))),
            min(screen_h, int(round(370 * s))),
        ),
        # Top-left of viewport (if user moved XP drops to Top-Left in OSRS XP drop settings)
        (
            0,
            int(round(20 * s)),
            min(screen_w, int(round(460 * s))),
            min(screen_h, int(round(370 * s))),
        ),
    ]
    return boxes


# ---------------------------------------------------------------------------
# Chatbox Message Detection ("The fire catches and the logs begin to burn." + Level-Up)
# ---------------------------------------------------------------------------

def locate_chatbox_bounds(screen_bgr):
    """
    Dynamically locate the bottom-left OSRS chatbox parchment area.
    Returns dict:
      {
        "box": (cx1, cy1, cx2, cy2),
        "bottom_line_box": (bx1, by1, bx2, by2),
        "width": cw,
      }
    or None if chatbox parchment is not visible (e.g. hidden/transparent chatbox).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    sh, sw = screen_bgr.shape[:2]
    ry1 = max(0, int(round(sh * 0.65)))
    ry2 = max(ry1 + 40, sh - 25)
    rx2 = min(sw, max(450, int(round(sw * 0.48))))

    roi = screen_bgr[ry1:ry2, 0:rx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Classic OSRS warm tan chatbox parchment (R > G > B)
    parch = (
        (r >= 160) & (r <= 225)
        & (g >= 145) & (g <= 210)
        & (b >= 115) & (b <= 178)
        & ((r - b) >= 20) & ((r - b) <= 58)
    ).astype(np.uint8)

    num, _, stats, _ = cv2.connectedComponentsWithStats(parch)
    if num <= 1:
        return None

    best_i = max(range(1, num), key=lambda i: stats[i][4])
    px, py, pw, ph, area = stats[best_i]
    if pw < 300 or ph < 90 or area < 25000:
        return None

    cx1 = int(px)
    cy1 = int(ry1 + py)
    cx2 = int(px + pw)
    cy2 = int(ry1 + py + ph)

    # Bottom-most game message line sits at ~84%..100% of the normal chatbox parchment height
    # (~26px tall at 1.0x scale, giving clean margin for 15-17px text templates)
    bx1 = cx1
    bx2 = max(bx1 + 100, cx2 - 24)
    by1 = cy1 + int(round(ph * 0.84))
    by2 = min(sh, cy2)

    return {
        "box": (cx1, cy1, cx2, cy2),
        "bottom_line_box": (bx1, by1, bx2, by2),
        "width": int(pw),
    }


def classify_woodcut_chat_line(line_gray, ui_scale=1.0, threshold=0.72):
    """
    Classify the bottom game chatbox line during Woodcutting:
      - Returns "swing"            if it matches "You swing your axe at the tree."
      - Returns "get_regular_logs" if it matches "You get some logs." (1-log regular tree)
      - Returns "get_special_logs" if it matches "You get some <x> logs." (Oak/Willow/Teak/Maple/Yew/Magic)
      - Returns None otherwise.
    """
    if line_gray is None or line_gray.size == 0:
        return None
    lh, lw = line_gray.shape[:2]
    s = float(ui_scale)

    # 1. Check "You get some <x> logs." first (prefix "You get some" + suffix "logs." to its right)
    t_ygs = _load_gray_template(CHAT_YOU_GET_SOME_PATH, ui_scale=ui_scale)
    t_lgs = _load_gray_template(CHAT_LOGS_SUFFIX_PATH, ui_scale=ui_scale)
    if (
        t_ygs is not None
        and t_lgs is not None
        and lh >= t_ygs.shape[0]
        and lw >= t_ygs.shape[1] + t_lgs.shape[1] + 4
    ):
        r_yg = cv2.matchTemplate(line_gray, t_ygs, cv2.TM_CCOEFF_NORMED)
        _, v_yg, _, loc_yg = cv2.minMaxLoc(r_yg)
        if float(v_yg) >= threshold and loc_yg[0] <= int(round(20 * s)):
            # Search for "logs." strictly to the right of "You get some"
            search_x = loc_yg[0] + t_ygs.shape[1]
            sub_right = line_gray[:, search_x:]
            if sub_right.shape[0] >= t_lgs.shape[0] and sub_right.shape[1] >= t_lgs.shape[1]:
                r_lg = cv2.matchTemplate(sub_right, t_lgs, cv2.TM_CCOEFF_NORMED)
                _, v_lg, _, loc_lg = cv2.minMaxLoc(r_lg)
                gap = int(loc_lg[0])
                if float(v_lg) >= threshold and int(round(2 * s)) <= gap <= int(round(145 * s)):
                    if gap <= int(round(16 * s)):
                        return "get_regular_logs"
                    return "get_special_logs"

    # 2. Check "You swing your axe at the tree."
    t_sw = _load_gray_template(CHAT_YOU_SWING_PATH, ui_scale=ui_scale)
    if t_sw is not None and lh >= t_sw.shape[0] and lw >= t_sw.shape[1]:
        r_sw = cv2.matchTemplate(line_gray, t_sw, cv2.TM_CCOEFF_NORMED)
        _, v_sw, _, loc_sw = cv2.minMaxLoc(r_sw)
        if float(v_sw) >= threshold and loc_sw[0] <= int(round(20 * s)):
            return "swing"

    return None


def classify_firemaking_chat_line(line_gray, ui_scale=1.0, threshold=0.72):
    """
    Exact template match for Firemaking chatbox messages:
      - Returns "fire_catches" if it matches "The fire catches and the logs begin to burn."
      - Returns "cant_light"   if it matches "You can't light a fire here."
      - Returns None otherwise.
    """
    if line_gray is None or line_gray.size == 0:
        return None
    lh, lw = line_gray.shape[:2]
    s = float(ui_scale)

    t_catch = _load_gray_template(CHAT_FIRE_CATCHES_PATH, ui_scale=ui_scale)
    if t_catch is not None and lh >= t_catch.shape[0] and lw >= t_catch.shape[1]:
        r_c = cv2.matchTemplate(line_gray, t_catch, cv2.TM_CCOEFF_NORMED)
        _, v_c, _, loc_c = cv2.minMaxLoc(r_c)
        if float(v_c) >= threshold and loc_c[0] <= int(round(20 * s)):
            return "fire_catches"

    t_cant = _load_gray_template(CHAT_CANT_LIGHT_FIRE_PATH, ui_scale=ui_scale)
    if t_cant is not None and lh >= t_cant.shape[0] and lw >= t_cant.shape[1]:
        r_x = cv2.matchTemplate(line_gray, t_cant, cv2.TM_CCOEFF_NORMED)
        _, v_x, _, loc_x = cv2.minMaxLoc(r_x)
        if float(v_x) >= threshold and loc_x[0] <= int(round(20 * s)):
            return "cant_light"

    return None


def _inspect_chatbox_patch(chat_bgr, bottom_rel_y1, bottom_rel_y2, chat_width):
    """
    Inspect a captured chatbox parchment image for:
      - `line_gray`: grayscale image of the newest bottom message line (for template matching)
      - `bottom_ink_mask`: dark ink mask (gray < 95) on the newest bottom message line
      - `line_width_ratio`: horizontal ink span / chatbox width
      - `line_ink_px`: total dark ink pixels on the bottom line
      - `line_blue_px`: blue pixels on the bottom line (public chat filter)
      - `total_blue_px`: blue dialogue pixels across the chatbox (level-up detector)
    """
    blue_all = (chat_bgr[:, :, 0] > 140) & (chat_bgr[:, :, 1] < 45) & (chat_bgr[:, :, 2] < 45)
    total_blue_px = int(np.count_nonzero(blue_all))

    bh, bw = chat_bgr.shape[:2]
    y1 = max(0, min(bh - 2, bottom_rel_y1))
    y2 = max(y1 + 2, min(bh, bottom_rel_y2))
    x2 = max(20, bw - 24)
    line_bgr = chat_bgr[y1:y2, 0:x2]

    line_gray = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2GRAY)
    bottom_ink_mask = line_gray < 95
    line_blue = (line_bgr[:, :, 0] > 140) & (line_bgr[:, :, 1] < 45) & (line_bgr[:, :, 2] < 45)
    line_blue_px = int(np.count_nonzero(line_blue))
    line_ink_px = int(np.count_nonzero(bottom_ink_mask))

    # Bottom-2-lines ink mask (rel_y = 68%..100%) detects chat scroll even when the same line
    # (e.g. "You swing your axe at the tree.") prints twice in a row!
    two_y1 = max(0, min(y1, int(round(bh * 0.68))))
    two_gray = cv2.cvtColor(chat_bgr[two_y1:y2, 0:x2], cv2.COLOR_BGR2GRAY)
    two_lines_ink_mask = two_gray < 95

    xs = np.where(bottom_ink_mask.any(axis=0))[0]
    if len(xs) >= 2 and chat_width > 0:
        line_width_ratio = float(xs.max() - xs.min()) / float(chat_width)
    else:
        line_width_ratio = 0.0

    return {
        "line_gray": line_gray,
        "bottom_ink_mask": bottom_ink_mask,
        "two_lines_ink_mask": two_lines_ink_mask,
        "line_width_ratio": line_width_ratio,
        "line_ink_px": line_ink_px,
        "line_blue_px": line_blue_px,
        "total_blue_px": total_blue_px,
    }


def _snapshot_chatbox_fire_state(chat_info):
    """Capture the chatbox region in one tiny screenshot and inspect bottom line + level-up blue pixels."""
    if chat_info is None:
        return None
    cx1, cy1, cx2, cy2 = chat_info["box"]
    _, by1, _, by2 = chat_info["bottom_line_box"]
    shot = pyautogui.screenshot(region=(cx1, cy1, max(4, cx2 - cx1), max(4, cy2 - cy1)))
    chat_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return _inspect_chatbox_patch(chat_bgr, by1 - cy1, by2 - cy1, chat_info["width"])


# ---------------------------------------------------------------------------
# Angle-Invariant Tree Canopy Detection & Open Grass Detection
# ---------------------------------------------------------------------------

def _build_viewport_ui_mask(sh, sw, panel_left, tile_box=None):
    """Return a uint8 mask (255 = valid 3D game viewport, 0 = UI/HUD/player excluded)."""
    mask = np.full((sh, sw), 255, dtype=np.uint8)
    # Right side panel / minimap / world hopper
    right_cut = max(400, min(sw, int(panel_left)))
    mask[:, right_cut:] = 0
    # Bottom-left chatbox
    chat_top = int(round(sh * 0.76))
    chat_right = int(round(sw * 0.37))
    mask[chat_top:, :chat_right] = 0
    # Top-left HUD overlay / status icons
    mask[:95, :160] = 0
    # Screen edge margins so we don't click half-off-screen trees
    mask[:24, :] = 0
    mask[sh - 24:, :] = 0
    mask[:, :24] = 0
    # Player tile itself (+ small padding)
    if tile_box is not None:
        tx1, ty1, tx2, ty2 = tile_box
        pad = 12
        mask[max(0, ty1 - pad):min(sh, ty2 + pad), max(0, tx1 - pad):min(sw, tx2 + pad)] = 0
    return mask


def detect_standing_trees(screen_bgr, tile_box, panel_left=1400, blacklist=None):
    """
    Camera-angle and zoom-invariant detector for standing leafy trees (Normal, Oak, Willow, Yew, etc.).

    Works at ALL camera rotations (North/South/East/West) and zoom levels:
      - Shaded tree canopies (facing North): H~35, S~125, V~51, V_std~9, frac(V<=76)~0.99
      - Sun-lit tree canopies (facing South): H~35, S~125, V~82, V_std~16, frac(V<=76)~0.25..0.55
      - Smooth grass & tree shadows: H~39..46, V_std~1.7..4.0 -> 100% rejected
      - Wheat-field fence edges: frac(V<=76) <= 0.05 -> 100% rejected
      - Tree stumps: warm brown-orange H~20 -> never enters mask
      - Small decorative bushes: fail min_radius check

    Returns a list of dicts sorted by `dist_tiles` ascending.
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(24, tx2 - tx1)
    th = max(24, ty2 - ty1)

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

    # Angle-invariant forest-olive canopy mask (covers both shaded V~50 and sunlit V~90 sides)
    canopy_mask = ((H >= 25) & (H <= 38) & (S >= 95) & (V >= 12) & (V <= 104)).astype(np.uint8) * 255
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=tile_box)
    canopy_mask = cv2.bitwise_and(canopy_mask, vp_mask)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    clean = cv2.morphologyEx(canopy_mask, cv2.MORPH_OPEN, k_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)

    dist_tf = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist_tf, (13, 13), 0)

    # Scale canopy radius threshold with player tile size so zoomed-out cameras still detect every tree
    min_radius = max(16.0, 0.38 * min(tw, th))
    dil_k = max(25, int(round(min(tw, th) * 0.90)) | 1)
    dilated = cv2.dilate(dist_smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))

    peaks_mask = (dist_smooth >= min_radius) & (dist_smooth == dilated)
    num, _, _, centroids = cv2.connectedComponentsWithStats(peaks_mask.astype(np.uint8))

    now = time.time()
    active_blacklist = [(bx, by) for (bx, by, exp) in (blacklist or []) if exp > now]
    bl_radius_px = max(32.0, 0.75 * min(tw, th))

    trees = []
    for i in range(1, num):
        cx = int(round(centroids[i][0]))
        cy = int(round(centroids[i][1]))
        if cx < 35 or cy < 35 or cx > panel_left - 25 or cy > sh - 35:
            continue

        rad = float(dist_tf[cy, cx])
        rchk = max(10, int(round(min(rad * 0.60, 28.0))))
        y1c, y2c = max(0, cy - rchk), min(sh, cy + rchk)
        x1c, x2c = max(0, cx - rchk), min(sw, cx + rchk)
        patch_v = V[y1c:y2c, x1c:x2c].astype(np.float32)
        patch_h = H[y1c:y2c, x1c:x2c].astype(np.float32)
        patch_s = S[y1c:y2c, x1c:x2c].astype(np.float32)
        patch_lap = lap_abs[y1c:y2c, x1c:x2c]
        if patch_v.size == 0:
            continue

        v_std = float(patch_v.std())
        h_med = float(np.median(patch_h))
        s_med = float(np.median(patch_s))
        frac76 = float(np.mean(patch_v <= 76))
        lap_mean = float(patch_lap.mean())

        # Reject:
        #   - smooth grass / shadows (v_std < 6.5 or h_med > 38.5)
        #   - bright grass / wheat-fence edges (frac76 < 0.22)
        #   - grassy hillside slopes / tall-grass tufts (lap_mean < 18.0; real leafy canopies are 25..45!)
        if v_std < 6.5 or h_med > 38.5 or s_med < 105 or frac76 < 0.22 or lap_mean < 18.0:
            continue

        if any(np.hypot(cx - bx, cy - by) < bl_radius_px for bx, by in active_blacklist):
            continue

        # Keep click point tightly centered inside the dense canopy (+5% radius, ±16% box)
        # so clicks never drift off the lower edge of a tree onto empty grass!
        click_y = min(sh - 30, int(round(cy + 0.05 * rad)))
        hw = max(6, min(18, int(round(rad * 0.16))))
        hh = max(6, min(18, int(round(rad * 0.16))))
        click_box = (
            max(0, cx - hw),
            max(0, click_y - hh),
            min(sw - 1, cx + hw),
            min(sh - 1, click_y + hh),
        )
        dist_tiles = float(np.hypot((cx - pcx) / tw, (cy - pcy) / th))
        trees.append(
            {
                "center": (cx, cy),
                "click_pos": (cx, click_y),
                "click_box": click_box,
                "radius": rad,
                "dist_tiles": dist_tiles,
            }
        )

    trees.sort(key=lambda t: t["dist_tiles"])
    return trees


def _flame_pixel_mask(bgr_img):
    """
    Return boolean mask of active OSRS fire flame pixels (bright orange-red-gold flames).
    Strictly requires H in [4..27] AND R > G + 10 so vivid yellow-green grass (H~33, G>R) NEVER false-triggers!
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    g = bgr_img[:, :, 1].astype(np.int16)
    r = bgr_img[:, :, 2].astype(np.int16)
    return (H >= 4) & (H <= 27) & (S >= 145) & (V >= 140) & ((r - g) >= 10)


def _tile_has_active_fire(screen_bgr, tile_box):
    """Return True if bright orange/gold fire flames are visible inside the player's current tile."""
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    sub = screen_bgr[max(0, ty1):min(sh, ty2), max(0, tx1):min(sw, tx2)]
    if sub.size == 0:
        return False
    return int(np.count_nonzero(_flame_pixel_mask(sub))) >= 18


def find_open_grass_tile(screen_bgr, tile_box, panel_left=1400, prefer_east=False, exclude_boxes=None):
    """
    Find a clear, walkable, fire-free & tree-free ground tile ~1.8..4.5 tiles away from the player's
    cyan tile. Works across ALL OSRS grass & path biomes (Lumbridge, Draynor, Varrock, Barbarian
    Village bright grass S~175/V~165, shaded grass, dirt paths, and stone paving).
    Explicitly avoids active burning fires, standing trees, and water/rivers!
    Returns click_box (x1, y1, x2, y2) or None.
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(24, tx2 - tx1)
    th = max(24, ty2 - ty1)

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=tile_box)

    # Broad walkable ground: all grass biomes (including vivid Barbarian Village grass S~175, V~165),
    # shaded grass, and dirt paths/roads — while excluding blue water/rivers (H 85..135)
    grass_ground = (H >= 22) & (H <= 56) & (S >= 50) & (S <= 215) & (V >= 55) & (V <= 205)
    dirt_ground = (H >= 10) & (H <= 34) & (S >= 25) & (S <= 125) & (V >= 75) & (V <= 195)
    water_mask = (H >= 85) & (H <= 135) & (S >= 25)
    walkable = ((grass_ground | dirt_ground) & (~water_mask)).astype(np.uint8)

    # Active fire flames mask (dilated so we never click on or adjacent to a burning fire!)
    flame_mask = _flame_pixel_mask(screen_bgr).astype(np.uint8)
    flame_dil = cv2.dilate(flame_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))

    # Exclude actual standing trees detected on screen (avoids falsely excluding smooth shaded grass!)
    detected_trees = detect_standing_trees(screen_bgr, tile_box, panel_left=panel_left)
    tree_block = np.zeros((sh, sw), dtype=np.uint8)
    for t in detected_trees:
        tcx, tcy = t["center"]
        trad = max(22, int(round(t["radius"] + 16)))
        cv2.circle(tree_block, (tcx, tcy), trad, 255, -1)

    walkable = cv2.bitwise_and(walkable, (vp_mask > 0).astype(np.uint8))
    walkable[flame_dil > 0] = 0
    walkable[tree_block > 0] = 0

    if prefer_east:
        ring1 = [(2.8, 0.0), (2.4, -1.2), (2.4, 1.2), (2.0, 0.0)]
        ring2 = [(3.8, 0.0), (3.5, -1.5), (3.5, 1.5), (1.8, -2.0), (1.8, 2.0)]
    else:
        ring1 = [
            (0.0, -2.0), (0.0, 2.0), (2.0, -1.5), (2.0, 1.5),
            (2.4, 0.0), (-2.0, -1.5), (-2.0, 1.5), (-2.4, 0.0),
        ]
        ring2 = [
            (0.0, -3.2), (0.0, 3.2), (3.2, -1.8), (3.2, 1.8),
            (3.6, 0.0), (-3.2, -1.8), (-3.2, 1.8), (0.0, -4.2), (0.0, 4.2),
        ]
        random.shuffle(ring1)
        random.shuffle(ring2)

    offsets = ring1 + ring2
    half_w = max(12, int(round(tw * 0.36)))
    half_h = max(12, int(round(th * 0.36)))

    best_box = None
    best_score = 0.50
    fallback_box = None
    fallback_lap = 18.0

    for dx, dy in offsets:
        cx = int(round(pcx + dx * tw))
        cy = int(round(pcy + dy * th))
        x1 = cx - half_w
        y1 = cy - half_h
        x2 = cx + half_w
        y2 = cy + half_h
        if x1 < 35 or y1 < 35 or x2 > panel_left - 25 or y2 > sh - 35:
            continue
        if vp_mask[cy, cx] == 0:
            continue
        if exclude_boxes and any(
            np.hypot(cx - ((eb[0] + eb[2]) / 2.0), cy - ((eb[1] + eb[3]) / 2.0)) < max(30.0, 0.8 * min(tw, th))
            for eb in exclude_boxes
        ):
            continue
        if np.any(flame_dil[y1:y2, x1:x2] > 0) or np.any(tree_block[y1:y2, x1:x2] > 0):
            continue
        if np.any(water_mask[y1:y2, x1:x2]):
            continue
        patch = walkable[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        patch_lap = float(lap_abs[y1:y2, x1:x2].mean())
        if patch_lap > 22.0:
            continue

        ch = max(7, int(round(tw * 0.14)))
        cv_h = max(7, int(round(th * 0.14)))
        cand_box = (
            max(0, cx - ch),
            max(0, cy - cv_h),
            min(sw - 1, cx + ch),
            min(sh - 1, cy + cv_h),
        )
        # Keep a biome-agnostic smooth-ground fallback (e.g. stone plaza/paving)
        if patch_lap < fallback_lap:
            fallback_lap = patch_lap
            fallback_box = cand_box

        frac = float(np.mean(patch > 0))
        if frac > best_score:
            best_score = frac
            best_box = cand_box
            if frac >= 0.88:
                break

    return best_box if best_box is not None else fallback_box


def detect_compass_west_vec(screen_bgr, panel_left=1400):
    """
    Locate the OSRS Compass orb (top-right, immediately left of the minimap) and read its Red/Blue
    needle orientation to return the 2D screen unit vector for TRUE WORLD WEST — the direction OSRS
    automatically steps the player after lighting every fire!

    Returns (wx, wy, compass_center). Falls back to (-1.0, 0.0, None) (standard North-up camera).
    """
    sh, sw = screen_bgr.shape[:2]
    rx1 = max(0, int(panel_left) + 30)
    rx2 = min(sw, int(panel_left) + 270)
    ry1, ry2 = 5, min(sh, 100)
    if rx2 <= rx1 + 20 or ry2 <= ry1 + 20:
        return -1.0, 0.0, None

    roi = screen_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    blue_m = ((H >= 105) & (H <= 132) & (S >= 120) & (V >= 70)).astype(np.uint8)
    red_m = (((H <= 10) | (H >= 168)) & (S >= 130) & (V >= 90)).astype(np.uint8)

    nb, _, sb, cb = cv2.connectedComponentsWithStats(blue_m)
    nr, _, sr, cr = cv2.connectedComponentsWithStats(red_m)
    best = None
    for ib in range(1, nb):
        if not (3 <= sb[ib, cv2.CC_STAT_AREA] <= 95):
            continue
        bx, by = cb[ib]
        for ir in range(1, nr):
            if not (4 <= sr[ir, cv2.CC_STAT_AREA] <= 120):
                continue
            rx, ry = cr[ir]
            d = float(np.hypot(rx - bx, ry - by))
            if 5.0 <= d <= 24.0:
                if best is None or d < best[0]:
                    best = (d, (rx1 + bx, ry1 + by), (rx1 + rx, ry1 + ry))

    if best is None:
        return -1.0, 0.0, None

    d, (bx, by), (rx, ry) = best
    # On the OSRS compass orb, the RED tip points True World North (towards 'N') and BLUE points South.
    # Correct for the ~10 deg clockwise sprite centroid asymmetry of the tiny red/blue needle.
    raw_nx, raw_ny = (rx - bx) / d, (ry - by) / d
    ang = float(np.arctan2(raw_ny, raw_nx)) + np.deg2rad(10.0)
    nx, ny = float(np.cos(ang)), float(np.sin(ang))
    # True World West = 90 deg counter-clockwise from North on screen (x-right, y-down): (ny, -nx)
    wx, wy = ny, -nx
    center = (int(round((bx + rx) / 2.0)), int(round((by + ry) / 2.0)))
    return float(wx), float(wy), center


def find_best_fireline_start_tile(screen_bgr, tile_box, panel_left=1400, exclude_boxes=None, max_runway=12):
    """
    Scan walkable tiles on screen and raycast along the OSRS Firemaking step direction (True World West,
    derived live from the compass orb) to find the starting tile with the LONGEST unobstructed straight-line
    runway (avoiding active fires, standing trees, tree stumps, water, and UI).

    Returns (best_click_box, best_runway_len, cur_tile_runway_len, west_vec).
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(24, tx2 - tx1)
    th = max(24, ty2 - ty1)

    wx, wy, _ = detect_compass_west_vec(screen_bgr, panel_left=panel_left)

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=None)

    # Walkable ground: all grass biomes + dirt paths, excluding blue water/rivers
    grass_ground = (H >= 22) & (H <= 56) & (S >= 50) & (S <= 215) & (V >= 55) & (V <= 205)
    dirt_ground = (H >= 10) & (H <= 34) & (S >= 25) & (S <= 125) & (V >= 75) & (V <= 195)
    water_mask = (H >= 85) & (H <= 135) & (S >= 25)
    walkable = ((grass_ground | dirt_ground) & (~water_mask)).astype(np.uint8)

    # Active fire flames (dilated so runway never touches a burning fire)
    flame_mask = _flame_pixel_mask(screen_bgr).astype(np.uint8)
    flame_dil = cv2.dilate(flame_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))

    # Tree stumps / warm orange-brown obstacles
    stump_mask = ((H >= 10) & (H <= 26) & (S >= 115) & (V >= 55) & (V <= 145)).astype(np.uint8)
    stump_dil = cv2.dilate(stump_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))

    # Standing tree circles
    detected_trees = detect_standing_trees(screen_bgr, tile_box, panel_left=panel_left)
    tree_block = np.zeros((sh, sw), dtype=np.uint8)
    for t in detected_trees:
        tcx, tcy = t["center"]
        trad = max(22, int(round(t["radius"] + 16)))
        cv2.circle(tree_block, (tcx, tcy), trad, 255, -1)

    walkable = cv2.bitwise_and(walkable, (vp_mask > 0).astype(np.uint8))
    walkable[flame_dil > 0] = 0
    walkable[stump_dil > 0] = 0
    walkable[tree_block > 0] = 0

    half_w = max(12, int(round(tw * 0.34)))
    half_h = max(12, int(round(th * 0.34)))

    def _tile_clear(cx, cy, min_frac=0.62):
        x1, y1, x2, y2 = cx - half_w, cy - half_h, cx + half_w, cy + half_h
        if x1 < 35 or y1 < 35 or x2 > panel_left - 25 or y2 > sh - 35:
            return False
        if vp_mask[cy, cx] == 0:
            return False
        if (
            np.any(flame_dil[y1:y2, x1:x2] > 0)
            or np.any(tree_block[y1:y2, x1:x2] > 0)
            or np.any(stump_dil[y1:y2, x1:x2] > 0)
            or np.any(water_mask[y1:y2, x1:x2])
        ):
            return False
        # Allow decorative tall-grass tufts (lap ~ 15..24) while rejecting fences/walls/bushes (> 28)
        if float(lap_abs[y1:y2, x1:x2].mean()) > 28.0:
            return False
        return float(np.mean(walkable[y1:y2, x1:x2] > 0)) >= min_frac

    def _measure_runway(cx, cy, is_cur=False):
        if is_cur:
            if _tile_has_active_fire(screen_bgr, tile_box):
                return 0
            runway = 1
        else:
            if not _tile_clear(cx, cy, min_frac=0.72):
                return 0
            runway = 1
        for k in range(1, max_runway):
            px = int(round(cx + k * wx * tw))
            py = int(round(cy + k * wy * th))
            if not _tile_clear(px, py, min_frac=0.60):
                break
            runway += 1
        return runway

    cur_runway = _measure_runway(int(round(pcx)), int(round(pcy)), is_cur=True)

    best_box = None
    best_runway = 0
    best_score = -999.0
    ch = max(7, int(round(tw * 0.14)))
    cv_h = max(7, int(round(th * 0.14)))

    for dx in range(-5, 6):
        for dy in range(-4, 5):
            if dx == 0 and dy == 0:
                continue
            dist_t = float(np.hypot(dx, dy))
            if dist_t < 1.2 or dist_t > 6.5:
                continue
            cx = int(round(pcx + dx * tw))
            cy = int(round(pcy + dy * th))
            if exclude_boxes and any(
                np.hypot(cx - ((eb[0] + eb[2]) / 2.0), cy - ((eb[1] + eb[3]) / 2.0)) < max(30.0, 0.8 * min(tw, th))
                for eb in exclude_boxes
            ):
                continue
            rw = _measure_runway(cx, cy, is_cur=False)
            if rw <= 0:
                continue
            # Strongly favor longest straight-line fire runway; break ties by closer walking distance
            score = rw - 0.14 * dist_t
            if score > best_score:
                best_score = score
                best_runway = rw
                best_box = (
                    max(0, cx - ch),
                    max(0, cy - cv_h),
                    min(sw - 1, cx + ch),
                    min(sh - 1, cy + cv_h),
                )

    return best_box, best_runway, cur_runway, (wx, wy)


def detect_marked_tiles(screen_bgr, color, panel_left=1400):
    """
    Detect individual RuneLite Ground Marker tiles of `color` ('green' = #00FF00 or 'red' = #FF0000)
    in the 3D game viewport.
    Uses contour hierarchy (RETR_CCOMP) to split adjacent touching markers (e.g. 3 stacked Red tiles)
    into separate individual tile centers & click boxes!
    Returns list of dicts sorted top-to-bottom, left-to-right:
      {"center": (cx, cy), "box": (x1, y1, x2, y2), "click_box": (cx1, cy1, cx2, cy2), "area": float}
    """
    sh, sw = screen_bgr.shape[:2]
    b = screen_bgr[:, :, 0].astype(np.int16)
    g = screen_bgr[:, :, 1].astype(np.int16)
    r = screen_bgr[:, :, 2].astype(np.int16)

    if color == "green":
        mask = ((g >= 175) & (r <= 85) & (b <= 85) & ((g - r) >= 100) & ((g - b) >= 100)).astype(np.uint8) * 255
    else:
        mask = ((r >= 175) & (g <= 85) & (b <= 85) & ((r - g) >= 100) & ((r - b) >= 100)).astype(np.uint8) * 255

    vp = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=None)
    # Exclude top XP counter bar (which has small red/green skill bars at y < 70)
    vp[:70, :] = 0
    mask = cv2.bitwise_and(mask, vp)

    # Close tiny 1px border gaps without filling hollow tile interiors
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, hier = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    tiles = []
    if hier is not None:
        hier = hier[0]
        for i, c in enumerate(cnts):
            if hier[i][3] == -1:
                continue
            area = cv2.contourArea(c)
            if 150 <= area <= 18000:
                x, y, bw, bh = cv2.boundingRect(c)
                if bw >= 12 and bh >= 12:
                    M = cv2.moments(c)
                    cx = int(round(M["m10"] / M["m00"])) if M["m00"] > 0 else x + bw // 2
                    cy = int(round(M["m01"] / M["m00"])) if M["m00"] > 0 else y + bh // 2
                    hw = max(5, min(14, bw // 4))
                    hh = max(5, min(14, bh // 4))
                    tiles.append(
                        {
                            "center": (cx, cy),
                            "box": (int(x), int(y), int(x + bw), int(y + bh)),
                            "click_box": (
                                max(0, cx - hw),
                                max(0, cy - hh),
                                min(sw - 1, cx + hw),
                                min(sh - 1, cy + hh),
                            ),
                            "area": float(area),
                        }
                    )

    # Fallback if a tile border was partially occluded by the player or a tree canopy
    if not tiles:
        closed2 = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        num, _, stats, cents = cv2.connectedComponentsWithStats(closed2)
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if bw >= 18 and bh >= 18 and area >= 100:
                cx, cy = int(round(cents[i][0])), int(round(cents[i][1]))
                tiles.append(
                    {
                        "center": (cx, cy),
                        "box": (int(x), int(y), int(x + bw), int(y + bh)),
                        "click_box": (
                            max(0, cx - 8),
                            max(0, cy - 8),
                            min(sw - 1, cx + 8),
                            min(sh - 1, cy + 8),
                        ),
                        "area": float(area),
                    }
                )

    tiles.sort(key=lambda t: (t["center"][1], t["center"][0]))
    return tiles


def select_trees_near_green_tiles(trees, green_tiles, tile_box, max_green_dist_tiles=3.8):
    """
    In MARKED mode, filter & rank standing trees by distance to the nearest marked Green (#00FF00) tile
    (tie-breaking by distance to the player).
    Returns list of tree dicts (only trees within `max_green_dist_tiles` of a Green marker).
    """
    if not trees or not green_tiles:
        return []
    tw = max(24, tile_box[2] - tile_box[0])
    th = max(24, tile_box[3] - tile_box[1])

    ranked = []
    for tr in trees:
        tcx, tcy = tr["center"]
        min_g = min(
            float(np.hypot((tcx - g["center"][0]) / tw, (tcy - g["center"][1]) / th))
            for g in green_tiles
        )
        if min_g <= max_green_dist_tiles:
            tr_copy = dict(tr)
            tr_copy["dist_green"] = min_g
            ranked.append((min_g, tr["dist_tiles"], tr_copy))

    ranked.sort(key=lambda x: (x[0], x[1]))
    return [item[2] for item in ranked]


def _wait_until_player_stops(tile_box, sw, sh, max_walk_wait=6.5, no_move_abort=0.90):
    """
    Monitor 3D ground scroll around the player's cyan tile after a walk click.
    Returns True if the character visibly walked (and then came to a stop), False if no motion occurred.
    """
    prev_bg = _capture_player_surround_gray(tile_box, sw, sh)
    moved = False
    start = time.time()
    stopped_since = None
    time.sleep(0.28)
    while running and (time.time() - start) < max_walk_wait:
        cur_bg = _capture_player_surround_gray(tile_box, sw, sh)
        if prev_bg is not None and cur_bg is not None and cur_bg.shape == prev_bg.shape:
            motion = float(np.mean(np.abs(cur_bg.astype(np.float32) - prev_bg.astype(np.float32))))
            if motion >= 2.4:
                moved = True
                stopped_since = None
            elif moved and motion < 1.8:
                if stopped_since is None:
                    stopped_since = time.time()
                elif (time.time() - stopped_since) >= 0.38:
                    return True
            elif not moved and (time.time() - start) >= no_move_abort:
                return False
        prev_bg = cur_bg
        time.sleep(0.14)
    return moved


def _walk_click_and_verify(click_fn, target_box, tile_box, sw, sh, max_walk_wait=6.5):
    """
    Click a walkable destination tile and verify movement (re-clicking once if click 1 only cancelled
    a stray 'Use Tinderbox ->' cursor state). Returns True if player walked (or was already there).
    """
    for attempt in range(2):
        if not running:
            return False
        click_fn(target_box)
        if _wait_until_player_stops(tile_box, sw, sh, max_walk_wait=max_walk_wait, no_move_abort=0.85):
            return True
    return False


def _pick_step_tile_along_direction(screen_bgr, tile_box, panel_left, dir_x, dir_y, step_tiles=5.2):
    """
    Pick a clear walkable ground tile approximately `step_tiles` away along unit vector `(dir_x, dir_y)`
    (clamped safely inside the 3D game viewport, avoiding water, active fires, and trees).
    Used to walk back East/Home toward Green tiles after Firemaking moves the player far West!
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx, pcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
    tw, th = max(24, tx2 - tx1), max(24, ty2 - ty1)

    norm = float(np.hypot(dir_x, dir_y))
    if norm < 1e-3:
        return None, (0.0, 0.0)
    ux, uy = dir_x / norm, dir_y / norm
    base_ang = float(np.arctan2(uy, ux))

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=None)
    water_mask = (H >= 85) & (H <= 135) & (S >= 25)
    flame_mask = _flame_pixel_mask(screen_bgr)

    ch = max(8, int(round(tw * 0.16)))
    cv_h = max(8, int(round(th * 0.16)))

    for dist_try in (step_tiles, 4.2, 3.2, 2.2):
        for deg_off in (0.0, 18.0, -18.0, 35.0, -35.0):
            ang = base_ang + np.deg2rad(deg_off)
            dx_t = dist_try * float(np.cos(ang))
            dy_t = dist_try * float(np.sin(ang))
            cx = int(round(pcx + dx_t * tw))
            cy = int(round(pcy + dy_t * th))
            if cx < 45 or cy < 45 or cx > panel_left - 35 or cy > sh - 45:
                continue
            if vp_mask[cy, cx] == 0:
                continue
            y1, y2 = max(0, cy - 16), min(sh, cy + 16)
            x1, x2 = max(0, cx - 16), min(sw, cx + 16)
            if np.any(water_mask[y1:y2, x1:x2]) or np.any(flame_mask[y1:y2, x1:x2]):
                continue
            return (
                max(0, cx - ch),
                max(0, cy - cv_h),
                min(sw - 1, cx + ch),
                min(sh - 1, cy + cv_h),
            ), (dx_t, dy_t)
    return None, (0.0, 0.0)


def _return_to_green_tiles(click_fn, panel_left, last_tile_box, net_offset_tiles, green_to_red_tiles=None):
    """
    After Firemaking in MARKED mode (which walks the character far West!), navigate the player back
    to the marked Green (#00FF00) tiles:
      1. If any Green tile is visible on screen -> click directly onto the nearest Green tile!
      2. If Green tiles scrolled off-screen -> walk back in ~5-tile hops along the exact reverse of
         our tracked displacement `(-net_offset_tiles)` (or Red->Green vector / True World East)
         until Green tiles reappear on screen, then click straight onto them!
    Returns updated `last_tile_box`.
    """
    global status_text
    status_text = "RETURN GREEN"
    rem_x = float(net_offset_tiles[0])
    rem_y = float(net_offset_tiles[1])

    for hop in range(8):
        if not running:
            break
        shot = pyautogui.screenshot()
        scr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
        sh, sw = scr.shape[:2]
        tile_box, found_fresh = _get_player_tile_with_fallback(scr, panel_left, last_tile_box)
        if found_fresh:
            last_tile_box = tile_box

        tw = max(24, tile_box[2] - tile_box[0])
        th = max(24, tile_box[3] - tile_box[1])
        pcx = (tile_box[0] + tile_box[2]) / 2.0
        pcy = (tile_box[1] + tile_box[3]) / 2.0

        greens = detect_marked_tiles(scr, "green", panel_left=panel_left)
        if greens:
            # Pick nearest Green tile
            nearest_g = min(
                greens,
                key=lambda g: float(np.hypot((g["center"][0] - pcx) / tw, (g["center"][1] - pcy) / th)),
            )
            dist_g = float(np.hypot((nearest_g["center"][0] - pcx) / tw, (nearest_g["center"][1] - pcy) / th))
            if dist_g <= 2.4:
                print(f"[AutoWoodcut] Back at Green tiles! (dist={dist_g:.1f}t)")
                return last_tile_box
            print(f"[AutoWoodcut] Green tile visible at {nearest_g['center']} (dist={dist_g:.1f}t) -> walking back to Green tile.")
            _walk_click_and_verify(click_fn, nearest_g["click_box"], tile_box, sw, sh, max_walk_wait=7.0)
            shot2 = pyautogui.screenshot()
            scr2 = cv2.cvtColor(np.array(shot2), cv2.COLOR_RGB2BGR)
            t2, f2 = _get_player_tile_with_fallback(scr2, panel_left, last_tile_box)
            if f2:
                last_tile_box = t2
            return last_tile_box

        # Green tiles are currently off-screen -> determine best return direction!
        wx, wy, _ = detect_compass_west_vec(scr, panel_left=panel_left)
        reds = detect_marked_tiles(scr, "red", panel_left=panel_left)
        if reds and green_to_red_tiles is not None and np.hypot(*green_to_red_tiles) >= 1.5:
            # Red tiles ARE visible -> walk along the exact inverse of (Green -> Red)
            dir_x, dir_y = -green_to_red_tiles[0], -green_to_red_tiles[1]
            dir_lbl = "Red->Green"
        elif np.hypot(rem_x, rem_y) >= 2.0:
            dir_x, dir_y = -rem_x, -rem_y
            dir_lbl = f"reverse_offset({dir_x:+.1f},{dir_y:+.1f})"
        else:
            # Default: True World East (exact opposite of firemaking West drift!)
            dir_x, dir_y = -wx, -wy
            dir_lbl = f"East({dir_x:+.2f},{dir_y:+.2f})"

        step_box, (sdx, sdy) = _pick_step_tile_along_direction(scr, tile_box, panel_left, dir_x, dir_y, step_tiles=5.2)
        if step_box is None:
            step_box = find_open_grass_tile(scr, tile_box, panel_left=panel_left, prefer_east=True)
            sdx, sdy = (-wx * 3.0, -wy * 3.0)
        if step_box is None:
            print("[AutoWoodcut] Return-to-Green could not find walkable return step.")
            break

        print(f"[AutoWoodcut] Green tiles off-screen (hop {hop + 1}) -> walking {dir_lbl} via {step_box}")
        moved = _walk_click_and_verify(click_fn, step_box, tile_box, sw, sh, max_walk_wait=5.5)
        if moved:
            rem_x += sdx
            rem_y += sdy
        else:
            # If blocked along exact direction, nudge slightly East
            rem_x, rem_y = wx * 5.0, wy * 5.0

    return last_tile_box


def _move_off_blocked_fire_tile(
    click_fn,
    panel_left,
    last_tile_box,
    reason_label="",
    prefer_long_fireline=True,
    prefer_red_tiles=False,
    used_red_centers=None,
    net_offset_tiles=None,
):
    """
    Move the character onto the best unobstructed fire start tile:
      - In MARKED mode (`prefer_red_tiles=True`): prioritizes any visible fire-free Red (#FF0000)
        marked tile first (cycling through all marked red tiles R1, R2, R3...), then falls back to
        `find_best_fireline_start_tile` / `find_open_grass_tile` if Red tiles are off-screen or occupied!
      - In AUTO mode: picks the longest straight-line firemaking runway along True World West.
    Handles stray 'Use Tinderbox ->' cursor state automatically.
    Returns updated `last_tile_box`.
    """
    global status_text
    status_text = "MOVE RED TILE" if prefer_red_tiles else "MOVE CLEAR TILE"
    tried_boxes = []

    for move_try in range(3):
        if not running:
            break
        shot = pyautogui.screenshot()
        scr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
        sh, sw = scr.shape[:2]
        tile_box, found_fresh = _get_player_tile_with_fallback(scr, panel_left, last_tile_box)
        if found_fresh:
            last_tile_box = tile_box

        tw = max(24, tile_box[2] - tile_box[0])
        th = max(24, tile_box[3] - tile_box[1])
        pcx = (tile_box[0] + tile_box[2]) / 2.0
        pcy = (tile_box[1] + tile_box[3]) / 2.0

        runway_info = ""
        picked_red_center = None
        if move_try == 1 and tried_boxes:
            clear_box = tried_boxes[-1]
        else:
            clear_box = None
            if prefer_red_tiles:
                reds = detect_marked_tiles(scr, "red", panel_left=panel_left)
                avail_reds = []
                for rt in reds:
                    rcx, rcy = rt["center"]
                    # Skip red tile if player is already standing on it or if it has an active fire
                    if np.hypot((rcx - pcx) / tw, (rcy - pcy) / th) <= 0.75:
                        continue
                    if _tile_has_active_fire(scr, rt["box"]):
                        continue
                    if used_red_centers and any(np.hypot(rcx - ux, rcy - uy) < 22 for ux, uy in used_red_centers):
                        continue
                    if any(
                        np.hypot(rcx - ((eb[0] + eb[2]) / 2.0), rcy - ((eb[1] + eb[3]) / 2.0)) < 22
                        for eb in tried_boxes
                    ):
                        continue
                    avail_reds.append(rt)
                if avail_reds:
                    chosen_r = avail_reds[0]
                    clear_box = chosen_r["click_box"]
                    picked_red_center = chosen_r["center"]
                    runway_info = f" (RED tile {picked_red_center}, {len(avail_reds)} avail)"
                    status_text = "WALK RED TILE"

            if clear_box is None and prefer_long_fireline:
                fl_box, fl_rw, _, fl_west = find_best_fireline_start_tile(
                    scr, tile_box, panel_left=panel_left, exclude_boxes=tried_boxes
                )
                if fl_box is not None:
                    clear_box = fl_box
                    runway_info = f" (runway={fl_rw}t, west=({fl_west[0]:+.2f},{fl_west[1]:+.2f}))"
            if clear_box is None:
                clear_box = find_open_grass_tile(
                    scr, tile_box, panel_left=panel_left, prefer_east=False, exclude_boxes=tried_boxes
                )
            if clear_box is None:
                time.sleep(random.uniform(0.35, 0.50))
                continue
            tried_boxes.append(clear_box)

        dest_cx = (clear_box[0] + clear_box[2]) / 2.0
        dest_cy = (clear_box[1] + clear_box[3]) / 2.0
        step_dx_t = (dest_cx - pcx) / tw
        step_dy_t = (dest_cy - pcy) / th
        walk_cap = 7.5 if picked_red_center is not None else 3.8

        print(f"[AutoWoodcut] {reason_label} -> moving to {clear_box}{runway_info} (try {move_try + 1})")
        click_fn(clear_box)
        moved = _wait_until_player_stops(tile_box, sw, sh, max_walk_wait=walk_cap, no_move_abort=0.80)

        if moved:
            if net_offset_tiles is not None:
                net_offset_tiles[0] += step_dx_t
                net_offset_tiles[1] += step_dy_t
            if picked_red_center is not None and used_red_centers is not None:
                used_red_centers.append(picked_red_center)
            shot2 = pyautogui.screenshot()
            scr2 = cv2.cvtColor(np.array(shot2), cv2.COLOR_RGB2BGR)
            new_tile, fresh2 = _get_player_tile_with_fallback(scr2, panel_left, last_tile_box)
            if fresh2:
                last_tile_box = new_tile
            return last_tile_box

    return last_tile_box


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
    return (cx - 32, cy - 28, cx + 32, cy + 28), False


def _capture_player_surround_gray(tile_box, screen_w, screen_h):
    """
    Capture a small grayscale ring around the player's cyan tile (masking out the player tile itself
    so idle/chopping character animations are excluded).
    Comparing consecutive frames cleanly detects walking (3D ground scrolling -> mean diff >= 3.0)
    vs stopped (3D ground frozen -> mean diff < 2.0)!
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
    # Zero out the player's own tile (+ small margin) so swinging/idle animation never looks like walking
    px1 = max(0, (tx1 - 12) - rx1)
    py1 = max(0, (ty1 - 16) - ry1)
    px2 = min(gray.shape[1], (tx2 + 12) - rx1)
    py2 = min(gray.shape[0], (ty2 + 12) - ry1)
    gray[py1:py2, px1:px2] = 0
    return gray


# ---------------------------------------------------------------------------
# Firemaking Phase (XP-Drop Synchronized)
# ---------------------------------------------------------------------------

def _wait_for_firemaking_xp_drop(
    xp_bar_info,
    prev_digits_mask,
    drop_boxes,
    chat_info=None,
    prev_chat_state=None,
    prev_icon_y=None,
    ui_scale=1.0,
    max_wait=30.0,
):
    """
    Wait STRICTLY until the fire actually catches (proving the log on the ground burned!).
    Never treats slot emptiness as completion — Phase 1 already confirmed the log dropped onto the ground;
    Phase 2 waits as long as needed (up to `max_wait`, e.g. 30s for slow Level 1-5 rolls).

    Detects ANY of these 3 independent confirmation signals:
      1. XP counter bar white digits changing (e.g. '2,168' -> '2,208') for 2 consecutive checks.
      2. A NEW floating Firemaking XP icon (`images/fm_xp_icon.png`) appearing in the XP drop region.
      3. Chatbox confirmation:
         - Bottom game message updates to "The fire catches and the logs begin to burn."
           (pure-black game line spanning 42%..62% of chatbox width, rejecting shorter
           "You attempt to light the logs." ~33% and wider "[Why Lag]..." ~80%), OR
         - Firemaking Level-Up dialogue appears (blue dialogue text >= 100 px).

    Returns (got_confirm: bool, reason: str).
    """
    start = time.time()
    digits_box = xp_bar_info["digits_box"] if xp_bar_info is not None else None
    icon_absent_frames = 0 if prev_icon_y is not None else 2
    digits_changed_streak = 0
    chat_burn_streak = 0
    min_burn_ink = max(350, int(round(720 * (float(ui_scale) ** 2))))
    prev_blue_px = prev_chat_state["total_blue_px"] if prev_chat_state is not None else 0

    while running and (time.time() - start) < max_wait:
        elapsed = time.time() - start

        # Signal 1: XP counter bar white digits changed (0 background bleed; 100% immune to scenery)
        if digits_box is not None and prev_digits_mask is not None:
            cur_mask = _snapshot_xp_digits_white_mask(digits_box)
            if cur_mask.shape == prev_digits_mask.shape:
                diff_px = int(np.count_nonzero(cur_mask != prev_digits_mask))
                if diff_px >= 6:
                    digits_changed_streak += 1
                    if digits_changed_streak >= 2:
                        return True, f"xp_bar_changed (diff={diff_px}px, {elapsed:.2f}s)"
                else:
                    digits_changed_streak = 0

        # Signal 2: Floating Firemaking XP drop icon (`[fire] XX`)
        found_y = None
        for box in drop_boxes:
            m = detect_fm_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
            if m is not None:
                found_y = m[2]
                break

        if found_y is None:
            icon_absent_frames += 1
            if icon_absent_frames >= 2:
                prev_icon_y = None
        else:
            icon_absent_frames = 0
            # Fresh icon if previous icon had already cleared, OR a new lower icon spawned (drops float upward: new_y > prev_y)
            if prev_icon_y is None or found_y > prev_icon_y + 18:
                return True, f"fm_xp_icon (y={found_y}, {elapsed:.2f}s)"
            prev_icon_y = found_y

        # Signal 3: Chatbox message ("The fire catches and the logs begin to burn.") or Level-Up dialogue
        if chat_info is not None and prev_chat_state is not None:
            cur_chat = _snapshot_chatbox_fire_state(chat_info)
            if cur_chat is not None:
                # 3A: Firemaking Level-Up dialogue popped up -> fire definitely caught!
                if cur_chat["total_blue_px"] >= 100 and prev_blue_px < 60:
                    return True, f"chat_levelup (blue={cur_chat['total_blue_px']}px, {elapsed:.2f}s)"

                # 3B: "The fire catches and the logs begin to burn." printed on bottom line
                prev_two = prev_chat_state.get("two_lines_ink_mask", prev_chat_state["bottom_ink_mask"])
                cur_two = cur_chat.get("two_lines_ink_mask", cur_chat["bottom_ink_mask"])
                two_diff = int(np.count_nonzero(cur_two != prev_two)) if cur_two.shape == prev_two.shape else 999

                if two_diff >= 45 and classify_firemaking_chat_line(cur_chat.get("line_gray"), ui_scale=ui_scale) == "fire_catches":
                    return True, f"chat_fire_catches_exact ({elapsed:.2f}s)"

                prev_ink = prev_chat_state["bottom_ink_mask"]
                cur_ink = cur_chat["bottom_ink_mask"]
                if cur_ink.shape == prev_ink.shape:
                    ink_diff = int(np.count_nonzero(cur_ink != prev_ink))
                    w_ratio = cur_chat["line_width_ratio"]
                    if (
                        ink_diff >= 120
                        and cur_chat["line_blue_px"] <= 8
                        and 0.42 <= w_ratio <= 0.62
                        and cur_chat["line_ink_px"] >= min_burn_ink
                    ):
                        chat_burn_streak += 1
                        if chat_burn_streak >= 2:
                            return (
                                True,
                                f"chat_fire_caught (w={w_ratio:.2%}, ink={cur_chat['line_ink_px']}, {elapsed:.2f}s)",
                            )
                    else:
                        chat_burn_streak = 0

        time.sleep(0.08)

    return False, "timeout"


def burn_inventory_logs(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    last_tile_box,
    ensure_inv_open_fn=None,
):
    """
    Two-Phase XP-Drop + Chatbox Synchronized Firemaking (scans ALL 28 slots live — no static slot lock!):
      1. Ensures the Inventory tab is open (auto-switches back if user clicked Skills/Prayer/etc.).
      2. Locates Tinderbox dynamically via masked RGBA template matching.
      3. Scans ALL 28 inventory slots live and selects EVERY burnable log slot (skipping Tinderbox,
         all axes via `is_axe_slot`, and any non-log items). Burns regular logs before higher-tier
         special logs (`oak`, `willow`, etc.) so mid-round FM level-ups unlock higher logs immediately!
      4. For each burnable log slot:
         - Checks active fire on current tile before every log and steps off if needed.
         - Phase 1 (<= 1.25s): Confirms the log slot emptied (log dropped onto the ground).
           If still occupied, moves to a verified fire-free clear tile and retries (if it still
           cannot be burned due to insufficient Firemaking level, skips cleanly without looping!).
         - Phase 2 (<= 30s): Waits STRICTLY for fire confirmation (XP bar change, floating Firemaking
           XP icon, chatbox "The fire catches and the logs begin to burn.", or Level-Up dialogue).
         - Waits ~1 OSRS tick (0.55-0.75s) AFTER confirmation before lighting the next log.
      Returns (fires_lit, updated_last_tile_box).
    """
    global status_text
    ui_scale = get_ui_scale_fn()
    panel_left = get_panel_left_fn()

    # Always switch back to Inventory tab before scanning for Tinderbox & logs!
    if ensure_inv_open_fn is not None and not ensure_inv_open_fn():
        status_text = "OPEN INV TAB!"
        print("[AutoWoodcut] Could not switch back to Inventory tab before Firemaking.")
        return 0, last_tile_box

    shot0 = pyautogui.screenshot()
    scr0 = cv2.cvtColor(np.array(shot0), cv2.COLOR_RGB2BGR)
    sh, sw = scr0.shape[:2]

    inv_state = capture_inventory_state(get_slots_fn, ui_scale=ui_scale, screen_bgr=scr0)
    tb_match = find_tinderbox_slot(inv_state, ui_scale=ui_scale)
    if tb_match is None:
        status_text = "NO TINDERBOX!"
        print("[AutoWoodcut] Inventory full, but could not find Tinderbox in inventory! Make sure a Tinderbox is visible.")
        return 0, last_tile_box

    tb_rc, tb_click_box, tb_score = tb_match

    # Locate XP counter bar & floating XP drop search boxes once at start of Firemaking phase
    xp_bar_info = locate_xp_counter_bar(scr0, ui_scale=ui_scale)
    if xp_bar_info is not None:
        drop_boxes = [xp_bar_info["drop_column"]]
        print(
            f"[AutoWoodcut] Starting Firemaking! Tinderbox={tb_rc} (conf={tb_score:.3f}), "
            f"XP bar anchored at {xp_bar_info['icon_box']} (conf={xp_bar_info['score']:.3f})"
        )
    else:
        drop_boxes = _get_fallback_xp_drop_boxes(sw, sh, panel_left, ui_scale=ui_scale)
        print(
            f"[AutoWoodcut] Starting Firemaking! Tinderbox={tb_rc} (conf={tb_score:.3f}), "
            "XP counter bar hidden -> watching floating Firemaking XP icon regions."
        )

    # Scan ALL 28 slots LIVE every round (never limited by starting inventory occupancy!).
    # Burn regular logs first, then special (<x>) logs so FM level-ups during regular logs unlock higher tiers.
    ordered_slots = get_slots_fn(zigzag=True, detect_hw_base=26, detect_hh_base=24)
    regular_log_slots = []
    special_log_slots = []
    for row, col, detect_box, click_box in ordered_slots:
        rc = (row, col)
        if rc == tb_rc:
            continue
        info = inv_state.get(rc)
        if not (info and info["occupied"]):
            continue
        tier = classify_log_tier(info["bgr"], ui_scale=ui_scale)
        if tier == "regular":
            regular_log_slots.append((rc, detect_box, click_box))
        elif tier == "special":
            special_log_slots.append((rc, detect_box, click_box))

    log_slots = regular_log_slots + special_log_slots
    if not log_slots:
        print("[AutoWoodcut] No burnable log slots found in inventory.")
        return 0, last_tile_box
    print(
        f"[AutoWoodcut] Found {len(log_slots)} log slots to burn "
        f"(regular={len(regular_log_slots)}, special={len(special_log_slots)})."
    )

    # Locate chatbox parchment bounds (normal chatbox, height ~150..178px; refreshed after Phase 1 if a level-up banner was up)
    chat_info = locate_chatbox_bounds(scr0)
    if chat_info is not None:
        cb_h = chat_info["box"][3] - chat_info["box"][1]
        if cb_h > int(round(178 * ui_scale)):
            # Level-up dialogue was currently covering chatbox; will re-anchor once dismissed after first click
            chat_info = None
        else:
            print(f"[AutoWoodcut] Chatbox anchored at {chat_info['box']} for fire-caught & level-up message detection.")

    fires_lit = 0
    consecutive_fails = 0
    total_logs = len(log_slots)
    is_marked_mode = (mode == "marked")
    used_red_centers = []
    net_offset_tiles = [0.0, 0.0]
    green_to_red_tiles = None

    init_tile, found_fresh0 = _get_player_tile_with_fallback(scr0, panel_left, last_tile_box)
    if found_fresh0:
        last_tile_box = init_tile

    wx0, wy0, _ = detect_compass_west_vec(scr0, panel_left=panel_left)

    # In MARKED mode, record relative (Green -> Red) offset before walking to Red fire start tiles!
    if is_marked_mode:
        tw0 = max(24, init_tile[2] - init_tile[0])
        th0 = max(24, init_tile[3] - init_tile[1])
        greens0 = detect_marked_tiles(scr0, "green", panel_left=panel_left)
        reds0 = detect_marked_tiles(scr0, "red", panel_left=panel_left)
        if greens0 and reds0:
            gx_mean = float(np.mean([g["center"][0] for g in greens0]))
            gy_mean = float(np.mean([g["center"][1] for g in greens0]))
            rx_mean = float(np.mean([r["center"][0] for r in reds0]))
            ry_mean = float(np.mean([r["center"][1] for r in reds0]))
            green_to_red_tiles = ((rx_mean - gx_mean) / tw0, (ry_mean - gy_mean) / th0)

        if reds0:
            last_tile_box = _move_off_blocked_fire_tile(
                click_fn=click_fn,
                panel_left=panel_left,
                last_tile_box=last_tile_box,
                reason_label="MARKED mode -> starting Firemaking on Red tile",
                prefer_long_fireline=True,
                prefer_red_tiles=True,
                used_red_centers=used_red_centers,
                net_offset_tiles=net_offset_tiles,
            )
        else:
            fl_box0, fl_rw0, cur_rw0, fl_west0 = find_best_fireline_start_tile(scr0, init_tile, panel_left=panel_left)
            if fl_box0 is not None and (cur_rw0 == 0 or (cur_rw0 < 4 and fl_rw0 >= cur_rw0 + 2)):
                last_tile_box = _move_off_blocked_fire_tile(
                    click_fn=click_fn,
                    panel_left=panel_left,
                    last_tile_box=last_tile_box,
                    reason_label=f"No Red tiles visible -> best fireline (cur={cur_rw0}t -> best={fl_rw0}t)",
                    prefer_long_fireline=True,
                    prefer_red_tiles=False,
                    net_offset_tiles=net_offset_tiles,
                )
    else:
        # AUTO mode: before lighting the first log, walk to the best unobstructed straight-line runway if cur_runway < 4
        fl_box0, fl_rw0, cur_rw0, fl_west0 = find_best_fireline_start_tile(scr0, init_tile, panel_left=panel_left)
        if fl_box0 is not None and (cur_rw0 == 0 or (cur_rw0 < 4 and fl_rw0 >= cur_rw0 + 2)):
            last_tile_box = _move_off_blocked_fire_tile(
                click_fn=click_fn,
                panel_left=panel_left,
                last_tile_box=last_tile_box,
                reason_label=f"Better fireline start (cur={cur_rw0}t -> best={fl_rw0}t)",
                prefer_long_fireline=True,
                prefer_red_tiles=False,
                net_offset_tiles=net_offset_tiles,
            )
        else:
            print(
                f"[AutoWoodcut] Starting Firemaking right here (runway={cur_rw0}t along west=({fl_west0[0]:+.2f},{fl_west0[1]:+.2f}))."
            )

    for rc, detect_box, log_click_box in log_slots:
        if not running:
            break

        if ensure_inv_open_fn is not None:
            ensure_inv_open_fn()

        if not _check_single_slot_occupied(detect_box, ui_scale=ui_scale):
            continue

        status_text = f"FIRE {fires_lit + 1}/{total_logs}"
        burned = False

        for attempt in range(4):
            if not running:
                break

            # On retry -> ALWAYS move to a verified fire-free clear tile (prioritizing Red tiles in MARKED mode!)
            if attempt > 0:
                last_tile_box = _move_off_blocked_fire_tile(
                    click_fn=click_fn,
                    panel_left=panel_left,
                    last_tile_box=last_tile_box,
                    reason_label=f"Blocked/fire tile on {rc} (attempt {attempt})",
                    prefer_long_fireline=True,
                    prefer_red_tiles=is_marked_mode,
                    used_red_centers=used_red_centers,
                    net_offset_tiles=net_offset_tiles,
                )
            else:
                # Before EVERY log, fast-check if we're currently standing on an active fire!
                if last_tile_box is not None:
                    tx1, ty1, tx2, ty2 = last_tile_box
                    tshot = pyautogui.screenshot(region=(max(0, tx1), max(0, ty1), max(4, tx2 - tx1), max(4, ty2 - ty1)))
                    tbgr = cv2.cvtColor(np.array(tshot), cv2.COLOR_RGB2BGR)
                    if _tile_has_active_fire(tbgr, (0, 0, tbgr.shape[1], tbgr.shape[0])):
                        last_tile_box = _move_off_blocked_fire_tile(
                            click_fn=click_fn,
                            panel_left=panel_left,
                            last_tile_box=last_tile_box,
                            reason_label="Standing on active fire",
                            prefer_long_fireline=True,
                            prefer_red_tiles=is_marked_mode,
                            used_red_centers=used_red_centers,
                            net_offset_tiles=net_offset_tiles,
                        )

            # Snapshot XP bar digits & any still-floating FM XP icon BEFORE clicking Tinderbox -> Log
            prev_digits_mask = (
                _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                if xp_bar_info is not None
                else None
            )
            prev_icon_y = None
            for box in drop_boxes:
                m = detect_fm_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
                if m is not None:
                    prev_icon_y = m[2]
                    break

            # Ensure Inventory tab is active right before clicking Tinderbox -> Log
            if ensure_inv_open_fn is not None:
                ensure_inv_open_fn()

            # Snapshot chatbox right before clicking so we detect "You can't light a fire here." instantly!
            pre_click_chat = _snapshot_chatbox_fire_state(chat_info) if chat_info is not None else None

            # Click Tinderbox -> Click Log
            status_text = f"FIRE {fires_lit + 1}/{total_logs}"
            click_fn(tb_click_box)
            time.sleep(random.uniform(0.14, 0.22))
            if not running:
                break
            click_fn(log_click_box)

            # Phase 1: Confirm the log actually left the inventory slot (dropped on ground to start lighting).
            # Also detects "You can't light a fire here." immediately (~0.3s) so we move off fire tiles fast!
            drop_start = time.time()
            log_dropped = False
            cant_light_here = False
            while running and (time.time() - drop_start) < 1.25:
                time.sleep(0.10)
                if not _check_single_slot_occupied(detect_box, ui_scale=ui_scale):
                    log_dropped = True
                    break
                if chat_info is not None and pre_click_chat is not None:
                    c_now = _snapshot_chatbox_fire_state(chat_info)
                    if c_now is not None:
                        p2 = pre_click_chat.get("two_lines_ink_mask", pre_click_chat["bottom_ink_mask"])
                        c2 = c_now.get("two_lines_ink_mask", c_now["bottom_ink_mask"])
                        if (c2.shape != p2.shape or int(np.count_nonzero(c2 != p2)) >= 35):
                            if classify_firemaking_chat_line(c_now.get("line_gray"), ui_scale=ui_scale) == "cant_light":
                                cant_light_here = True
                                break

            if not log_dropped:
                why = "chat: 'You can't light a fire here.'" if cant_light_here else "blocked tile / missed click"
                print(f"[AutoWoodcut] Slot {rc} stayed occupied ({why}) -> moving to clear tile & retrying.")
                continue

            # Phase 2: Log is on the ground and lighting is in progress -> wait STRICTLY for confirmation:
            #   - XP bar digits change, OR
            #   - Floating Firemaking XP icon (`[fire] XX`), OR
            #   - Chatbox message "The fire catches and the logs begin to burn." / Level-Up dialogue!
            # Snapshot chatbox bottom line right after "You attempt to light the logs." appears (~0.15s after drop)
            if chat_info is None:
                cb_shot = pyautogui.screenshot()
                cb_scr = cv2.cvtColor(np.array(cb_shot), cv2.COLOR_RGB2BGR)
                cand_chat = locate_chatbox_bounds(cb_scr)
                if cand_chat is not None and (cand_chat["box"][3] - cand_chat["box"][1]) <= int(round(178 * ui_scale)):
                    chat_info = cand_chat
            prev_chat_state = _snapshot_chatbox_fire_state(chat_info) if chat_info is not None else None

            status_text = f"WAIT FIRE {fires_lit + 1}/{total_logs}"
            got_xp, reason = _wait_for_firemaking_xp_drop(
                xp_bar_info=xp_bar_info,
                prev_digits_mask=prev_digits_mask,
                drop_boxes=drop_boxes,
                chat_info=chat_info,
                prev_chat_state=prev_chat_state,
                prev_icon_y=prev_icon_y,
                ui_scale=ui_scale,
                max_wait=30.0,
            )

            if got_xp:
                burned = True
                fires_lit += 1
                consecutive_fails = 0
                # Each lit fire automatically steps the character 1 tile West along (wx0, wy0)
                net_offset_tiles[0] += wx0
                net_offset_tiles[1] += wy0
                print(f"[AutoWoodcut] Fire {fires_lit}/{total_logs} lit! ({reason})")
                # Wait ~1 OSRS tick (0.55-0.75s) so character finishes stepping 1 tile onto the next clear tile
                time.sleep(random.uniform(0.55, 0.75))
                break

            # 30s passed without seeing an XP drop (e.g. interrupted or XP UI completely disabled)
            print(f"[AutoWoodcut] No Firemaking XP drop seen after 30s for slot {rc} -> stepping clear & continuing.")
            break

        if not burned and running:
            consecutive_fails += 1
            print(f"[AutoWoodcut] Slot {rc} could not be burned (blocked or FM level too low; consecutive_fails={consecutive_fails}).")
            if consecutive_fails >= 3:
                status_text = "FM LVL / BLOCKED"
                print("[AutoWoodcut] 3 consecutive logs could not be burned (FM level too low for remaining logs or area blocked); exiting firemaking phase.")
                break

    print(f"[AutoWoodcut] Firemaking phase finished! Lit {fires_lit}/{total_logs} fires.")
    time.sleep(random.uniform(0.40, 0.60))

    # In MARKED mode, walk the character back to the original Green marked tiles (even if firemaking
    # carried us way West off-screen from the Green tiles!)
    if is_marked_mode and running and (fires_lit > 0 or np.hypot(*net_offset_tiles) >= 2.0):
        last_tile_box = _return_to_green_tiles(
            click_fn=click_fn,
            panel_left=panel_left,
            last_tile_box=last_tile_box,
            net_offset_tiles=net_offset_tiles,
            green_to_red_tiles=green_to_red_tiles,
        )

    return fires_lit, last_tile_box


# ---------------------------------------------------------------------------
# Main Woodcutting + Firemaking Loop
# ---------------------------------------------------------------------------

def autowoodcut_worker(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """
    Main Woodcutting + Firemaking loop (toggled by F4):
      1. Ensures the Inventory tab is open and snapshots starting inventory:
         - Locks the Tinderbox (`images/tinderbox.png`) and all starting non-log gear/axes.
         - Leaves empty slots AND pre-existing logs (`images/logs.png`) unlocked for firemaking.
      2. Chops nearest standing leafy tree around the player's Cyan Tile (#00FFFF) at any camera angle:
         - If you switch to another side-panel tab mid-run, never misreads that tab as a full inventory,
           and automatically switches back to the Inventory tab between trees and before Firemaking.
      3. When inventory hits 28/28, runs XP-drop + chatbox synchronized Firemaking.
      4. Seamlessly returns to chopping once logs are burned!
    """
    global running, status_text
    status_text = "STARTING"
    ui_scale = get_ui_scale_fn()

    # Startup diagnostic check (no static locked_slots — every firemaking round dynamically scans all 28 slots!)
    if ensure_inv_open_fn is not None:
        ensure_inv_open_fn()

    init_inv = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
    tb_match = find_tinderbox_slot(init_inv, ui_scale=ui_scale)
    tb_rc = tb_match[0] if tb_match is not None else None
    init_logs = sum(
        1 for rc, info in init_inv.items()
        if info["occupied"] and rc != tb_rc and is_logs_slot(info["bgr"], ui_scale=ui_scale)
    )
    init_axes = sum(
        1 for rc, info in init_inv.items()
        if info["occupied"] and is_axe_slot(info["bgr"], ui_scale=ui_scale)
    )

    if tb_rc is not None:
        print(
            f"[AutoWoodcut] Tinderbox detected at {tb_rc} (axes={init_axes}, logs={init_logs}). "
            "Firemaking will dynamically burn ALL burnable logs across all 28 slots when full."
        )
    else:
        print(
            f"[AutoWoodcut] Warning: Tinderbox not detected at startup (axes={init_axes}, logs={init_logs}). "
            "Put a Tinderbox in your inventory before it fills up."
        )

    last_tile_box = None
    blacklist = []
    just_finished_firemaking = False
    empty_tree_scans = 0
    xp_bar_info = None
    chat_info = None
    # Rolling window of observed inter-log durations (sec) for the adaptive 90% log-chance timeout
    log_intervals = deque(maxlen=20)

    while running:
        try:
            ui_scale = get_ui_scale_fn()
            panel_left = get_panel_left_fn()

            # Always switch back to Inventory tab before checking fullness / starting the next tree
            if ensure_inv_open_fn is not None and not ensure_inv_open_fn():
                status_text = "OPEN INV TAB"
                time.sleep(0.30)
                continue

            # Check inventory fullness first
            inv_now = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
            occupied_count = sum(1 for info in inv_now.values() if info["occupied"])

            if occupied_count >= 28:
                fires_lit, last_tile_box = burn_inventory_logs(
                    get_slots_fn=get_slots_fn,
                    click_fn=click_fn,
                    get_panel_left_fn=get_panel_left_fn,
                    get_ui_scale_fn=get_ui_scale_fn,
                    last_tile_box=last_tile_box,
                    ensure_inv_open_fn=ensure_inv_open_fn,
                )
                just_finished_firemaking = fires_lit > 0
                empty_tree_scans = 0
                if not running:
                    break
                if fires_lit == 0:
                    # Avoid tight retry spam if inventory is full of unburnable logs (FM lvl too low) or missing Tinderbox
                    time.sleep(2.0)
                continue

            # Capture full screen to locate player cyan tile, XP bar, chatbox, and nearby standing trees
            shot = pyautogui.screenshot()
            screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
            sh, sw = screen_bgr.shape[:2]

            if xp_bar_info is None:
                xp_bar_info = locate_xp_counter_bar(screen_bgr, ui_scale=ui_scale)
                if xp_bar_info is not None:
                    print(f"[AutoWoodcut] Anchored XP bar at {xp_bar_info['icon_box']} for Woodcutting XP detection.")
            if chat_info is None:
                cand_chat = locate_chatbox_bounds(screen_bgr)
                if cand_chat is not None and (cand_chat["box"][3] - cand_chat["box"][1]) <= int(round(178 * ui_scale)):
                    chat_info = cand_chat
                    print(f"[AutoWoodcut] Anchored chatbox at {chat_info['box']} for swing/'You get some <x> logs.' detection.")

            wc_drop_boxes = (
                [xp_bar_info["drop_column"]]
                if xp_bar_info is not None
                else _get_fallback_xp_drop_boxes(sw, sh, panel_left, ui_scale=ui_scale)
            )

            tile_box, found_fresh = _get_player_tile_with_fallback(screen_bgr, panel_left, last_tile_box)
            if found_fresh:
                last_tile_box = tile_box

            # Prune expired blacklist entries
            now = time.time()
            blacklist = [(bx, by, exp) for (bx, by, exp) in blacklist if exp > now]

            trees = detect_standing_trees(screen_bgr, tile_box, panel_left=panel_left, blacklist=blacklist)

            # Never hang if blacklist temporarily excluded the only visible trees
            if not trees and blacklist:
                blacklist.clear()
                trees = detect_standing_trees(screen_bgr, tile_box, panel_left=panel_left, blacklist=None)

            # In MARKED mode, prioritize trees nearest to Green (#00FF00) marked tiles!
            if mode == "marked":
                greens = detect_marked_tiles(screen_bgr, "green", panel_left=panel_left)
                if greens:
                    green_trees = select_trees_near_green_tiles(trees, greens, tile_box, max_green_dist_tiles=3.8)
                    if green_trees:
                        trees = green_trees
                    else:
                        # All trees beside the Green markers are currently stumps -> wait cleanly for respawn!
                        status_text = "WAIT GREEN TREE"
                        time.sleep(0.35)
                        continue
                else:
                    # Green markers scrolled off-screen -> walk back East/home to find them!
                    print("[AutoWoodcut] MARKED mode: Green tiles not visible -> returning to Green tiles.")
                    last_tile_box = _return_to_green_tiles(
                        click_fn=click_fn,
                        panel_left=panel_left,
                        last_tile_box=last_tile_box,
                        net_offset_tiles=[-5.0, 0.0],
                        green_to_red_tiles=None,
                    )
                    continue

            if not trees:
                empty_tree_scans += 1
                if just_finished_firemaking or empty_tree_scans >= 3:
                    grass_box = find_open_grass_tile(
                        screen_bgr, tile_box, panel_left=panel_left, prefer_east=just_finished_firemaking
                    )
                    if grass_box is not None:
                        status_text = "WALK TO TREES"
                        print("[AutoWoodcut] No trees in view -> stepping to open grass to find trees.")
                        click_fn(grass_box)
                        just_finished_firemaking = False
                        empty_tree_scans = 0
                        time.sleep(random.uniform(1.2, 1.6))
                        continue

                status_text = "WAIT TREES"
                time.sleep(0.35)
                continue

            empty_tree_scans = 0
            just_finished_firemaking = False

            # Snapshot XP bar digits, floating WC XP icon, and chatbox bottom line BEFORE clicking the tree
            prev_digits_mask = (
                _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                if xp_bar_info is not None
                else None
            )
            prev_wc_icon_y = None
            for box in wc_drop_boxes:
                m = detect_wc_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
                if m is not None:
                    prev_wc_icon_y = m[2]
                    break
            prev_chat_state = _snapshot_chatbox_fire_state(chat_info) if chat_info is not None else None
            prev_blue_px = prev_chat_state["total_blue_px"] if prev_chat_state is not None else 0

            # Pick the nearest standing tree
            target = trees[0]
            tx, ty = target["center"]
            status_text = f"WALK TREE ({occupied_count}/28)"
            click_fn(target["click_box"])
            print(
                f"[AutoWoodcut] Chopping nearest tree at ({tx},{ty}) "
                f"dist={target['dist_tiles']:.1f}t rad={target['radius']:.0f} (inv={occupied_count}/28)"
            )

            # Two-Phase Woodcutting Monitor:
            #   Phase 1 (Walking -> "You swing your axe at the tree."):
            #     Tracks 3D ground motion around the player tile. Once the character stops moving,
            #     "You swing your axe at the tree." must appear within ~1.25s; if it does NOT appear,
            #     we immediately know it clicked an empty spot/stump and blacklist + retry without stalling!
            #   Phase 2 (Actively Chopping):
            #     NEVER leaves the tree prematurely! Waits up to 25s per log for Woodcutting XP drop OR
            #     "You get some <x> logs." OR Level-Up OR inventory +1, and stays on multi-log trees until felled!
            chop_start = time.time()
            last_progress_time = chop_start
            last_canopy_check = chop_start
            swinging = False
            gained_any_log = False
            last_occ = occupied_count
            digits_changed_streak = 0
            wc_icon_absent_frames = 0 if prev_wc_icon_y is not None else 2

            # Movement tracking for Phase 1 (detect when character stops walking beside target)
            prev_bg_gray = _capture_player_surround_gray(tile_box, sw, sh)
            last_motion_check = chop_start
            was_moving = False
            stopped_since = None

            walk_timeout = min(9.0, max(5.2, 3.6 + target["dist_tiles"] * 0.55))
            chop_per_log_timeout, est_mean, est_p = compute_chop_timeout_90(log_intervals, confidence=0.90)
            hard_max_cycle = 90.0  # Generous cap for multi-log Oak/Willow/Yew trees
            time.sleep(random.uniform(0.35, 0.45))

            while running:
                now = time.time()
                if (now - chop_start) >= hard_max_cycle:
                    break

                log_gained_reason = None
                log_msg_kind = None

                # --- Signal A: Chatbox ("You swing your axe..." / "You get some <x> logs." / Level-Up) ---
                if chat_info is not None and prev_chat_state is not None:
                    cur_chat = _snapshot_chatbox_fire_state(chat_info)
                    if cur_chat is not None:
                        if cur_chat["total_blue_px"] >= 100 and prev_blue_px < 60:
                            log_gained_reason = f"wc_levelup (blue={cur_chat['total_blue_px']}px)"
                        else:
                            # Compare bottom 2 lines so back-to-back identical lines ("You swing..." twice) still register!
                            prev_two = prev_chat_state.get("two_lines_ink_mask", prev_chat_state["bottom_ink_mask"])
                            cur_two = cur_chat.get("two_lines_ink_mask", cur_chat["bottom_ink_mask"])
                            ink_diff = (
                                int(np.count_nonzero(cur_two != prev_two))
                                if cur_two.shape == prev_two.shape
                                else 999
                            )
                            if ink_diff >= 35:
                                kind = classify_woodcut_chat_line(cur_chat["line_gray"], ui_scale=ui_scale)
                                if kind == "swing" and not swinging:
                                    swinging = True
                                    stopped_since = None
                                    last_progress_time = now
                                    prev_chat_state = cur_chat
                                    prev_blue_px = cur_chat["total_blue_px"]
                                    status_text = f"CHOP ({last_occ}/28)"
                                    print("[AutoWoodcut] Chat: 'You swing your axe at the tree.' -> waiting patiently for log/XP...")
                                elif kind in ("get_regular_logs", "get_special_logs"):
                                    log_msg_kind = kind
                                    log_gained_reason = f"chat_{kind}"
                                    prev_chat_state = cur_chat
                                    prev_blue_px = cur_chat["total_blue_px"]

                # --- Signal B: XP Counter Bar white digits changed ---
                if log_gained_reason is None and xp_bar_info is not None and prev_digits_mask is not None:
                    cur_mask = _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                    if cur_mask.shape == prev_digits_mask.shape:
                        diff_px = int(np.count_nonzero(cur_mask != prev_digits_mask))
                        if diff_px >= 6:
                            digits_changed_streak += 1
                            if digits_changed_streak >= 2:
                                log_gained_reason = f"xp_bar_changed (diff={diff_px}px)"
                                prev_digits_mask = cur_mask
                                digits_changed_streak = 0
                        else:
                            digits_changed_streak = 0

                # --- Signal C: Floating Woodcutting XP Icon (`[green tree] XX`) ---
                if log_gained_reason is None:
                    found_wc_y = None
                    for box in wc_drop_boxes:
                        m = detect_wc_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
                        if m is not None:
                            found_wc_y = m[2]
                            break
                    if found_wc_y is None:
                        wc_icon_absent_frames += 1
                        if wc_icon_absent_frames >= 2:
                            prev_wc_icon_y = None
                    else:
                        wc_icon_absent_frames = 0
                        if prev_wc_icon_y is None or found_wc_y > prev_wc_icon_y + 18:
                            log_gained_reason = f"wc_xp_icon (y={found_wc_y})"
                        prev_wc_icon_y = found_wc_y

                # --- Signal D: Inventory occupied slot count increased (only when Inventory tab is open!) ---
                cur_occ = last_occ
                if is_inv_open_fn is None or is_inv_open_fn():
                    inv_poll = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
                    cur_occ = sum(1 for info in inv_poll.values() if info["occupied"])
                    if cur_occ >= 28:
                        print("[AutoWoodcut] Inventory reached 28/28! Switching to Firemaking...")
                        break
                    if cur_occ > last_occ and log_gained_reason is None:
                        log_gained_reason = f"inv_gained ({last_occ}->{cur_occ})"

                # --- Handle Log Chopped! ---
                if log_gained_reason is not None:
                    # Record pure chop duration (from swing start or previous log -> this log) to adapt 90% timeout!
                    if swinging:
                        chop_dt = max(1.2, min(35.0, now - last_progress_time))
                        log_intervals.append(chop_dt)
                        chop_per_log_timeout, est_mean, est_p = compute_chop_timeout_90(log_intervals, confidence=0.90)
                    gained_any_log = True
                    swinging = True
                    stopped_since = None
                    last_progress_time = now
                    if cur_occ > last_occ:
                        last_occ = cur_occ
                    else:
                        # Refresh inv count shortly after XP/chat drop so inventory reflects the new log
                        time.sleep(0.18)
                        if is_inv_open_fn is None or is_inv_open_fn():
                            inv_chk = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
                            last_occ = sum(1 for info in inv_chk.values() if info["occupied"])
                    status_text = f"CHOP ({last_occ}/28)"
                    print(
                        f"[AutoWoodcut] Log chopped! ({log_gained_reason}, inv={last_occ}/28, "
                        f"mean={est_mean:.1f}s, p={est_p*100:.0f}%, t90={chop_per_log_timeout:.1f}s)"
                    )

                    if last_occ >= 28:
                        print("[AutoWoodcut] Inventory reached 28/28! Switching to Firemaking...")
                        break

                    # Refresh baselines for detecting subsequent logs on multi-log trees (Oak/Willow/Yew)
                    if xp_bar_info is not None:
                        prev_digits_mask = _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                        digits_changed_streak = 0
                    if chat_info is not None:
                        ref_chat = _snapshot_chatbox_fire_state(chat_info)
                        if ref_chat is not None:
                            if log_msg_kind is None:
                                log_msg_kind = classify_woodcut_chat_line(ref_chat["line_gray"], ui_scale=ui_scale)
                            prev_chat_state = ref_chat
                            prev_blue_px = ref_chat["total_blue_px"]

                    # Regular 1-log tree ("You get some logs.") ALWAYS fells after 1 log -> advance immediately!
                    if log_msg_kind == "get_regular_logs":
                        time.sleep(random.uniform(0.20, 0.32))
                        break

                    # For Oak/Willow/Teak/Maple/Yew ("You get some <x> logs.") or XP-only signal:
                    # Wait briefly for stump transition, then check if a tree canopy is still right beside us!
                    time.sleep(random.uniform(0.28, 0.40))
                    chk_shot = pyautogui.screenshot()
                    chk_bgr = cv2.cvtColor(np.array(chk_shot), cv2.COLOR_RGB2BGR)
                    chk_tile, found_fresh = _get_player_tile_with_fallback(chk_bgr, panel_left, last_tile_box)
                    if found_fresh:
                        last_tile_box = chk_tile
                    nearby_trees = detect_standing_trees(chk_bgr, chk_tile, panel_left=panel_left)
                    if not any(t["dist_tiles"] <= 2.25 for t in nearby_trees):
                        # Tree fell into a stump -> advance immediately to next tree!
                        break
                    last_canopy_check = time.time()
                    continue

                # --- Phase 1 Movement-Stopped Verification (detects clicking an empty spot / stump!) ---
                # Normally "You swing your axe at the tree." prints immediately once the character stops
                # moving beside the tree. If the player stops moving for >= 1.25s without that message
                # (and chatbox is anchored), we clicked an empty spot -> blacklist & retry immediately!
                if not swinging and not gained_any_log and chat_info is not None and (now - last_motion_check) >= 0.18:
                    last_motion_check = now
                    cur_bg_gray = _capture_player_surround_gray(tile_box, sw, sh)
                    if prev_bg_gray is not None and cur_bg_gray is not None and cur_bg_gray.shape == prev_bg_gray.shape:
                        motion = float(np.mean(np.abs(cur_bg_gray.astype(np.float32) - prev_bg_gray.astype(np.float32))))
                        if motion >= 2.8:
                            was_moving = True
                            stopped_since = None
                        elif motion < 2.0:
                            if stopped_since is None:
                                stopped_since = now
                            stopped_dur = now - stopped_since
                            # If walked and stopped for >= 1.25s, OR never moved at all for >= 1.8s -> missed tree!
                            if (was_moving and stopped_dur >= 1.25) or (not was_moving and (now - chop_start) >= 1.8 and stopped_dur >= 1.25):
                                blacklist.append((tx, ty, now + 12.0))
                                print(
                                    f"[AutoWoodcut] Stopped moving ({stopped_dur:.2f}s) without 'You swing your axe at the tree.' "
                                    f"-> empty spot/missed tree at ({tx},{ty})! Blacklisting & retrying."
                                )
                                break
                    prev_bg_gray = cur_bg_gray

                # --- Periodic stump check while actively swinging (in case another player felled our tree!) ---
                if swinging and (now - last_canopy_check) >= 1.8 and (now - last_progress_time) >= 2.0:
                    last_canopy_check = now
                    chk_shot = pyautogui.screenshot()
                    chk_bgr = cv2.cvtColor(np.array(chk_shot), cv2.COLOR_RGB2BGR)
                    chk_tile, found_fresh = _get_player_tile_with_fallback(chk_bgr, panel_left, last_tile_box)
                    if found_fresh:
                        last_tile_box = chk_tile
                    nearby_trees = detect_standing_trees(chk_bgr, chk_tile, panel_left=panel_left)
                    if not any(t["dist_tiles"] <= 2.35 for t in nearby_trees):
                        print("[AutoWoodcut] Tree beside player vanished (felled) -> moving to next tree.")
                        break

                # --- Phase-aware timeout ---
                elapsed_since_progress = now - last_progress_time
                timeout_limit = chop_per_log_timeout if swinging else walk_timeout
                if elapsed_since_progress >= timeout_limit:
                    if not swinging and not gained_any_log:
                        blacklist.append((tx, ty, now + 10.0))
                        print(
                            f"[AutoWoodcut] Never started chopping after {elapsed_since_progress:.1f}s -> "
                            f"blacklisting ({tx},{ty}) for 10s & rescanning."
                        )
                    else:
                        print(
                            f"[AutoWoodcut] Chop wait reached 90%-log-chance timeout "
                            f"({elapsed_since_progress:.1f}s / t90={chop_per_log_timeout:.1f}s, p={est_p*100:.0f}%) -> rescanning trees."
                        )
                    break

                time.sleep(0.10)

        except pyautogui.FailSafeException:
            print("[AutoWoodcut] PyAutoGUI fail-safe triggered (mouse in corner). Stopping.")
            running = False
            break
        except Exception as exc:
            print(f"[AutoWoodcut] Error in loop: {exc}")
            time.sleep(0.25)

    status_text = "OFF"
    print("[AutoWoodcut] Stopped.")


def toggle_autowoodcut(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """Start or stop the F4 auto-woodcutting + firemaking worker thread."""
    global running, worker_thread, status_text
    if not running:
        running = True
        status_text = "STARTING"
        worker_thread = threading.Thread(
            target=autowoodcut_worker,
            args=(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn, is_inv_open_fn, ensure_inv_open_fn),
            daemon=True,
        )
        worker_thread.start()
        print("[AutoWoodcut] STARTED! Press F4 again to stop.")
    else:
        running = False
        status_text = "OFF"
        print("[AutoWoodcut] Stopping...")
