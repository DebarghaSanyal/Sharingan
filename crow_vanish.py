"""
Itachi-style crow vanish for live video calls (Google Meet, Zoom, Teams...).

Press LEFT ALT to make your body break apart into crows that fly away,
leaving the empty room behind. Press LEFT ALT again to bring yourself back.

Pipeline:
    webcam -> MediaPipe (person mask) -> effect -> virtual camera
In Meet: Settings > Video > Camera > "OBS Virtual Camera".

Setup:
    pip install opencv-python numpy "mediapipe==0.10.21" pyvirtualcam
    Windows / macOS: install OBS Studio once (provides the virtual camera driver).
                     On macOS, open OBS and click "Start Virtual Camera" once, then quit OBS.
    Linux:           sudo apt install v4l2loopback-dkms && sudo modprobe v4l2loopback

Run:
    python crow_vanish_itachi.py

Hotkeys: INSERT = toggle timestamp-synchronized replay of the latest 15 seconds
         LEFT ALT = toggle vanish / reappear
                         q = quit   b = re-capture empty background (5 s countdown)
"""
import argparse
import math
import random
import sys
import time
from bisect import bisect_left
from collections import deque

from pathlib import Path
from PIL import Image, ImageSequence


import cv2
import numpy as np

# ----------------------------------------------------------------- settings
W, H, FPS = 1280, 720, 30      # output size (drop to 960x540 if your CPU struggles)
PW, PH = 640, 360              # resolution used for detection / segmentation
SW, SH = 160, 90               # coarse grid used to decide where crows spawn
DISSOLVE_SEC = 1.9             # time for the body to break apart
APPEAR_DELAY, APPEAR_REVEAL = 0.45, 0.9
MAX_CROWS = 120             # fewer, larger birds for clearer silhouettes
BURST_CROWS_PER_FRAME = 4   # controls how quickly the flock builds up
CONVERGE_CROWS = 75         # fewer birds reconstruct the body
CROW_COLOR = np.array([22, 18, 18], np.float32)  # BGR, near-black
ROLLING_BUFFER_SEC = 15
LOOP_MIN_SEC = 2


def trim_recent_frames(recent_frames, capture_time):
    """Keep only frames captured during the rolling time window."""
    cutoff = capture_time - ROLLING_BUFFER_SEC
    while recent_frames and recent_frames[0][0] < cutoff:
        recent_frames.popleft()


def sample_pingpong_clip(loop_clip, loop_times, elapsed):
    """Sample a timestamped clip at 1x elapsed time, then play it in reverse."""
    if not loop_clip:
        return None

    start = loop_times[0]
    duration = loop_times[-1] - start
    if duration <= 0:
        return loop_clip[0][1].copy()

    period = 2.0 * duration
    phase = elapsed % period
    target = start + (phase if phase <= duration else period - phase)

    right = bisect_left(loop_times, target)
    if right <= 0:
        return loop_clip[0][1].copy()
    if right >= len(loop_times):
        return loop_clip[-1][1].copy()

    left = right - 1
    left_distance = abs(loop_times[left] - target)
    right_distance = abs(loop_times[right] - target)
    index = left if left_distance <= right_distance else right
    return loop_clip[index][1].copy()


# ------------------------------------------------------------- crow sprites
GIF_PATH = Path(__file__).resolve().parent / "crow_assets" / "crow_flight.gif"
SOUND_DIR = Path(__file__).resolve().parent / "sounds"


def load_crow_sprites(sprite_dir=None, size=104):
    """Load every frame of the animated crow GIF as RGBA for alpha compositing."""
    if not GIF_PATH.exists():
        raise FileNotFoundError(f"Animated crow GIF not found: {GIF_PATH}")
    frames = []
    with Image.open(GIF_PATH) as gif:
        for frame in ImageSequence.Iterator(gif):
            rgba = np.array(frame.convert("RGBA"))
            # GIF transparency is binary; soften its edge slightly after decoding.
            alpha = cv2.GaussianBlur(rgba[:, :, 3], (3, 3), 0.65)
            rgba[:, :, 3] = alpha
            frames.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if len(frames) < 2:
        raise RuntimeError("crow_flight.gif must contain multiple animation frames")
    print(f"Loaded {len(frames)} frames from animated crow GIF: {GIF_PATH}")
    return frames


class CrowAudio:
    """Play separate vanish/reappear cues without blocking the video loop."""
    def __init__(self, enabled=True):
        self.vanish = self.returning = None
        if not enabled:
            print("Crow sound effects disabled (--mute).")
            return
        try:
            import pygame
            pygame.mixer.pre_init(44100, -16, 2, 512)
            pygame.mixer.init()
            vanish_path = SOUND_DIR / "crow_flock_vanish.mp3"
            return_path = SOUND_DIR / "crow_return.mp3"
            if vanish_path.exists() and return_path.exists():
                self.vanish = pygame.mixer.Sound(str(vanish_path))
                self.returning = pygame.mixer.Sound(str(return_path))
                self.vanish.set_volume(0.72)
                self.returning.set_volume(0.68)
                print("Crow vanish and reappearance sounds loaded.")
            else:
                print("Sound files missing; running silently.")
        except Exception as exc:
            print(f"Audio unavailable ({exc}); continuing without sound.")

    def play(self, cue):
        sound = self.vanish if cue == "vanish" else self.returning
        if sound is not None:
            sound.play()


class Crow:
    def __init__(self, x, y, vx, vy, scale, born, sprite_count=None):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.scale, self.born = scale, born
        self.phase = random.random() * 8
        self.life = random.uniform(2.0, 3.0)
        self.target = None  # (sx, sy, tx, ty, dur) for converging crows
        self.flip = random.random() < 0.5
        self.opacity = random.uniform(0.88, 1.0)
        # Each crow gets its own wingbeat phase and speed to avoid synchronized flapping.
        self.flap_phase = random.random() * 16.0
        self.flap_fps = random.uniform(11.0, 17.0)


# -------------------------------------------------------------- the effect
class CrowVanish:
    def __init__(self, audio=None):
        self.audio = audio or CrowAudio(enabled=False)
        rng = np.random.default_rng(7)
        n1 = cv2.resize(rng.random((9, 16)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        n2 = cv2.resize(rng.random((36, 64)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        thr = n1 + 0.45 * n2
        # rank-normalise so the dissolve progresses linearly with time
        flat = thr.ravel()
        ranks = np.empty(flat.size, np.float32)
        ranks[flat.argsort()] = np.arange(flat.size, dtype=np.float32)
        self.thr = (ranks / flat.size).reshape(H, W)
        self.thr_s = cv2.resize(self.thr, (SW, SH), interpolation=cv2.INTER_AREA)
        self.flap_frames = load_crow_sprites()
        self.crows = []
        self.state = "visible"  # visible -> dissolving -> gone -> appearing -> visible
        self.t0 = 0.0
        self.pe_prev = 0.0
        self.last_cells = None

    # -- control
    def toggle(self, now, mask):
        cells = np.argwhere(cv2.resize(mask, (SW, SH), interpolation=cv2.INTER_AREA) > 0.5)
        if self.state == "visible":
            if len(cells) > 40:
                self.last_cells = cells
            self.state, self.t0, self.pe_prev = "dissolving", now, 0.0
            self.audio.play("vanish")
        elif self.state == "gone":
            self.state, self.t0 = "appearing", now
            self.audio.play("return")
            self._spawn_converge(cells, now)

    def _progress(self, now):
        if self.state == "visible":
            return 0.0
        if self.state == "gone":
            return 1.0
        if self.state == "dissolving":
            p = (now - self.t0) / DISSOLVE_SEC
            if p >= 1:
                self.state, p = "gone", 1.0
            return p
        u = (now - self.t0 - APPEAR_DELAY) / APPEAR_REVEAL  # appearing
        if u >= 1:
            self.state = "visible"
            return 0.0
        return 1.0 - max(0.0, u)

    # -- crow spawning
    def _spawn_burst(self, mask_s, pe, now):
        sel = mask_s & (self.thr_s > self.pe_prev) & (self.thr_s <= pe)
        pts = np.argwhere(sel)
        if len(pts) == 0:
            return
        allcells = np.argwhere(mask_s)
        cy, cx = allcells.mean(axis=0)
        k = min(len(pts), BURST_CROWS_PER_FRAME, MAX_CROWS - len(self.crows))
        for r, c in pts[np.random.choice(len(pts), k, replace=False)]:
            x, y = (c + random.random()) * W / SW, (r + random.random()) * H / SH
            ang = math.atan2(r - cy, c - cx) + random.uniform(-0.8, 0.8)
            speed = random.uniform(360, 920)
            vx = math.cos(ang) * speed
            vy = math.sin(ang) * speed - random.uniform(80, 260)  # bias upward
            self.crows.append(Crow(x, y, vx, vy, random.uniform(.95, 1.60), now,
                                   len(self.flap_frames)))

    def _spawn_converge(self, cells, now):
        if len(cells) < 50:
            cells = self.last_cells
        if cells is None or len(cells) == 0:
            cells = np.array([[SH // 2, SW // 2]])
        n = max(0, min(MAX_CROWS - len(self.crows), CONVERGE_CROWS))
        for r, c in cells[np.random.randint(0, len(cells), n)]:
            tx, ty = (c + random.random()) * W / SW, (r + random.random()) * H / SH
            ang, d = random.uniform(0, 2 * math.pi), random.uniform(500, 900)
            sx, sy = tx + math.cos(ang) * d, ty + math.sin(ang) * d
            cr = Crow(sx, sy, tx - sx, ty - sy, random.uniform(.90, 1.50), now,
                      len(self.flap_frames))
            cr.target = (sx, sy, tx, ty, random.uniform(.45, .85))
            self.crows.append(cr)

    # -- per-frame
    def _advance(self, c, now, dt):
        age = now - c.born
        if c.target:
            sx, sy, tx, ty, dur = c.target
            u = age / dur
            if u >= 1:
                return False
            e = 1 - (1 - u) ** 2
            c.x, c.y = sx + (tx - sx) * e, sy + (ty - sy) * e
            return True
        if age > c.life:
            return False
        ramp = 0.35 + 0.65 * min(1.0, age / 0.4)  # burst starts slow, then speeds away
        c.x += c.vx * ramp * dt
        c.y += c.vy * ramp * dt
        c.vy -= 60 * dt
        return -200 < c.x < W + 200 and -200 < c.y < H + 200

    def _draw(self, out, c, now):
        """Rotate and alpha-composite a realistic transparent crow PNG."""
        # Every bird uses the animated GIF; independent timing avoids synchronized flapping.
        frame_idx = int((now - c.born) * c.flap_fps + c.flap_phase) % len(self.flap_frames)
        sprite = self.flap_frames[frame_idx]
        if c.flip:
            sprite = cv2.flip(sprite, 1)

        # The velocity determines the bird's flight angle; small natural wobble
        # prevents the flock from looking mechanically aligned.
        speed = math.hypot(c.vx, c.vy)
        ang = math.degrees(math.atan2(c.vy, c.vx))
        if c.target:
            ang += math.sin((now - c.born) * 9.0 + c.phase) * 5.0
        else:
            ang += math.sin((now - c.born) * 7.0 + c.phase) * 3.5

        size = max(24, int(118 * c.scale))
        sh, sw = sprite.shape[:2]
        scale = size / max(sh, sw)
        bw, bh = max(1, int(sw * scale)), max(1, int(sh * scale))
        bird = cv2.resize(sprite, (bw, bh), interpolation=cv2.INTER_AREA)
        center = (bw / 2.0, bh / 2.0)
        matrix = cv2.getRotationMatrix2D(center, ang, 1.0)
        cos_a, sin_a = abs(matrix[0, 0]), abs(matrix[0, 1])
        out_w = max(1, int(bw * cos_a + bh * sin_a))
        out_h = max(1, int(bw * sin_a + bh * cos_a))
        matrix[0, 2] += out_w / 2.0 - center[0]
        matrix[1, 2] += out_h / 2.0 - center[1]
        rotated = cv2.warpAffine(bird, matrix, (out_w, out_h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0, 0))

        x0, y0 = int(c.x - out_w / 2), int(c.y - out_h / 2)
        x1, y1 = x0 + out_w, y0 + out_h
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if cx0 >= cx1 or cy0 >= cy1:
            return

        crop = rotated[cy0-y0:cy1-y0, cx0-x0:cx1-x0]
        alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
        # Slight distance/atmosphere variation keeps the flock from looking stamped on.
        alpha *= c.opacity
        rgb = crop[:, :, :3].astype(np.float32)
        roi = out[cy0:cy1, cx0:cx1].astype(np.float32)
        out[cy0:cy1, cx0:cx1] = np.clip(
            roi * (1.0 - alpha) + rgb * alpha, 0, 255
        ).astype(np.uint8)

        # A restrained directional streak helps sell speed without obscuring feathers.
        if speed > 500 and c.scale > 0.9:
            tail_len = min(26, int(speed * 0.025))
            x2 = int(c.x - c.vx / max(speed, 1) * tail_len)
            y2 = int(c.y - c.vy / max(speed, 1) * tail_len)
            cv2.line(out, (int(c.x), int(c.y)), (x2, y2),
                     (24, 18, 22), 1, cv2.LINE_AA)

    def render(self, frame, plate, mask, now, dt):
        """frame: uint8 BGR, plate: float32 BGR empty background (or None),
        mask: float32 HxW person mask 0..1. Returns the composited uint8 frame."""
        p = self._progress(now)
        pe = p * 1.1
        if self.state == "dissolving":
            mask_s = cv2.resize(mask, (SW, SH), interpolation=cv2.INTER_AREA) > 0.5
            self._spawn_burst(mask_s, pe, now)
        self.pe_prev = pe

        if self.state == "visible" and not self.crows:
            return frame
        out = frame.copy()

        if self.state != "visible" and plate is not None:
            bx, by, bw, bh = cv2.boundingRect((mask > 0.05).astype(np.uint8))
            if bw > 0 and bh > 0:
                sl = (slice(by, by + bh), slice(bx, bx + bw))
                # Expand the matte and drive it fully to zero at the end.
                # The old 2.5x matte could leave low-confidence ghost pixels.
                m = np.clip(mask[sl] * 4.0, 0, 1)
                thr = self.thr[sl]
                sd = np.clip((pe - thr) * 38.0, 0, 1)
                sd = sd * sd * (3.0 - 2.0 * sd)  # smoothstep dissolve edge
                rep = (m * sd)[..., None]
                edge = (np.clip(1 - (thr - pe) * 13, 0, 1)
                        * (thr >= pe) * m * (1 - sd))[..., None]
                base = frame[sl].astype(np.float32)
                res = base * (1 - rep) + plate[sl] * rep
                res *= (1 - 0.88 * edge)
                out[sl] = np.clip(res, 0, 255).astype(np.uint8)

                # Rough, high-contrast breakup edge makes the body look like it is
                # fragmenting into the flock rather than simply fading away.
                # Brief crimson chakra pulse around the upper body as breakup begins.
                if self.state == "dissolving" and 0.02 < p < 0.30:
                    pulse = math.sin((p / 0.30) * math.pi)
                    glow = np.zeros_like(out)
                    cx, cy = bx + bw // 2, by + int(bh * 0.27)
                    axes = (max(24, int(bw * 0.42)), max(18, int(bh * 0.16)))
                    cv2.ellipse(glow, (cx, cy), axes, 0, 0, 360,
                                (18, 8, 115), max(2, int(5 * pulse)), cv2.LINE_AA)
                    glow = cv2.GaussianBlur(glow, (0, 0), 13)
                    out = cv2.addWeighted(out, 1.0, glow, 0.48 * pulse, 0)

        alive = []
        for c in self.crows:
            if self._advance(c, now, dt):
                self._draw(out, c, now)
                alive.append(c)
        self.crows = alive
        return out


# ------------------------------------------------------------------- main
def is_open_palm(hand_landmarks):
    lm = hand_landmarks.landmark

    fingers_extended = (
        lm[8].y < lm[6].y and
        lm[12].y < lm[10].y and
        lm[16].y < lm[14].y and
        lm[20].y < lm[18].y
    )

    thumb_spread = math.hypot(
        lm[4].x - lm[5].x,
        lm[4].y - lm[5].y
    ) > 0.12

    return fingers_extended and thumb_spread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--mute", action="store_true", help="disable crow sound effects")
    args = ap.parse_args()

    import keyboard
    import mediapipe as mp
    import pyvirtualcam

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    if not cap.isOpened():
        sys.exit("Could not open the camera.")

    seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    )
    palm_was_open = False

    audio = CrowAudio(enabled=not args.mute)
    fx = CrowVanish(audio=audio)
    recent_frames = deque()
    loop_clip = []
    loop_times = []
    loop_started_at = None
    loop_video_active = False
    insert_was_pressed = False
    plate = None
    perf = time.perf_counter
    capture_at = perf() + 6.0          # step out of frame so we can grab the empty room
    mask = np.zeros((H, W), np.float32)
    mask_prev = None
    last_t, i = perf(), 0
    alt_was_pressed = False

    with pyvirtualcam.Camera(width=W, height=H, fps=FPS, fmt=pyvirtualcam.PixelFormat.BGR) as cam:
        print(f"Virtual camera running: {cam.device}\nPick it as your camera in Meet. Press q in the preview to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
            now = perf()
            dt = max(now - last_t, 1e-3)
            last_t = now
            i += 1
            recent_frames.append((now, frame.copy()))
            trim_recent_frames(recent_frames, now)

            rgb = cv2.cvtColor(cv2.resize(frame, (PW, PH)), cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            hand_results = hands.process(rgb)
            palm_open = False
            if hand_results.multi_hand_landmarks:
                palm_open = is_open_palm(hand_results.multi_hand_landmarks[0])

            if palm_open and not palm_was_open:
                if plate is not None and fx.state in ("visible", "gone"):
                    fx.toggle(now, mask)
            palm_was_open = palm_open

            # person mask (every 4th frame while idle, every frame during the effect)
            if fx.state != "visible" or i % 4 == 0 or mask_prev is None:
                sm = seg.process(rgb).segmentation_mask
                mask_prev = sm if mask_prev is None else 0.5 * mask_prev + 0.5 * sm
                m = np.clip((mask_prev - 0.30) / 0.30, 0, 1)
                m = cv2.dilate(m, np.ones((7, 7), np.uint8))
                m = cv2.GaussianBlur(m, (0, 0), 2.2)
                mask = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)

            # empty-room background plate
            if capture_at and now >= capture_at:
                plate, capture_at = frame.astype(np.float32), None
            elif plate is not None and fx.state in ("visible", "gone") and i % 5 == 0:
                cv2.accumulateWeighted(frame, plate, 0.05, (mask < 0.02).astype(np.uint8) * 255)

            insert_pressed = keyboard.is_pressed("insert")
            if insert_pressed and not insert_was_pressed:
                if not loop_video_active:
                    if len(recent_frames) >= 2:
                        loop_clip = [(ts, f.copy()) for ts, f in recent_frames]
                        loop_times = [ts for ts, _ in loop_clip]
                        captured_duration = loop_times[-1] - loop_times[0]
                    else:
                        captured_duration = 0

                    if captured_duration >= LOOP_MIN_SEC:
                        loop_started_at = perf()
                        loop_video_active = True
                    else:
                        print("Insert mode needs at least 2 seconds of camera footage.")
                else:
                    loop_video_active = False
                    loop_clip = []
                    loop_times = []
                    loop_started_at = None
            insert_was_pressed = insert_pressed

            alt_pressed = keyboard.is_pressed("left alt")
            if alt_pressed and not alt_was_pressed:
                if plate is not None and fx.state in ("visible", "gone"):
                    fx.toggle(now, mask)
            alt_was_pressed = alt_pressed

            if loop_video_active and len(loop_clip) >= 2:
                elapsed = max(0.0, perf() - loop_started_at)
                out = sample_pingpong_clip(loop_clip, loop_times, elapsed)
            else:
                out = fx.render(frame, plate, mask, now, dt)
            cam.send(out)
            cam.sleep_until_next_frame()

            if not args.no_preview:
                view = cv2.resize(out, (PW, PH))

                if capture_at:
                    msg = f"Step OUT of frame... capturing in {max(0, capture_at - now):.0f}s"
                else:
                    msg = f"{fx.state}  |  LEFT ALT: toggle effect"

                cv2.putText(view, msg, (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("crow_vanish preview", view)

                k = cv2.waitKey(1) & 0xFF

                if k == ord("q"):
                    break

                if k == ord("b"):
                    capture_at = perf() + 5.0
    hands.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()