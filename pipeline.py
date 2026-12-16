import asyncio
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import cv2
import numpy as np
import requests
from datetime import datetime, timedelta, timezone
from pathlib import Path
from faster_whisper import WhisperModel
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from nudenet import NudeDetector

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None

try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError:
    Image = ImageDraw = ImageFont = ImageOps = None

PROCESSED_FILE = Path("processed.txt")
PROCESSED = set(PROCESSED_FILE.read_text().splitlines()) if PROCESSED_FILE.exists() else set()

MAX_YT_PER_DAY = 1  # 1 YouTube Short per UTC day
MAX_YT2_PER_DAY = 3  # 3 YouTube Shorts for Channel #2 per UTC day (Morning, Noon, Night IST runs)
MAX_YT3_PER_DAY = 2  # Channel #3 Minecraft Shorts per UTC day (19:00 IST / 13:30 UTC evening peak slot)
MAX_IG_PER_DAY = 3  # Up to 3 Instagram Reels per UTC day (Morning, Noon, Night)
MAX_UPLOAD_ATTEMPTS_PER_RUN = 3  # Max candidate clips to render/attempt per single CI run
FALLBACK_HOURS = [24, 48, 72, 168, 720]  # Progressive fallback windows
UPLOAD_TARGET = os.getenv("UPLOAD_TARGET", "all").strip().lower()
IST = timezone(timedelta(hours=5, minutes=30))
MC_SCHEDULE_FILE = Path("mc_schedule.json")

MINECRAFT_TWITCH_CREATORS = [
    "whereswrld", "wemmbumc", "drdonutt", "acookiegod",
    "rekrap2", "clownpierce", "purpled", "feinberg", "couriway",
    "tubbo", "philza", "caseoh_",
]
MINECRAFT_GAME_ID = "27471"
MINECRAFT_BLOCKED_CREATORS = {"nyekomei"}
MINECRAFT_BLOCKED_KEYWORDS = {
    "vtuber", "mommy", "hottest", "hot nurse", "nurses", "waifu", "lewd",
    "booba", "oppai", "asmr", "bikini", "cleavage", "18+", "nsfw",
    "ecchi", "hentai", "gyatt", "thicc",
}

# Channel #3 evening IST peak publish time: 19:00 IST == 13:30 UTC
YT3_PUBLISH_IST_HOUR = 19
YT3_PUBLISH_IST_MINUTE = 0
YT3_END_CTA_TEXT = "SUBSCRIBE FOR MORE CLIPS"
YT3_END_CTA_SECONDS = 3.0

# yt3 clip ranking: boost high-action PvP/clutch moments and penalize slow,
# chatty, or profane clips for the family/TV co-viewing audience.
MINECRAFT_HIGH_ACTION_KEYWORDS = [
    "pvp", "1v1", "1v2", "1v3", "1v4", "duel", "duels", "fight", "fights",
    "bedwars", "bed wars", "skywars", "sky wars", "clutch", "clutches",
    "clutching", "trap", "traps", "trapped", "mlg", "save", "saves",
    "combo", "comboed", "ranked", "uhc", "parkour", "speedrun", "insane",
    "epic", "fail", "fails", "fumbled", "hilarious", "chaos", "last hit",
    "1 hp", "half heart",
]
MINECRAFT_LOW_ACTION_KEYWORDS = [
    "building", "build", "builds", "slow build", "chill", "chilling",
    "afk", "chatting", "chat", "yapping", "talking", "vlog", "tour",
    "tutorial", "reaction", "q&a", "qna", "storytime", "just chatting",
]
MINECRAFT_PROFANITY_KEYWORDS = [
    "fuck", "fucking", "fck", "shit", "bitch", "asshole", "damn", "cunt",
    "nigger", "nigga", "retard", "stfu", "wtf", "piss", "dick", "whore",
    "motherfucker", "bullshit",
]

PRIORITY_STREAMERS = [
    "kaicenat", "ishowspeed", "xqc", "caseoh_", "jynxzi",
    "adinross", "stableronaldo", "plaqueboymax"
]

# Instagram Reel intro / Noon Top-3 countdown settings
TTS_VOICE = "en-US-AndrewNeural"
TTS_RATE = "+8%"
IG_INTRO_SPEED = 1.08
TOP3_MIN_CLIP_DURATION = 12.0
TOP3_SEGMENT_SPEED = 1.15
TOP3_TARGET_OUTPUT_SEGMENT = 14.0  # seconds after the 1.15x speed-up
TOP3_MAX_CANDIDATE_CLIPS = 8

BLOCKED_KEYWORDS = [
    "strip", "stripclub", "club", "nsfw", "nude", "nudity", "naked",
    "18+", "xxx", "porn", "hentai", "boobs", "booty", "lapdance",
    "unicorn", "vanilla", "bikini", "beach", "swimsuit", "lingerie",
    "underwear", "changing", "clothes", "outfit", "gyatt", "thicc",
    "baddie", "stripper",
]

EXPOSED_SENSITIVE_CLASSES = {
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}

COVERED_SENSITIVE_CLASSES = {
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
}


def mark_processed(clip_id):
    PROCESSED.add(clip_id)
    with PROCESSED_FILE.open("a", encoding="utf-8") as f:
        f.write(f"{clip_id}\n")


def is_ascii_english_title(title):
    if not title:
        return False
    ascii_chars = sum(1 for c in title if ord(c) < 128)
    return (ascii_chars / len(title)) >= 0.80


def has_blocked_keywords(title):
    t_lower = title.lower()
    for word in BLOCKED_KEYWORDS:
        if re.search(rf"\b{re.escape(word)}\b", t_lower):
            return True
        if word in ["18+", "xxx"] and word in t_lower:
            return True
    return False


def is_blocked_minecraft_clip(clip):
    creator_keys = {
        str(clip.get("broadcaster_login", "")).lower(),
        str(clip.get("broadcaster_name", "")).lower(),
    }
    if creator_keys & MINECRAFT_BLOCKED_CREATORS:
        return True
    title_lower = str(clip.get("title", "")).lower()
    return any(term in title_lower for term in MINECRAFT_BLOCKED_KEYWORDS)


def contains_nsfw(video_path):
    temp_dir = tempfile.mkdtemp(prefix="nude_check_")
    try:
        frame_pattern = os.path.join(temp_dir, "frame_%04d.jpg")
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", "fps=3",
            "-q:v", "2",
            frame_pattern
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        frames = list(Path(temp_dir).glob("*.jpg"))
        if not frames:
            return False

        detector = NudeDetector()
        for frame in frames:
            detections = detector.detect(str(frame))
            for d in detections:
                label = d.get("class")
                score = d.get("score", 0.0)
                if label in EXPOSED_SENSITIVE_CLASSES and score >= 0.28:
                    print(f"NSFW detected in frame {frame.name}: {label} ({score:.2f})")
                    return True
                if label in COVERED_SENSITIVE_CLASSES and score >= 0.55:
                    print(f"NSFW detected in frame {frame.name}: {label} ({score:.2f})")
                    return True
        return False
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def get_video_duration(video_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)
    return float(res.stdout.strip())


def detect_streamer_cam(video_path):
    """
    Sample 16 evenly spaced frames using OpenCV.
    Detect faces using BOTH frontalface and profileface Haar Cascade classifiers
    (including horizontally-flipped frames for right-side profiles).
    Filter for faces on sides (face_cx < 0.38 * width or face_cx > 0.62 * width).
    If >= 2 frames detect side face, compute median and return crop box with 1080:680
    aspect ratio. Otherwise returns None so callers can use a clean full-frame
    vertical layout (never a blind corner/HUD crop).
    Returns None if the video cannot be opened at all.
    """
    try:
        if not hasattr(cv2, "CascadeClassifier"):
            print("Warning: cv2.CascadeClassifier is not available. Falling back to full-screen vertical framing.")
            return None

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames <= 0 or width <= 0 or height <= 0:
            cap.release()
            return None

        # Load both frontal and profile cascades
        haarcascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        frontal_path = haarcascades_dir + "haarcascade_frontalface_default.xml"
        profile_path = haarcascades_dir + "haarcascade_profileface.xml"

        frontal_cascade = cv2.CascadeClassifier(frontal_path)
        profile_cascade = cv2.CascadeClassifier(profile_path)

        has_frontal = not frontal_cascade.empty()
        has_profile = not profile_cascade.empty()

        if not has_frontal and not has_profile:
            print(f"Warning: Could not load any Haar cascade. Falling back to full-screen vertical framing.")
            cap.release()
            return None

        frame_indices = np.linspace(0, total_frames - 1, num=16, dtype=int)
        side_faces = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            all_detections = []

            # Frontal face detection
            if has_frontal:
                detected = frontal_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=3, minSize=(36, 36)
                )
                if detected is not None and len(detected) > 0:
                    all_detections.extend(detected.tolist())

            # Profile face detection (normal orientation)
            if has_profile:
                detected_p = profile_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=3, minSize=(36, 36)
                )
                if detected_p is not None and len(detected_p) > 0:
                    all_detections.extend(detected_p.tolist())

                # Profile detection on horizontally flipped frame (catches right-side profiles)
                flipped = cv2.flip(gray, 1)
                detected_pf = profile_cascade.detectMultiScale(
                    flipped, scaleFactor=1.1, minNeighbors=3, minSize=(36, 36)
                )
                if detected_pf is not None and len(detected_pf) > 0:
                    for (fx, fy, fw, fh) in detected_pf:
                        # Mirror x coordinate back to original frame
                        orig_x = width - fx - fw
                        all_detections.append([orig_x, fy, fw, fh])

            if all_detections:
                for (x, y, w, h) in all_detections:
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                    if cx < 0.38 * width or cx > 0.62 * width:
                        side_faces.append((cx, cy, float(w), float(h)))
                        break

        cap.release()

        if len(side_faces) < 2:
            print(f"Streamer cam detection: Only {len(side_faces)}/16 side faces detected. Using full-frame vertical layout.")
            return None

        med_cx = float(np.median([f[0] for f in side_faces]))
        med_cy = float(np.median([f[1] for f in side_faces]))
        med_bw = float(np.median([f[2] for f in side_faces]))
        med_bh = float(np.median([f[3] for f in side_faces]))
        print(f"Streamer cam detected! Detected {len(side_faces)} side faces. Median center: ({med_cx:.1f}, {med_cy:.1f}), size: ({med_bw:.1f}, {med_bh:.1f})")

        target_aspect = 1080.0 / 680.0
        crop_h = int(med_bh * 3.2)
        crop_w = int(crop_h * target_aspect)

        min_h = int(height * 0.35)
        if crop_h < min_h:
            crop_h = min_h
            crop_w = int(crop_h * target_aspect)

        if crop_w > width:
            crop_w = width
            crop_h = int(crop_w / target_aspect)
        if crop_h > height:
            crop_h = height
            crop_w = int(crop_h * target_aspect)

        target_cy = med_cy + med_bh * 0.15
        crop_x = int(med_cx - crop_w / 2.0)
        crop_y = int(target_cy - crop_h / 2.0)

        crop_x = max(0, min(crop_x, width - crop_w))
        crop_y = max(0, min(crop_y, height - crop_h))

        crop_w = crop_w - (crop_w % 2)
        crop_h = crop_h - (crop_h % 2)
        crop_x = crop_x - (crop_x % 2)
        crop_y = crop_y - (crop_y % 2)

        return (crop_x, crop_y, crop_w, crop_h)

    except Exception as e:
        print(f"Warning: Streamer cam detection encountered an error ({e}). Falling back to full-screen vertical framing.")
        return None


def detect_facecam_safe(video_path):
    """
    Safe facecam wrapper. Returns a validated (x, y, w, h) box or None.
    Never raises, and never returns a blind corner/HUD crop when no confident
    facecam is present, so faceless videos fall back to a clean full-frame layout.
    """
    try:
        box = detect_streamer_cam(video_path)
    except Exception as e:
        print(f"Facecam detection error ({e}); using full-frame vertical layout.")
        return None

    if not box or len(box) != 4:
        print("No confident facecam detected; using full-frame vertical layout.")
        return None

    try:
        x, y, w, h = (int(v) for v in box)
    except (TypeError, ValueError):
        print("Invalid facecam box; using full-frame vertical layout.")
        return None

    if w < 160 or h < 100:
        print(f"Facecam box too small ({w}x{h}); using full-frame vertical layout.")
        return None

    frame_w = frame_h = 0
    try:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    except Exception as e:
        print(f"Could not validate facecam bounds ({e}); using full-frame vertical layout.")
        return None

    if frame_w <= 0 or frame_h <= 0:
        print("Could not read video dimensions; using full-frame vertical layout.")
        return None

    x = max(0, min(x, frame_w - 2))
    y = max(0, min(y, frame_h - 2))
    w = min(w, frame_w - x)
    h = min(h, frame_h - y)

    if w < 160 or h < 100:
        print("Facecam box exceeds frame bounds; using full-frame vertical layout.")
        return None

    return (x, y, w, h)


def get_daily_counts():
    """
    Reads daily_count.txt supporting:
    - 'YYYY-MM-DD:yt=X,yt2=Z,ig=Y'
    - 'YYYY-MM-DD:yt=X,ig=Y' (yt2 defaults to 0)
    - 'YYYY-MM-DD:X' (legacy format treated as yt=X, yt2=0, ig=0)
    Returns (yt_count, yt2_count, ig_count) for today's UTC date.
    """
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    count_file = Path("daily_count.txt")
    if not count_file.exists():
        return 0, 0, 0

    content = count_file.read_text().strip()
    if ":" not in content:
        return 0, 0, 0

    saved_date, counts_part = content.split(":", 1)
    if saved_date != today_str:
        return 0, 0, 0

    yt_count = 0
    yt2_count = 0
    ig_count = 0

    if "yt=" in counts_part or "yt2=" in counts_part or "ig=" in counts_part:
        for item in counts_part.split(","):
            item = item.strip()
            if item.startswith("yt="):
                try:
                    yt_count = int(item.split("=")[1])
                except ValueError:
                    pass
            elif item.startswith("yt2="):
                try:
                    yt2_count = int(item.split("=")[1])
                except ValueError:
                    pass
            elif item.startswith("ig="):
                try:
                    ig_count = int(item.split("=")[1])
                except ValueError:
                    pass
    else:
        # Legacy single integer format
        try:
            yt_count = int(counts_part.strip())
        except ValueError:
            pass

    return yt_count, yt2_count, ig_count


def increment_daily_count(platform):
    """
    Increments 'yt', 'yt2', or 'ig' counter for today's UTC date.
    """
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    yt_count, yt2_count, ig_count = get_daily_counts()

    if platform == "yt":
        yt_count += 1
    elif platform == "yt2":
        yt2_count += 1
    elif platform == "ig":
        ig_count += 1

    count_file = Path("daily_count.txt")
    count_file.write_text(f"{today_str}:yt={yt_count},yt2={yt2_count},ig={ig_count}", encoding="utf-8")
    print(f"Updated daily count for {today_str}: yt={yt_count}, yt2={yt2_count}, ig={ig_count}")


def is_yt2_time_window():
    """
    Channel #2 is eligible across all three daily IST windows so up to
    MAX_YT2_PER_DAY (3) Shorts can be published per UTC day:
      - Morning (< 12:00 IST): Minecraft batch
      - Noon/Afternoon (12:00-17:59 IST): GTA 6 pipeline
      - Night (>= 18:00 IST): GTA 6 pipeline
    """
    now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    return now_ist.hour < 12 or now_ist.hour >= 12


def ist_now():
    return datetime.now(IST)


def utc_now():
    return datetime.now(timezone.utc)


def parse_utc(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def load_mc_schedule():
    schedule = {"yt3_last_scheduled_utc": None, "yt2_morning_scheduled_dates": []}
    try:
        if MC_SCHEDULE_FILE.exists():
            data = json.loads(MC_SCHEDULE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                schedule["yt3_last_scheduled_utc"] = data.get("yt3_last_scheduled_utc")
                dates = data.get("yt2_morning_scheduled_dates") or []
                if isinstance(dates, list):
                    schedule["yt2_morning_scheduled_dates"] = [str(d) for d in dates]
    except Exception as e:
        print(f"Warning: Could not read {MC_SCHEDULE_FILE} ({e}). Starting fresh.")
    return schedule


def save_mc_schedule(schedule):
    try:
        MC_SCHEDULE_FILE.write_text(json.dumps(schedule, indent=2), encoding="utf-8")
        print(f"Saved Minecraft schedule: {schedule}")
    except Exception as e:
        print(f"Warning: Could not write {MC_SCHEDULE_FILE}: {e}")


def yt3_queue_is_resting(schedule):
    last = parse_utc(schedule.get("yt3_last_scheduled_utc"))
    if last is None:
        return False
    return last > utc_now() + timedelta(minutes=30)


def next_ist_slots(count, morning_only=False):
    """Return the next `count` Channel #3 evening peak slots strictly in the future.
    19:00 IST equals 13:30 UTC (US daytime + 6-11 PM IST peak viewer window)."""
    now = ist_now()
    slots = []
    day = now.date()
    while len(slots) < count:
        times = [(9, 0)] if morning_only else [(YT3_PUBLISH_IST_HOUR, YT3_PUBLISH_IST_MINUTE)]
        for hh, mm in times:
            slot = datetime(day.year, day.month, day.day, hh, mm, tzinfo=IST)
            if slot > now + timedelta(minutes=2):
                slots.append(slot)
                if len(slots) >= count:
                    break
        day = day + timedelta(days=1)
    return slots


def next_morning_ist_slot(day_offset=0):
    now = ist_now()
    base = now.date() + timedelta(days=day_offset)
    return datetime(base.year, base.month, base.day, 9, 0, tzinfo=IST)


def to_utc_iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_hook(raw):
    raw_hook = (raw or "").strip().upper()
    hook_title = raw_hook.replace("\\n", "\n").replace("|", "\n")
    hook_title = hook_title.replace("\r", "").replace("\n", "\\N")
    hook_title = "".join(c for c in hook_title if 32 <= ord(c) < 127)
    if len(hook_title.replace("\\N", " ")) > 48:
        parts = hook_title.split("\\N")
        if len(parts) >= 2:
            hook_title = f"{parts[0][:24]}\\N{parts[1][:24]}"
        else:
            hook_title = hook_title[:48]
    return hook_title


def _clean_yt_title(raw):
    yt_title = (raw or "").strip()
    if not yt_title.endswith("#Shorts"):
        yt_title = f"{yt_title[:67]} #Shorts"
    elif len(yt_title) > 75:
        yt_title = f"{yt_title[:67]} #Shorts"
    return yt_title


def _minecraft_series_prefix(raw_title):
    """Pick a clean, high-curiosity series prefix from the clip's action keywords."""
    t_lower = str(raw_title or "").lower()
    if "bedwars" in t_lower or "bed wars" in t_lower:
        return "Bedwars Clutch"
    if "skywars" in t_lower or "sky wars" in t_lower:
        return "Skywars Clutch"
    if any(k in t_lower for k in ("pvp", "1v1", "1v2", "1v3", "duel", "fight")):
        return "Minecraft PvP Clutch"
    if any(k in t_lower for k in ("mlg", "1 hp", "half heart", "save")):
        return "Minecraft MLG Save"
    if any(k in t_lower for k in ("trap", "trapped", "tnt")):
        return "Minecraft Trap"
    if any(k in t_lower for k in ("fail", "fumble", "died", "death")):
        return "Minecraft Fail"
    return "Minecraft Clutch"


def fallback_minecraft_metadata(creator, raw_title):
    clean_title = re.sub(r"https?://\S+", "", raw_title or "")
    clean_title = re.sub(r"#\S+", "", clean_title)
    clean_title = "".join(c for c in clean_title if 32 <= ord(c) < 127).strip()
    clean_title = re.sub(r"\s+", " ", clean_title).replace('"', "").replace("'", "")
    full_text = clean_title or "MINECRAFT MOMENT"

    wrapped_lines = textwrap.wrap(full_text.upper(), width=24)[:2]
    hook = "\\N".join(wrapped_lines) if wrapped_lines else full_text.upper()[:24]

    series_title = full_text
    if not re.match(r"^(minecraft|bedwars|skywars)\b", full_text, re.I):
        series_title = f"{_minecraft_series_prefix(raw_title)}: {full_text}"
    yt_title = _clean_yt_title(series_title)
    description = (
        f"{full_text}\n\n"
        f"Minecraft gameplay from {creator}! Subscribe for more clips.\n\n"
        "#Minecraft #MinecraftShorts #MinecraftClips #Gaming #GamingShorts "
        "#Shorts #ViralGaming #Gamer #SurvivalMinecraft #MinecraftBuilds"
    )
    return {"hook_title": hook, "yt_title": yt_title, "description": description}


def generate_minecraft_metadata(creator, raw_title, transcript):
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key or not genai:
        return fallback_minecraft_metadata(creator, raw_title)

    prompt = (
        "You are an expert viral Minecraft Shorts creator growing subscribers with "
        "high-curiosity action series.\n\n"
        "Keep hooks and titles 100% YouTube family-friendly and advertiser-safe. "
        "Never generate suggestive, sexualized, or adult double-entendre phrasing.\n"
        "This channel is watched heavily on TV (10.2% of views, 1.48 co-viewers per "
        "session), so avoid profanity and keep everything clean for family co-viewing.\n\n"
        f"Creator: {creator}\n"
        f"Original Video Title: {raw_title}\n"
        f"Spoken Transcript: {transcript}\n\n"
        "Return a strictly valid JSON object with EXACTLY these three fields:\n"
        "1. 'hook_title': a bold 2-line on-screen hook, max 48 characters total, "
        "two lines separated by a standard newline '\\n' or a pipe '|', uppercase "
        "ASCII letters/numbers/basic punctuation only, no emojis or underscores. "
        "Highlight the specific action, clutch, or fail stakes rather than generic filler.\n"
        "2. 'yt_title': a high-curiosity SERIES-STYLE YouTube Shorts title under 75 "
        "characters ending with '#Shorts'. Start with a recognizable recurring series "
        "prefix that matches the clip's real action, such as 'Minecraft PvP Clutch:', "
        "'1 HP Minecraft Save:', 'Bedwars Clutch:', 'Skywars Trap:', 'Minecraft MLG Save:', "
        "or 'Minecraft Fail:'. Follow it with the specific outcome from the clip. "
        "Never use generic filler like 'EPIC MOMENT', 'INSANE CLIP', "
        "'YOU WON'T BELIEVE', or 'MINECRAFT MOMENT'.\n"
        "3. 'description': a short 2-line description with a 'Subscribe for more clips' "
        "call-to-action followed by 10-15 Minecraft/gaming hashtags.\n\n"
        "Return ONLY the raw JSON object, without markdown formatting or code blocks."
    )

    for model_name in ["gemini-2.5-flash", "gemini-3.8-flash"]:
        try:
            client = genai.Client(api_key=gemini_key, http_options={"api_version": "v1beta"})
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json")
            )
            data = json.loads(response.text.strip())

            hook_title = _clean_hook(data.get("hook_title", ""))
            yt_title = _clean_yt_title(data.get("yt_title", ""))
            description = (data.get("description") or "").strip()
            if not description:
                description = (
                    f"{yt_title}\n\n"
                    "Subscribe for more clips!\n\n"
                    "#Minecraft #MinecraftShorts #MinecraftClips #Gaming #Shorts"
                )

            if not hook_title or not yt_title:
                raise ValueError("Incomplete Minecraft metadata fields from Gemini response.")

            print(f"Gemini AI ({model_name}) Minecraft Hook: {hook_title}")
            print(f"Gemini AI ({model_name}) Minecraft Title: {yt_title}")
            return {
                "hook_title": hook_title,
                "yt_title": yt_title,
                "description": description,
            }
        except Exception as e:
            print(f"Gemini {model_name} Minecraft metadata failed: {type(e).__name__}: {e}")
            continue

    print("All Gemini models failed for Minecraft metadata. Using fallback.")
    return fallback_minecraft_metadata(creator, raw_title)


def get_twitch_token():
    r = requests.post("https://id.twitch.tv/oauth2/token", data={
        "client_id": os.environ["TWITCH_CLIENT_ID"],
        "client_secret": os.environ["TWITCH_CLIENT_SECRET"],
        "grant_type": "client_credentials",
    }, timeout=15)
    r.raise_for_status()
    return r.json()["access_token"]


def get_gta6_game_id(token):
    headers = {"Client-ID": os.environ["TWITCH_CLIENT_ID"], "Authorization": f"Bearer {token}"}
    r = requests.get("https://api.twitch.tv/helix/games",
                     headers=headers, params={"name": "Grand Theft Auto VI"}, timeout=15)
    r.raise_for_status()
    data = r.json().get("data", [])
    return data[0]["id"] if data else None


def get_broadcaster_ids(token, usernames):
    if not usernames:
        return []
    headers = {"Client-ID": os.environ["TWITCH_CLIENT_ID"], "Authorization": f"Bearer {token}"}
    params = [("login", u) for u in usernames]
    r = requests.get("https://api.twitch.tv/helix/users", headers=headers, params=params, timeout=15)
    r.raise_for_status()
    data = r.json().get("data", [])
    return [u["id"] for u in data if "id" in u]


def fetch_clips_for_broadcaster(token, broadcaster_id, hours):
    headers = {"Client-ID": os.environ["TWITCH_CLIENT_ID"], "Authorization": f"Bearer {token}"}
    started_at = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    r = requests.get("https://api.twitch.tv/helix/clips", headers=headers, params={
        "broadcaster_id": broadcaster_id,
        "started_at": started_at,
        "first": 20,
    }, timeout=15)
    r.raise_for_status()
    return r.json().get("data", [])


def fetch_clips_for_window(token, game_id, hours):
    headers = {"Client-ID": os.environ["TWITCH_CLIENT_ID"], "Authorization": f"Bearer {token}"}
    started_at = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    r = requests.get("https://api.twitch.tv/helix/clips", headers=headers, params={
        "game_id": game_id,
        "started_at": started_at,
        "first": 50,
    }, timeout=15)
    r.raise_for_status()
    clips = sorted(r.json().get("data", []), key=lambda c: c.get("view_count", 0), reverse=True)
    return clips


def _minecraft_clip_heuristic_score(clip):
    """
    Deterministic 0-100 action score from clip metadata. Boosts PvP, Bedwars/
    Skywars, clutches, traps, MLG saves, and fails; penalizes slow building,
    AFK/chatting, and heavy profanity for the TV/co-viewing family audience.
    """
    title_lower = str(clip.get("title", "") or "").lower()
    action_hits = sum(1 for kw in MINECRAFT_HIGH_ACTION_KEYWORDS if kw in title_lower)
    low_hits = sum(1 for kw in MINECRAFT_LOW_ACTION_KEYWORDS if kw in title_lower)
    profanity_hits = sum(
        1 for kw in MINECRAFT_PROFANITY_KEYWORDS
        if re.search(rf"\b{re.escape(kw)}\b", title_lower)
    )
    score = (
        50.0
        + min(45.0, action_hits * 18.0)
        - min(45.0, low_hits * 18.0)
        - min(70.0, profanity_hits * 35.0)
    )
    try:
        views = float(clip.get("view_count") or 0)
    except (TypeError, ValueError):
        views = 0.0
    if views > 0:
        score += min(8.0, math.log10(views + 1.0) * 1.6)
    return max(0.0, min(100.0, score))


def score_minecraft_clips_with_gemini(clips):
    """
    Ask gemini-2.5-flash to score candidate Minecraft clips 0-100 for yt3
    Shorts. Boosts PvP fights, Bedwars/Skywars, clutches, traps, intense MLG
    saves, and hilarious fails; penalizes slow building, AFK chatting, and
    heavy profanity to protect the TV / co-viewing family audience.
    Returns {clip_id: score}; empty dict if Gemini is unavailable/fails.
    """
    clips = list(clips or [])
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not clips or not gemini_key or not genai:
        return {}

    lines = []
    for clip in clips:
        cid = str(clip.get("id") or "")
        creator = (
            clip.get("creator")
            or clip.get("broadcaster_name")
            or clip.get("creator_name")
            or "unknown"
        )
        title = re.sub(r"\s+", " ", str(clip.get("title") or "")).strip()
        lines.append(
            f"- id={cid} | creator={creator} | duration={clip.get('duration') or 0}s "
            f"| views={clip.get('view_count') or 0} | title={title}"
        )

    prompt = (
        "You are a YouTube Shorts audience-growth editor programming a family-friendly "
        "Minecraft channel (Channel #3).\n"
        "YouTube Studio Audience analytics show 10.2% of views come from TV and each TV "
        "session averages 1.48 co-viewers, so prioritize broad family-safe mass appeal "
        "and strongly avoid heavy profanity or edgy language.\n\n"
        "Score each Twitch Minecraft clip from 0 to 100 for Shorts viral potential using "
        "its title/metadata.\n"
        "BOOST (high scores, 75-100): PvP fights/duels, Bedwars or Skywars, clutches, "
        "traps, intense MLG saves/escapes, last-second 1 HP saves, and hilarious fails "
        "or chaotic reactions.\n"
        "PENALIZE (low scores, 0-35): slow building, tutorials/tours, AFK chatting, "
        "calm yapping/talking, and heavy profanity or adult/edgy language.\n"
        "Reward immediate action, high stakes, and curiosity in the first seconds.\n\n"
        "Candidates:\n"
        + "\n".join(lines)
        + "\n\nReturn ONLY valid JSON in this exact shape:\n"
        '{"scores": [{"id": "EXACT_CLIP_ID", "score": 0}]}\n'
        "Include one entry per candidate id. No markdown, no code fences, no commentary."
    )

    try:
        client = genai.Client(api_key=gemini_key, http_options={"api_version": "v1beta"})
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        data = json.loads(response.text.strip())
    except Exception as e:
        print(f"Gemini gemini-2.5-flash Minecraft clip scoring failed: {type(e).__name__}: {e}")
        return {}

    if isinstance(data, dict):
        raw_scores = data.get("scores", data.get("clips", []))
    elif isinstance(data, list):
        raw_scores = data
    else:
        raw_scores = []
    if not isinstance(raw_scores, list):
        print("Gemini Minecraft scoring response did not contain a scores list.")
        return {}

    known_ids = {str(clip.get("id")) for clip in clips}
    scores = {}
    for item in raw_scores:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id", ""))
        if cid not in known_ids:
            continue
        try:
            value = float(item.get("score"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        scores[cid] = max(0.0, min(100.0, value))
    return scores


def rank_minecraft_clips_for_yt3(clips, heuristic_override=None):
    """Rank candidate clips by blended gemini-2.5-flash + heuristic action score."""
    clips = list(clips or [])
    if not clips:
        return []
    if heuristic_override is not None:
        heuristic_scores = heuristic_override
    else:
        heuristic_scores = {
            str(clip.get("id")): _minecraft_clip_heuristic_score(clip)
            for clip in clips
        }
    gemini_scores = score_minecraft_clips_with_gemini(clips)

    ranked = []
    for idx, clip in enumerate(clips):
        cid = str(clip.get("id"))
        heuristic = heuristic_scores.get(cid, _minecraft_clip_heuristic_score(clip))
        if cid in gemini_scores:
            final_score = 0.65 * gemini_scores[cid] + 0.35 * heuristic
        else:
            final_score = heuristic
        ranked.append((final_score, idx, clip))

    # Stable tie-break preserves creator priority collection order.
    ranked.sort(key=lambda item: (-item[0], item[1]))
    for score, _idx, clip in ranked:
        print(
            f"Minecraft clip score {score:.1f}: {clip.get('id')} "
            f"({clip.get('view_count') or 0} views) - '{clip.get('title', '')}'"
        )
    return [clip for _score, _idx, clip in ranked]


def fetch_minecraft_twitch_clips(twitch_token, processed_ids, needed_count=4):
    """
    Select unused Minecraft Twitch clips optimized for yt3 high-action Shorts.
    Creators are the trusted family-friendly pool in priority order:
    whereswrld -> wemmbumc -> drdonutt -> acookiegod -> additional creators.
    Accepted 7-day clips from all priority creators are pooled, then ranked by
    a blended gemini-2.5-flash + heuristic action score that boosts PvP,
    Bedwars/Skywars, clutches, traps, MLG saves, and hilarious fails while
    penalizing slow building, AFK chatting, and heavy profanity. Older 30-day
    creator clips and English Minecraft category clips are only used to top up
    if needed. Up to needed_count * 3 candidates are returned so NudeNet
    rejections still leave enough clean clips.
    """
    headers = {
        "Client-ID": os.environ["TWITCH_CLIENT_ID"],
        "Authorization": f"Bearer {twitch_token}",
    }

    try:
        users_resp = requests.get(
            "https://api.twitch.tv/helix/users",
            headers=headers,
            params=[("login", login) for login in MINECRAFT_TWITCH_CREATORS],
            timeout=15,
        )
        users_resp.raise_for_status()
        users = users_resp.json().get("data", [])
    except Exception as e:
        print(f"Twitch user lookup failed for Minecraft creators: {e}")
        users = []

    id_by_login = {
        str(user.get("login", "")).lower(): user.get("id")
        for user in users
        if user.get("id")
    }
    creator_ids = [
        (login, id_by_login[login])
        for login in MINECRAFT_TWITCH_CREATORS
        if login in id_by_login
    ]
    missing = [login for login in MINECRAFT_TWITCH_CREATORS if login not in id_by_login]
    if missing:
        print(f"Minecraft creators not found on Twitch: {', '.join(missing)}")

    selected = []
    seen = set()
    candidate_target = max(needed_count, needed_count * 3)
    raw_pool_cap = max(candidate_target * 20, 240)

    def add_clips(clips, creator_name="", require_minecraft=False):
        for clip in sorted(clips, key=lambda c: c.get("view_count") or 0, reverse=True):
            clip_id = clip.get("id")
            if not clip_id or clip_id in processed_ids or clip_id in seen:
                continue
            if require_minecraft and str(clip.get("game_id", "")) != str(MINECRAFT_GAME_ID):
                print(f"Skipping non-Minecraft clip {clip_id} (game_id={clip.get('game_id')}).")
                continue
            if is_blocked_minecraft_clip(clip):
                print(f"Skipping blocked Minecraft clip {clip_id}: '{clip.get('title', '')}'")
                continue
            try:
                duration = float(clip.get("duration") or 0)
            except (TypeError, ValueError):
                continue
            if duration < 15:
                continue
            if creator_name and not clip.get("creator"):
                clip["creator"] = creator_name
            seen.add(clip_id)
            selected.append(clip)
            if len(selected) >= raw_pool_cap:
                return

    def fetch_broadcaster(broadcaster_id, days):
        started_at = (
            datetime.now(timezone.utc) - timedelta(days=days)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        resp = requests.get(
            "https://api.twitch.tv/helix/clips",
            headers=headers,
            params={
                "broadcaster_id": broadcaster_id,
                "first": 20,
                "started_at": started_at,
            },
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json().get("data", [])

    def collect_creator_window(days):
        for login, broadcaster_id in creator_ids:
            if len(selected) >= raw_pool_cap:
                break
            try:
                clips = fetch_broadcaster(broadcaster_id, days)
            except Exception as e:
                print(f"Twitch clips fetch failed for {login} ({days}d): {e}")
                continue
            before = len(selected)
            add_clips(clips, creator_name=login, require_minecraft=True)
            print(f"Minecraft creator {login} ({days}d): +{len(selected) - before} clip(s)")

    # Collect all eligible recent clips from the priority creator pool first so
    # scoring (not raw view_count) decides which action clips get rendered.
    collect_creator_window(7)
    if len(selected) < candidate_target:
        print("Minecraft 7-day priority pool short; checking last 30 days.")
        collect_creator_window(30)

    if len(selected) < candidate_target:
        started_at = (
            datetime.now(timezone.utc) - timedelta(days=7)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            resp = requests.get(
                "https://api.twitch.tv/helix/clips",
                headers=headers,
                params={
                    "game_id": MINECRAFT_GAME_ID,
                    "first": 30,
                    "started_at": started_at,
                },
                timeout=15,
            )
            resp.raise_for_status()
            category_clips = resp.json().get("data", [])
        except Exception as e:
            print(f"Twitch Minecraft category fallback failed: {e}")
            category_clips = []
        english_clips = [
            clip for clip in category_clips
            if str(clip.get("language", "")).lower() == "en"
        ]
        before = len(selected)
        add_clips(english_clips)
        print(f"Minecraft category fallback (7d, English): +{len(selected) - before} clip(s)")

    if selected:
        # Pre-rank with the fast heuristic to keep the Gemini scoring payload
        # bounded, then blend gemini-2.5-flash + heuristic scores for final order.
        heuristic_scores = {
            str(clip.get("id")): _minecraft_clip_heuristic_score(clip)
            for clip in selected
        }
        pre_ranked = sorted(
            enumerate(selected),
            key=lambda pair: (
                -heuristic_scores.get(str(pair[1].get("id")), 50.0),
                pair[0],
            ),
        )
        scoring_pool_size = max(candidate_target * 5, 48)
        scoring_pool = [clip for _idx, clip in pre_ranked[:scoring_pool_size]]
        selected = rank_minecraft_clips_for_yt3(
            scoring_pool, heuristic_override=heuristic_scores
        )[:candidate_target]

    for clip in selected:
        creator = (
            clip.get("creator")
            or clip.get("broadcaster_name")
            or clip.get("creator_name")
            or "unknown"
        )
        print(
            f"Minecraft Twitch clip: {clip.get('id')} by {creator} "
            f"({clip.get('view_count') or 0} views, {clip.get('duration') or 0}s)"
        )
    print(f"Minecraft candidates selected: {len(selected)} (target {candidate_target})")
    return selected


def format_ass_time(sec):
    h, m = int(sec // 3600), int((sec % 3600) // 60)
    s, cs = int(sec % 60), int((sec % 1) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


SFX_DIR = Path("assets/sfx")


def get_available_sfx():
    """Return sorted local SFX filenames (.mp3/.wav) from assets/sfx/."""
    try:
        if not SFX_DIR.is_dir():
            return []
        return sorted(
            path.name
            for path in SFX_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp3", ".wav"}
        )
    except Exception as e:
        print(f"Could not scan SFX folder {SFX_DIR}: {e}")
        return []


def build_sfx_transcript_segments(words, max_gap=1.0, max_chars=140):
    """
    Format faster-whisper word timestamps into '[start_sec - end_sec] text'
    transcript segments for SFX cue selection.
    """
    items = []
    for w in words or []:
        if isinstance(w, dict):
            text = str(w.get("word", ""))
            start = w.get("start")
            end = w.get("end")
        else:
            text = str(getattr(w, "word", ""))
            start = getattr(w, "start", None)
            end = getattr(w, "end", None)
        try:
            start = float(start)
            end = float(end)
        except (TypeError, ValueError):
            continue
        text = text.strip()
        if not text or not math.isfinite(start) or not math.isfinite(end) or end < start:
            continue
        items.append({"start": max(0.0, start), "end": max(0.0, end), "text": text})

    segments = []
    current = None
    for item in items:
        if current is None:
            current = dict(item)
            continue
        if (
            item["start"] - current["end"] <= max_gap
            and len(current["text"]) + len(item["text"]) + 1 <= max_chars
        ):
            current["end"] = max(current["end"], item["end"])
            current["text"] = f"{current['text']} {item['text']}".strip()
        else:
            segments.append(current)
            current = dict(item)
    if current is not None:
        segments.append(current)

    return [
        f"[{seg['start']:.2f} - {seg['end']:.2f}] {seg['text']}"
        for seg in segments
    ]


def _normalize_sfx_transcript_segments(transcript_segments):
    """Convert transcript segment objects/dicts/strings into formatted text lines."""
    if isinstance(transcript_segments, str):
        return transcript_segments.strip()

    formatted = []
    for seg in transcript_segments or []:
        if isinstance(seg, str):
            line = seg.strip()
            if line:
                formatted.append(line)
            continue
        if isinstance(seg, dict):
            text = str(seg.get("text", "")).strip()
            start = seg.get("start")
            end = seg.get("end")
        else:
            text = str(getattr(seg, "text", "")).strip()
            start = getattr(seg, "start", None)
            end = getattr(seg, "end", None)
        if not text:
            continue
        try:
            start_f = float(start)
            end_f = float(end)
            if math.isfinite(start_f) and math.isfinite(end_f):
                formatted.append(f"[{start_f:.2f} - {end_f:.2f}] {text}")
                continue
        except (TypeError, ValueError):
            pass
        formatted.append(text)
    return "\n".join(formatted)


def _extract_sfx_transcript_midpoints(transcript_segments):
    """
    Extract (midpoint_seconds, text_length) pairs from transcript segments so
    deterministic SFX backfill can prefer real spoken moments inside a bucket.
    Supports dict segments, object segments, and '[start - end] text' strings.
    """
    midpoints = []
    for seg in transcript_segments or []:
        start = end = None
        text = ""
        if isinstance(seg, str):
            match = re.match(
                r"^\s*\[\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*\]\s*(.*)$",
                seg,
            )
            if not match:
                continue
            start = float(match.group(1))
            end = float(match.group(2))
            text = match.group(3)
        elif isinstance(seg, dict):
            start = seg.get("start")
            end = seg.get("end")
            text = str(seg.get("text", ""))
            if start is None and seg.get("timestamp") is not None:
                start = seg.get("timestamp")
                end = seg.get("timestamp")
        else:
            start = getattr(seg, "start", None)
            end = getattr(seg, "end", None)
            text = str(getattr(seg, "text", ""))
        try:
            start_f = float(start)
            end_f = float(end)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            continue
        if end_f < start_f:
            start_f, end_f = end_f, start_f
        midpoint = (start_f + end_f) / 2.0
        if math.isfinite(midpoint):
            midpoints.append((midpoint, len(text.strip())))
    midpoints.sort(key=lambda item: item[0])
    return midpoints


def select_funny_sfx_cues(transcript_segments, clip_duration, sfx_files):
    """
    Ask gemini-2.5-flash for funny SFX cues with guaranteed density:
      - at least min_cues = max(1, int(clip_duration // 10)) cues
        (e.g. 30s -> 3, 32s -> 3, 40s -> 4)
      - at most max_cues = max(min_cues + 1, int(round(clip_duration / 7.0)))
      - at least one cue inside every 10-second window (0-10s, 10-20s, ...)
      - timestamp within [1.5, clip_duration - 1.5]
      - minimum 3.5s gap between consecutive cues
      - sfx filename must exist in sfx_files
    If Gemini fails, returns too few cues, or leaves a 10-second bucket empty,
    a deterministic Python backfill adds cues (transcript segment midpoints or
    evenly spaced timestamps) so the minimum density is always met.
    Returns a sorted list of {"timestamp": float, "sfx": filename}.
    """
    sfx_files = [str(name) for name in (sfx_files or []) if name]
    if not sfx_files:
        print("No local SFX files available; skipping SFX cue selection.")
        return []
    try:
        clip_duration = float(clip_duration)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(clip_duration) or clip_duration <= 3.0:
        return []

    min_timestamp = 1.5
    max_timestamp = clip_duration - 1.5
    min_cues = max(1, int(clip_duration // 10))
    max_cues = max(min_cues + 1, int(round(clip_duration / 7.0)))
    min_gap = 3.5

    transcript_text = _normalize_sfx_transcript_segments(transcript_segments)
    transcript_midpoints = _extract_sfx_transcript_midpoints(transcript_segments)

    def _bucket_of(timestamp):
        return int(timestamp // 10.0)

    raw_cues = []
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not transcript_text:
        print(
            "No timestamped transcript segments available; using deterministic "
            "SFX backfill only."
        )
    elif not gemini_key or not genai:
        print(
            "Gemini API key not found or google-genai unavailable; using "
            "deterministic SFX backfill only."
        )
    else:
        sfx_list_text = ", ".join(sfx_files)
        window_descriptions = ", ".join(
            f"{i * 10}-{min((i + 1) * 10, int(math.ceil(max_timestamp)))}s"
            for i in range(min_cues)
        )
        prompt = (
            "You are a viral gaming Shorts editor known for perfectly timed funny sound effects.\n\n"
            f"Clip duration: {clip_duration:.2f} seconds\n"
            f"Required number of cues: at least {min_cues} and at most {max_cues}\n"
            f"Available local SFX filenames (use EXACT filenames only): {sfx_list_text}\n\n"
            "Timestamped transcript segments:\n"
            f"{transcript_text}\n\n"
            "Place at least 1 funny sound effect inside EVERY 10-second window of the video "
            f"({window_descriptions}; i.e. 0-10s, 10-20s, 20-30s, ...) at the funniest, most "
            "chaotic, fail, or punchline moment in each window. Aim each timestamp at the "
            "start of the punchline or peak reaction, never the setup.\n\n"
            "STRICT TIMING RULES (every cue must obey ALL of these):\n"
            f"- Return at least {min_cues} and at most {max_cues} cues total.\n"
            "- Every 10-second window (0-10s, 10-20s, 20-30s, ...) MUST contain at least 1 cue.\n"
            f"- Every timestamp must be a float in seconds within [{min_timestamp:.2f}, "
            f"{max_timestamp:.2f}]. NEVER place an SFX earlier than 1.5s from the start "
            "and NEVER within 1.5s of the end of the clip.\n"
            f"- Every pair of SFX cues must be at least {min_gap:.1f} seconds apart "
            f"(minimum {min_gap:.1f}s gap).\n"
            "- The 'sfx' value MUST be an exact filename copied from the available SFX list.\n\n"
            "Return ONLY a valid JSON object in this exact shape:\n"
            '{"sfx_cues": [{"timestamp": 12.34, "sfx": "example.wav"}]}\n'
            "No markdown, no code fences, no commentary."
        )

        raw_data = None
        try:
            client = genai.Client(api_key=gemini_key, http_options={"api_version": "v1beta"})
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            raw_data = json.loads(response.text.strip())
        except Exception as e:
            print(f"Gemini gemini-2.5-flash SFX cue selection failed: {type(e).__name__}: {e}")
            raw_data = None

        if isinstance(raw_data, dict):
            raw_cues = raw_data.get("sfx_cues", raw_data.get("cues", []))
        elif isinstance(raw_data, list):
            raw_cues = raw_data
        else:
            raw_cues = []
        if not isinstance(raw_cues, list):
            print("Gemini SFX response did not contain a list of cues.")
            raw_cues = []

    sfx_set = set(sfx_files)
    valid_cues = []
    for item in raw_cues:
        if not isinstance(item, dict):
            continue
        sfx_name = item.get("sfx")
        raw_ts = item.get("timestamp", item.get("time"))
        if not isinstance(sfx_name, str) or sfx_name not in sfx_set:
            print(f"Skipping SFX cue with unknown filename: {sfx_name!r}")
            continue
        try:
            timestamp = round(float(raw_ts), 3)
        except (TypeError, ValueError):
            print(f"Skipping SFX cue with invalid timestamp: {raw_ts!r}")
            continue
        if not math.isfinite(timestamp):
            print(f"Skipping SFX cue with non-finite timestamp: {raw_ts!r}")
            continue
        if timestamp < min_timestamp or timestamp > max_timestamp:
            print(
                f"Skipping SFX cue at {timestamp:.3f}s outside "
                f"[{min_timestamp:.2f}, {max_timestamp:.2f}]"
            )
            continue
        valid_cues.append({"timestamp": timestamp, "sfx": sfx_name})

    valid_cues.sort(key=lambda cue: cue["timestamp"])
    spaced_cues = []
    for cue in valid_cues:
        if spaced_cues and (cue["timestamp"] - spaced_cues[-1]["timestamp"]) < min_gap - 1e-9:
            print(
                f"Skipping SFX cue {cue['sfx']} at {cue['timestamp']:.3f}s: "
                f"less than {min_gap:.1f}s after {spaced_cues[-1]['timestamp']:.3f}s"
            )
            continue
        spaced_cues.append(cue)
        if len(spaced_cues) >= max_cues:
            break

    gemini_cue_count = len(spaced_cues)
    chosen = list(spaced_cues)

    def _far_enough(timestamp):
        return all(
            abs(timestamp - cue["timestamp"]) >= min_gap - 1e-9 for cue in chosen
        )

    def _pick_sfx_name(bucket_index, timestamp):
        recent = {cue["sfx"] for cue in chosen[-2:]}
        pool = [name for name in sfx_files if name not in recent] or list(sfx_files)
        local_rng = random.Random(
            f"{clip_duration:.2f}:{bucket_index}:{int(round(timestamp * 100))}:{len(chosen)}"
        )
        return local_rng.choice(pool)

    backfilled_count = 0
    for bucket_idx in range(min_cues):
        if any(_bucket_of(cue["timestamp"]) == bucket_idx for cue in chosen):
            continue
        bucket_low = max(min_timestamp, bucket_idx * 10.0)
        bucket_high = min(max_timestamp, (bucket_idx + 1) * 10.0 - 1e-6)
        if bucket_high < bucket_low:
            bucket_high = bucket_low

        # Prefer transcript segment midpoints inside this bucket, then evenly
        # spaced grid timestamps, then a fine scan if spacing conflicts.
        candidate_positions = []
        for midpoint, _weight in transcript_midpoints:
            if bucket_low <= midpoint <= bucket_high:
                candidate_positions.append(round(midpoint, 3))
        center = round((bucket_low + bucket_high) / 2.0, 3)
        candidate_positions.append(center)
        span = bucket_high - bucket_low
        if span <= 0:
            candidate_positions.append(round(bucket_low, 3))
        else:
            candidate_positions.extend(
                round(bucket_low + span * k / 8.0, 3) for k in range(9)
            )

        ordered_candidates = []
        seen_candidates = set()
        for cand in candidate_positions:
            cand = max(min_timestamp, min(max_timestamp, round(cand, 3)))
            if cand not in seen_candidates:
                seen_candidates.add(cand)
                ordered_candidates.append(cand)

        chosen_ts = None
        for cand in ordered_candidates:
            if _far_enough(cand):
                chosen_ts = cand
                break
        if chosen_ts is None:
            scan = bucket_low
            while scan <= bucket_high + 1e-9:
                scan_ts = round(min(max_timestamp, scan), 3)
                if _far_enough(scan_ts):
                    chosen_ts = scan_ts
                    break
                scan += 0.1

        if chosen_ts is None:
            print(
                f"SFX backfill could not place a cue in bucket {bucket_idx * 10}-"
                f"{(bucket_idx + 1) * 10}s without breaking the {min_gap:.1f}s gap."
            )
            continue

        chosen.append(
            {
                "timestamp": chosen_ts,
                "sfx": _pick_sfx_name(bucket_idx, chosen_ts),
            }
        )
        backfilled_count += 1

    # Keep within max_cues, trimming redundant cues (extra buckets or multiple
    # cues in the same bucket) without ever emptying a required 10s bucket.
    while len(chosen) > max_cues:
        bucket_counts = {}
        for cue in chosen:
            b = _bucket_of(cue["timestamp"])
            bucket_counts[b] = bucket_counts.get(b, 0) + 1
        removable = None
        for cue in reversed(chosen):
            b = _bucket_of(cue["timestamp"])
            if b >= min_cues or bucket_counts.get(b, 0) > 1:
                removable = cue
                break
        if removable is None:
            break
        chosen.remove(removable)

    chosen.sort(key=lambda cue: cue["timestamp"])
    print(
        f"Selected {len(chosen)} SFX cues ({gemini_cue_count} from Gemini, "
        f"{backfilled_count} backfilled; required min {min_cues}, max {max_cues}): "
        + (
            ", ".join(f"{c['sfx']}@{c['timestamp']:.2f}s" for c in chosen)
            if chosen
            else "none"
        )
    )
    return chosen


def apply_sfx_cues_to_video(video_path, sfx_cues, output_path):
    """
    Mix local SFX cues into a rendered Short's audio while copying the video
    stream untouched (`-c:v copy`). Uses adelay per cue and amix with normalize=0
    so the streamer's voice never ducks when an SFX fires.
    Returns True when SFX were mixed, False when skipped/copied.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found for SFX mixing: {video_path}")

    try:
        video_duration = get_video_duration(video_path)
    except Exception:
        video_duration = None

    valid_cues = []
    for cue in sfx_cues or []:
        if isinstance(cue, dict):
            raw_ts = cue.get("timestamp")
            sfx_name = cue.get("sfx")
        elif isinstance(cue, (tuple, list)) and len(cue) >= 2:
            raw_ts, sfx_name = cue[0], cue[1]
        else:
            continue
        try:
            timestamp = float(raw_ts)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(timestamp) or timestamp < 0.0:
            continue
        if video_duration is not None and timestamp > video_duration:
            print(f"Skipping SFX cue at {timestamp:.3f}s beyond video duration {video_duration:.2f}s")
            continue
        if not isinstance(sfx_name, str) or Path(sfx_name).name != sfx_name:
            print(f"Skipping SFX cue with invalid filename: {sfx_name!r}")
            continue
        sfx_path = SFX_DIR / sfx_name
        if not sfx_path.is_file():
            print(f"Skipping SFX cue with missing file: {sfx_path}")
            continue
        valid_cues.append((timestamp, sfx_name, sfx_path))

    valid_cues.sort(key=lambda item: item[0])
    if not valid_cues:
        print(f"No valid SFX cues for {video_path.name}; skipping SFX mixing.")
        if output_path.resolve() != video_path.resolve():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(video_path, output_path)
        return False

    placed_summary = ", ".join(
        f"{name}@{timestamp:.2f}s" for timestamp, name, _ in valid_cues
    )
    print(f"Mixing {len(valid_cues)} SFX cue(s) into {video_path.name}: {placed_summary}")

    cmd = ["ffmpeg", "-y", "-i", str(video_path)]
    for _timestamp, _name, sfx_path in valid_cues:
        cmd.extend(["-i", str(sfx_path)])

    filter_parts = [
        "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[base];"
    ]
    mix_labels = ["[base]"]
    for idx, (timestamp, _name, _sfx_path) in enumerate(valid_cues, start=1):
        delay_ms = int(timestamp * 1000)
        filter_parts.append(
            f"[{idx}:a]aresample=44100,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume=0.80,adelay={delay_ms}|{delay_ms}[sfx{idx}];"
        )
        mix_labels.append(f"[sfx{idx}]")
    filter_parts.append(
        "".join(mix_labels)
        + f"amix=inputs={len(valid_cues) + 1}:duration=first:dropout_transition=0:normalize=0[aout]"
    )
    filtergraph = "".join(filter_parts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend([
        "-filter_complex", filtergraph,
        "-map", "0:v:0",
        "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path),
    ])
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)
    print(f"SFX mix complete -> {output_path.name} ({placed_summary})")
    return True


def transcribe_and_verify(video_path):
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(video_path), word_timestamps=True)

    if info.language != "en" or info.language_probability < 0.75:
        print(f"Whisper rejected audio: detected language='{info.language}' with prob={info.language_probability:.2f}")
        return None, None, None

    all_words = []
    full_transcript_parts = []
    for seg in segments:
        full_transcript_parts.append(seg.text)
        for w in seg.words or []:
            all_words.append(w)

    transcript = " ".join(full_transcript_parts).strip()
    return all_words, info, transcript


def build_jumpcut_timeline(all_words, original_duration):
    """
    Groups consecutive words into active speech segments whenever silence gap <= 0.85s.
    Pads each active speech segment by 0.15s before start and 0.20s after end.
    Keeps total kept duration >= 10s. If trimmed < 10s, keeps original untrimmed duration.
    Ensures total kept duration is capped at 58.5s so video strictly qualifies as a Short/Reel.
    Remaps word timestamps to match jump-cut timeline.
    Returns: timeline_segments (list of dicts with start, end), remapped_words, total_duration
    """
    MAX_SHORT_DURATION = 58.5

    if not all_words:
        dur = min(original_duration, MAX_SHORT_DURATION)
        timeline = [{"start": 0.0, "end": dur}]
        return timeline, [], dur

    # 1. Group words where gap <= 0.85s
    raw_speech_groups = []
    current_group = [all_words[0]]

    for w in all_words[1:]:
        gap = w.start - current_group[-1].end
        if gap <= 0.85:
            current_group.append(w)
        else:
            raw_speech_groups.append(current_group)
            current_group = [w]
    if current_group:
        raw_speech_groups.append(current_group)

    # 2. Pad each segment: start - 0.15s, end + 0.20s, and clamp to [0, original_duration]
    padded_segments = []
    for grp in raw_speech_groups:
        start = max(0.0, grp[0].start - 0.15)
        end = min(original_duration, grp[-1].end + 0.20)
        padded_segments.append({"start": start, "end": end, "words": grp})

    # 3. Merge overlapping padded segments
    merged_speech_segments = []
    for seg in padded_segments:
        if not merged_speech_segments:
            merged_speech_segments.append(seg)
        else:
            prev = merged_speech_segments[-1]
            if seg["start"] <= prev["end"]:
                prev["end"] = max(prev["end"], seg["end"])
                prev["words"].extend(seg["words"])
            else:
                merged_speech_segments.append(seg)

    total_kept_speech = sum(s["end"] - s["start"] for s in merged_speech_segments)

    # 4. If total speech duration is < 10s, keep original untrimmed duration (capped at 58.5s)
    if total_kept_speech < 10.0:
        dur = min(original_duration, MAX_SHORT_DURATION)
        print(f"Total speech duration ({total_kept_speech:.2f}s) < 10s. Keeping original duration capped at {dur:.2f}s.")
        timeline = [{"start": 0.0, "end": dur}]
        remapped_words = [
            {"word": w.word, "start": w.start, "end": min(w.end, dur)}
            for w in all_words
            if w.start < dur
        ]
        return timeline, remapped_words, dur

    # Build jump-cut timeline (only kept speech segments are retained)
    timeline = []
    remapped_words = []
    accumulated_time = 0.0

    for seg in merged_speech_segments:
        seg_start = seg["start"]
        seg_end = seg["end"]
        seg_dur = seg_end - seg_start

        if accumulated_time + seg_dur > MAX_SHORT_DURATION:
            allowed_dur = MAX_SHORT_DURATION - accumulated_time
            if allowed_dur > 0.1:
                seg_end = seg_start + allowed_dur
                timeline.append({"start": seg_start, "end": seg_end})

                for w in seg["words"]:
                    if w.start < seg_end:
                        word_offset_start = w.start - seg_start
                        word_offset_end = min(w.end, seg_end) - seg_start
                        new_w_start = accumulated_time + word_offset_start
                        new_w_end = accumulated_time + word_offset_end
                        remapped_words.append({
                            "word": w.word,
                            "start": new_w_start,
                            "end": new_w_end
                        })
                accumulated_time += allowed_dur
            break
        else:
            timeline.append({"start": seg_start, "end": seg_end})

            for w in seg["words"]:
                word_offset_start = w.start - seg_start
                word_offset_end = w.end - seg_start
                new_w_start = accumulated_time + word_offset_start
                new_w_end = accumulated_time + word_offset_end
                remapped_words.append({
                    "word": w.word,
                    "start": new_w_start,
                    "end": new_w_end
                })

            accumulated_time += seg_dur

    print(f"Jump-cut silence removal applied: {original_duration:.2f}s -> {accumulated_time:.2f}s (capped at {MAX_SHORT_DURATION}s)")
    return timeline, remapped_words, accumulated_time


def fallback_metadata(broadcaster, raw_title):
    clean_title = re.sub(r"https?://\S+", "", raw_title)
    clean_title = re.sub(r"#\S+", "", clean_title)
    clean_title = "".join(c for c in clean_title if 32 <= ord(c) < 127).strip()
    clean_title = re.sub(r"\s+", " ", clean_title)
    # Remove stray quote characters
    clean_title = clean_title.replace('"', "").replace("'", "")

    clean_broadcaster = "".join(c for c in broadcaster if 32 <= ord(c) < 127).strip()

    # Strip duplicate streamer prefix
    if clean_broadcaster and clean_title.upper().startswith(clean_broadcaster.upper()):
        clean_title = clean_title[len(clean_broadcaster):].lstrip(":- ").strip()

    prefix = f"{clean_broadcaster.upper()}: " if clean_broadcaster else ""
    full_text = f"{prefix}{clean_title}"

    # Wrap at word boundaries, max 24 chars per line, max 2 lines
    wrapped_lines = textwrap.wrap(full_text.upper(), width=24)[:2]
    hook = "\\N".join(wrapped_lines) if wrapped_lines else full_text.upper()[:24]

    yt_title = f"{full_text[:75]} #Shorts"
    ig_caption = (
        f"{full_text}\n\n"
        f"GTA 6 action from {broadcaster}!\n\n"
        "#GTAVI #GTA6 #Gaming #TwitchClips #GamingClips #RockstarGames "
        "#Shorts #Reels #ViralGaming #Gamer #GrandTheftAuto #Gameplay"
    )

    return {
        "hook_title": hook,
        "yt_title": yt_title,
        "ig_caption": ig_caption
    }


def generate_ai_metadata(broadcaster, raw_title, transcript):
    """
    Calls Google AI Studio Gemini API (google-genai SDK) to generate viral
    hook_title, yt_title, and ig_caption. Tries gemini-2.5-flash first,
    then falls back to gemini-3.8-flash. If both fail, uses fallback_metadata().
    Uses v1beta API version to support JSON mode and newer endpoints cleanly.
    """
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key or not genai:
        print("Gemini API key not found or google-genai not imported. Using fallback metadata.")
        return fallback_metadata(broadcaster, raw_title)

    prompt = (
        f"You are an expert viral gaming content creator specializing in Grand Theft Auto VI (GTA 6) Shorts and Reels.\n\n"
        f"Twitch Streamer: {broadcaster}\n"
        f"Original Clip Title: {raw_title}\n"
        f"Spoken Transcript: {transcript}\n\n"
        f"Based on this context, return a strictly valid JSON object with EXACTLY these three fields:\n"
        f"1. 'hook_title': A bold, curiosity-driven 2-line on-screen hook for the middle seam of the video. "
        f"Maximum 48 characters total. Separate the two lines with a standard newline '\\n' or a pipe '|' (e.g. 'LINE 1\\nLINE 2' or 'LINE 1|LINE 2'). "
        f"Strictly uppercase standard ASCII letters, numbers, and basic punctuation only. NO emojis, NO underscores. "
        f"Write a complete, punchy 2-line hook (max 24 characters per line, 2 lines max) that finishes its thought "
        f"cleanly—never end mid-sentence or with an unclosed quote.\n"
        f"2. 'yt_title': A catchy, high-CTR YouTube Shorts title under 75 characters that sparks immense curiosity and ends with '#Shorts'.\n"
        f"3. 'ig_caption': A 2-line engaging Instagram Reels caption summarizing the funny or crazy moment with a call-to-action "
        f"(such as 'Follow for daily GTA 6 clips!'), followed by a blank line and 12-15 relevant high-reach gaming/GTA VI hashtags "
        f"(e.g. #GTAVI #GTA6 #GrandTheftAuto6 #TwitchClips #GamingClips #Reels).\n\n"
        f"Return ONLY the raw JSON object, without markdown formatting or code blocks."
    )

    models_to_try = ["gemini-2.5-flash", "gemini-3.8-flash"]

    for model_name in models_to_try:
        try:
            client = genai.Client(api_key=gemini_key, http_options={"api_version": "v1beta"})
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            text = response.text.strip()
            data = json.loads(text)

            raw_hook = data.get("hook_title", "").strip().upper()
            # Convert standard \n or pipe into ASS newline \N safely (never decoding raw \N in JSON)
            hook_title = raw_hook.replace("\\n", "\n").replace("|", "\n")
            hook_title = hook_title.replace("\r", "").replace("\n", "\\N")
            hook_title = "".join(c for c in hook_title if 32 <= ord(c) < 127)
            # Ensure max ~48 characters total
            if len(hook_title.replace("\\N", " ")) > 48:
                parts = hook_title.split("\\N")
                if len(parts) >= 2:
                    hook_title = f"{parts[0][:24]}\\N{parts[1][:24]}"
                else:
                    hook_title = hook_title[:48]

            yt_title = data.get("yt_title", "").strip()
            if not yt_title.endswith("#Shorts"):
                yt_title = f"{yt_title[:67]} #Shorts"
            else:
                if len(yt_title) > 75:
                    yt_title = f"{yt_title[:67]} #Shorts"

            ig_caption = data.get("ig_caption", "").strip()

            if not hook_title or not yt_title or not ig_caption:
                raise ValueError("Incomplete metadata fields from Gemini response.")

            print(f"Gemini AI ({model_name}) Generated Hook: {hook_title}")
            print(f"Gemini AI ({model_name}) Generated YT Title: {yt_title}")
            return {
                "hook_title": hook_title,
                "yt_title": yt_title,
                "ig_caption": ig_caption
            }

        except Exception as e:
            print(f"Gemini {model_name} failed: {type(e).__name__}: {e}")
            continue

    print("All Gemini models failed. Reverting to fallback metadata.")
    return fallback_metadata(broadcaster, raw_title)


def write_ass_subtitles(remapped_words, ass_path, total_duration, hook_text, has_webcam=True):
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,"
        "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
        "Alignment,MarginL,MarginR,MarginV,Encoding\n"
        "Style: Hook,Arial,62,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,2,5,50,50,0,1\n"
        "Style: Default,Arial,68,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,0,2,45,45,420,1\n\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )
    lines = []

    # Hook banner across seam (y=680 if webcam split, or top area if fallback)
    seam_y = 680 if has_webcam else 300
    end_time_str = format_ass_time(total_duration)
    lines.append(f"Dialogue: 1,0:00:00.00,{end_time_str},Hook,,0,0,0,,{{\\pos(540,{seam_y})}}{hook_text}")

    # Spoken subtitles
    for w in remapped_words:
        w_text = w["word"].strip().upper() if isinstance(w, dict) else w.word.strip().upper()
        w_text = "".join(c for c in w_text if 32 <= ord(c) < 127)
        if not w_text:
            continue
        w_start = w["start"] if isinstance(w, dict) else w.start
        w_end = w["end"] if isinstance(w, dict) else w.end
        lines.append(f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,{w_text}")

    Path(ass_path).write_text(header + "\n".join(lines), encoding="utf-8")


def render_split_vertical(raw_mp4, ass_path, out_mp4, timeline_segments, cam_box):
    """
    1. Concatenate jump-cut segments into joined.mp4.
    2. Render split-screen 1080x1920:
       - If cam_box:
         [0:v]crop=cw:ch:cx:cy,scale=1080:680[top];
         [0:v]scale=1080:1240:force_original_aspect_ratio=increase,crop=1080:1240[bottom];
         [top][bottom]vstack=inputs=2,ass=ass_path[outv]
       - If no cam_box (faceless fallback):
         [0:v]split=2[bg][fg];
         [bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=24:2[bgblur];
         [fg]scale=1080:-2[fgscaled];
         [bgblur][fgscaled]overlay=(W-w)/2:(H-h)/2,ass=ass_path[outv]
    """
    temp_dir = tempfile.mkdtemp(prefix="render_split_")
    try:
        segment_files = []
        for i, seg in enumerate(timeline_segments):
            seg_start = seg["start"]
            seg_dur = seg["end"] - seg["start"]
            if seg_dur <= 0.05:
                continue

            seg_file = os.path.join(temp_dir, f"seg_{i:03d}.mp4")
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{seg_start:.3f}",
                "-i", str(raw_mp4),
                "-t", f"{seg_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-c:a", "aac", "-b:a", "128k",
                "-avoid_negative_ts", "make_zero",
                seg_file
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            segment_files.append(seg_file)

        if not segment_files:
            raise RuntimeError("No valid segments rendered during jump-cut.")

        joined_mp4 = os.path.join(temp_dir, "joined.mp4")
        if len(segment_files) == 1:
            joined_mp4 = segment_files[0]
        else:
            concat_list = os.path.join(temp_dir, "concat.txt")
            with open(concat_list, "w", encoding="utf-8") as f:
                for s in segment_files:
                    f.write(f"file '{Path(s).as_posix()}'\n")

            concat_cmd = [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", concat_list,
                "-c", "copy",
                joined_mp4
            ]
            subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        escaped_ass = Path(ass_path).as_posix().replace(":", r"\:")

        if cam_box:
            cx, cy, cw, ch = cam_box
            filtergraph = (
                f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale=1080:680[top];"
                f"[0:v]scale=1080:1240:force_original_aspect_ratio=increase,crop=1080:1240[bottom];"
                f"[top][bottom]vstack=inputs=2,ass={escaped_ass}[outv]"
            )
        else:
            filtergraph = (
                f"[0:v]split=2[bg][fg];"
                f"[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=24:2[bgblur];"
                f"[fg]scale=1080:-2[fgscaled];"
                f"[bgblur][fgscaled]overlay=(W-w)/2:(H-h)/2,ass={escaped_ass}[outv]"
            )

        final_cmd = [
            "ffmpeg", "-y",
            "-i", joined_mp4,
            "-filter_complex", filtergraph,
            "-map", "[outv]",
            "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(out_mp4)
        ]
        subprocess.run(final_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _find_ffmpeg_font():
    """Return an available bold TrueType font path for FFmpeg drawtext, if any."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ]
    for path in candidates:
        try:
            if Path(path).is_file():
                return path
        except Exception:
            continue
    return None


def apply_end_cta_overlay(video_path, output_path, duration, text=None, cta_seconds=None):
    """
    Overlay a clean, subtle 'SUBSCRIBE FOR MORE CLIPS' badge over the final
    3.0 seconds of a yt3 Short using FFmpeg drawtext. Video is re-encoded,
    audio is copied. Falls back to copying the source untouched if drawtext
    fails so the upload is never blocked.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found for CTA overlay: {video_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cta_text = (text or YT3_END_CTA_TEXT).strip() or YT3_END_CTA_TEXT
    try:
        cta_seconds = float(YT3_END_CTA_SECONDS if cta_seconds is None else cta_seconds)
    except (TypeError, ValueError):
        cta_seconds = YT3_END_CTA_SECONDS
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        try:
            duration = float(get_video_duration(video_path))
        except Exception:
            duration = None
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        duration = None

    start_time = max(0.0, (duration - cta_seconds) if duration is not None else 0.0)
    escaped_text = (
        cta_text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    )
    font_path = _find_ffmpeg_font()
    vf_parts = ["drawtext="]
    if font_path:
        escaped_font = font_path.replace("\\", "/").replace(":", "\\:")
        vf_parts.append(f"fontfile='{escaped_font}':")
    vf_parts.extend([
        f"text='{escaped_text}':",
        "fontcolor=white:fontsize=36:",
        "box=1:boxcolor=black@0.58:boxborderw=18:",
        "x=(w-text_w)/2:y=h-360:",
        f"enable='gte(t,{start_time:.3f})'",
    ])
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", "".join(vf_parts),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(output_path),
    ]
    try:
        subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True
        )
        print(
            f"Added yt3 end CTA '{cta_text}' for final {cta_seconds:.1f}s "
            f"-> {output_path.name}"
        )
        return output_path
    except Exception as e:
        print(f"yt3 end CTA overlay failed for {video_path.name} ({e}); using clean video.")
        try:
            if output_path.exists():
                output_path.unlink()
        except Exception:
            pass
        shutil.copyfile(video_path, output_path)
        return output_path


def _load_bold_font(size):
    """Load a bold TrueType font for Pillow overlays, with safe fallbacks."""
    if ImageFont is None:
        return None
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def _create_hook_overlay(hook_text, out_png, width=1080, height=1920):
    """Render bold centered white hook text with a black outline as a transparent PNG."""
    if Image is None or ImageDraw is None:
        raise RuntimeError("Pillow is required to build the narrated intro overlay.")

    text = (hook_text or "").replace("\\N", "\n").strip()
    text = re.sub(r"[ \t]+", " ", text)
    if not text:
        text = "WATCH THIS"
    wrapped = textwrap.fill(text, width=18)

    font_size = 104
    font = _load_bold_font(font_size)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    spacing = int(font_size * 0.18)

    while font_size > 44:
        font = _load_bold_font(font_size)
        spacing = int(font_size * 0.18)
        bbox = draw.multiline_textbbox(
            (0, 0), wrapped, font=font, align="center", spacing=spacing, stroke_width=8
        )
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        if text_w <= width - 140 and text_h <= height * 0.42:
            break
        font_size -= 6

    common = dict(
        font=font, fill=(255, 255, 255, 255), align="center",
        spacing=spacing, stroke_width=8, stroke_fill=(0, 0, 0, 255),
    )
    try:
        draw.multiline_text((width // 2, height // 2), wrapped, anchor="mm", **common)
    except Exception:
        bbox = draw.multiline_textbbox(
            (0, 0), wrapped, font=font, align="center", spacing=spacing, stroke_width=8
        )
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        draw.multiline_text(
            ((width - text_w) // 2, (height - text_h) // 2), wrapped, **common
        )

    img.save(out_png)


def _create_pill_overlay(label, out_png):
    """Render the persistent '#N • CLIP NAME' top pill as a compact transparent PNG."""
    if Image is None or ImageDraw is None:
        raise RuntimeError("Pillow is required to build the countdown pill overlay.")

    label = (label or "").strip()
    font_size = 58
    stroke = 5
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    measure = ImageDraw.Draw(dummy)

    font = _load_bold_font(font_size)
    bbox = measure.textbbox((0, 0), label, font=font, stroke_width=stroke)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    while text_w > 960 and font_size > 34:
        font_size -= 4
        font = _load_bold_font(font_size)
        bbox = measure.textbbox((0, 0), label, font=font, stroke_width=stroke)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

    pad_x, pad_y = 42, 22
    width = min(1080, text_w + pad_x * 2)
    height = text_h + pad_y * 2
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, width - 1, height - 1], radius=height // 2, fill=(0, 0, 0, 185)
    )

    common = dict(
        font=font, fill=(255, 255, 255, 255), stroke_width=stroke,
        stroke_fill=(0, 0, 0, 255),
    )
    try:
        draw.text((width // 2, height // 2), label, anchor="mm", **common)
    except Exception:
        draw.text(((width - text_w) // 2, (height - text_h) // 2), label, **common)

    img.save(out_png)


def generate_tts_audio(text, out_mp3, voice="en-US-AndrewNeural", rate="+8%"):
    """
    Synthesize narration with edge-tts and return the exact MP3 duration in seconds.
    """
    if edge_tts is None:
        raise RuntimeError("edge-tts is not installed; cannot synthesize narration.")
    text = (text or "").strip()
    if not text:
        raise ValueError("Cannot synthesize empty narration text.")

    async def _save():
        communicator = edge_tts.Communicate(text, voice, rate=rate)
        await communicator.save(str(out_mp3))

    asyncio.run(_save())
    duration = get_video_duration(out_mp3)
    print(f"TTS narration saved to {out_mp3} ({duration:.2f}s)")
    return duration


def _fallback_ig_intro_narration(streamer_name):
    return (
        f"{streamer_name} turns a routine moment into total chaos, and the reaction "
        f"is exactly why this clip blew up online."
    )


def generate_ig_intro_narration(transcript, clip_title, streamer_name):
    """
    Write 1-2 sentences (12-22 words) of original context/stakes commentary for an
    Instagram Reel intro. Falls back to a safe template when Gemini is unavailable.
    """
    fallback = _fallback_ig_intro_narration(streamer_name or "this streamer")
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key or not genai:
        return fallback

    prompt = (
        "You are a sharp short-form gaming commentator writing the spoken intro for an "
        "Instagram Reel.\n\n"
        f"Streamer: {streamer_name}\n"
        f"Clip title: {clip_title}\n"
        f"Spoken transcript: {transcript}\n\n"
        "Write ORIGINAL commentary that explains the context and stakes of the moment "
        "in 1-2 sentences and 12-22 words total. Do not quote the clip. "
        "No hashtags, no emojis, no stage directions.\n\n"
        "Return ONLY a JSON object with one field: {\"narration\": \"...\"}"
    )

    for model_name in ["gemini-2.5-flash", "gemini-3.8-flash"]:
        try:
            client = genai.Client(api_key=gemini_key, http_options={"api_version": "v1beta"})
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            data = json.loads(response.text.strip())
            narration = re.sub(r"\s+", " ", (data.get("narration") or "").strip())
            narration = narration.replace("\n", " ")
            word_count = len(narration.split())
            if not narration or not (12 <= word_count <= 22):
                raise ValueError(f"narration word count {word_count} outside 12-22")
            print(f"Gemini AI ({model_name}) IG intro narration: {narration}")
            return narration
        except Exception as e:
            print(f"Gemini {model_name} IG intro narration failed: {type(e).__name__}: {e}")
            continue

    print("All Gemini models failed for IG intro narration. Using fallback.")
    return fallback


def build_blurred_narrated_intro(source_video_path, hook_text, narration_text, out_path):
    """
    Build a 1080x1920 blurred clip intro with bold centered hook text and TTS narration.
    The intro lasts exactly narration_duration + 0.35s and uses AAC 44100Hz stereo audio.
    """
    temp_dir = tempfile.mkdtemp(prefix="ig_intro_")
    try:
        narration_mp3 = os.path.join(temp_dir, "narration.mp3")
        overlay_png = os.path.join(temp_dir, "hook.png")

        audio_dur = generate_tts_audio(narration_text, narration_mp3)
        intro_dur = audio_dur + 0.35
        _create_hook_overlay(hook_text, overlay_png)

        filtergraph = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,boxblur=25:5,eq=brightness=-0.12,setsar=1,fps=30[bg];"
            "[bg][1:v]overlay=(W-w)/2:(H-h)/2:format=auto[v];"
            "[2:a]aresample=44100,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={intro_dur:.3f}[a]"
        )
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1", "-i", str(source_video_path),
            "-loop", "1", "-i", overlay_png,
            "-i", narration_mp3,
            "-filter_complex", filtergraph,
            "-map", "[v]", "-map", "[a]",
            "-t", f"{intro_dur:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print(f"Built narrated blurred intro ({intro_dur:.2f}s): {out_path}")
        return intro_dur
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def render_instagram_reel_with_intro(
    source_video_path, hook_text, narration_text, reel_path, out_path
):
    """
    Prepend a blurred narrated intro to an already-rendered vertical Reel.
    The Reel body is sped up to 1.08x with setpts/atempo; YouTube renders are untouched.
    """
    temp_dir = tempfile.mkdtemp(prefix="ig_reel_")
    try:
        intro_path = os.path.join(temp_dir, "intro.mp4")
        build_blurred_narrated_intro(
            source_video_path, hook_text, narration_text, intro_path
        )

        filtergraph = (
            "[0:v]fps=30,format=yuv420p,setsar=1[iv];"
            "[0:a]aresample=44100,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo[ia];"
            f"[1:v]setpts=PTS/{IG_INTRO_SPEED},fps=30,format=yuv420p,setsar=1[rv];"
            f"[1:a]atempo={IG_INTRO_SPEED},aresample=44100,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo[ra];"
            "[iv][ia][rv][ra]concat=n=2:v=1:a=1[v][a]"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", intro_path,
            "-i", str(reel_path),
            "-filter_complex", filtergraph,
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print(f"Rendered Instagram Reel with narrated intro: {out_path}")
        return True
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def upload_youtube(
    video_path,
    title,
    refresh_token=None,
    channel_label="Primary",
    privacy_status="public",
    publish_at=None,
    description=None,
):
    refresh_token = refresh_token or os.getenv("YT_REFRESH_TOKEN")
    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    status = {
        "privacyStatus": privacy_status,
        "selfDeclaredMadeForKids": False,
    }
    if publish_at:
        # YouTube requires scheduled uploads to be private with a future publishAt.
        status["privacyStatus"] = "private"
        status["publishAt"] = publish_at

    body = {
        "snippet": {
            "title": f"{title[:85]} #Shorts" if not title.endswith("#Shorts") else title[:95],
            "description": description or f"{title}\n\n#Shorts #Gaming #GTAVI",
            "categoryId": "20",
        },
        "status": status,
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = req.execute()
    print(f"Uploaded YouTube Video ID ({channel_label}):", resp["id"])
    return resp["id"]


def upload_instagram_reel(video_path, ig_caption, clip_id):
    """
    Uploads video to Instagram Reels using a temporary GitHub Release as the public video host.
    1. Creates temporary release on Anvillll/yt-shorts-pipeline (tag: temp-reel-{clip_id}-{ts})
    2. Uploads video asset and retrieves browser_download_url
    3. Initiates Reels media container on Instagram Graph API
    4. Polls status until FINISHED (up to 90s)
    5. Publishes Reel
    6. Finally block cleans up GitHub release and git tag.
    """
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    ig_user_id = os.environ.get("IG_USER_ID", "").strip()
    ig_access_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()

    if not ig_user_id or not ig_access_token:
        print("Instagram credentials (IG_USER_ID / IG_ACCESS_TOKEN) not set. Skipping Instagram Reel upload.")
        return False

    if not github_token:
        print("GITHUB_TOKEN not provided. Cannot host temporary release for Instagram Reel. Skipping.")
        return False

    repo = os.environ.get("GITHUB_REPOSITORY", "Anvillll/yt-shorts-pipeline")
    headers_gh = {
        "Authorization": f"Bearer {github_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    tag_name = f"temp-reel-{clip_id}-{int(time.time())}"
    release_id = None
    browser_download_url = None

    try:
        # 1. Create temporary GitHub release
        print(f"Creating temporary GitHub release: {tag_name}")
        create_rel_res = requests.post(
            f"https://api.github.com/repos/{repo}/releases",
            headers=headers_gh,
            json={
                "tag_name": tag_name,
                "name": f"Temp Reel {clip_id}",
                "body": "Temporary release for Instagram Reels hosting.",
                "draft": False,
                "prerelease": True
            },
            timeout=20
        )
        if create_rel_res.status_code >= 400:
            print(f"GitHub release creation error HTTP {create_rel_res.status_code}: {create_rel_res.text}")
        create_rel_res.raise_for_status()
        rel_data = create_rel_res.json()
        release_id = rel_data["id"]
        upload_url = rel_data["upload_url"].split("{")[0]

        # 2. Upload video asset to release
        asset_name = f"{clip_id}_reel.mp4"
        upload_asset_url = f"{upload_url}?name={asset_name}"
        headers_upload = {
            "Authorization": f"Bearer {github_token}",
            "Content-Type": "video/mp4",
        }
        print(f"Uploading video asset to temporary release ({asset_name})...")
        with open(video_path, "rb") as f:
            up_res = requests.post(upload_asset_url, headers=headers_upload, data=f, timeout=120)
        if up_res.status_code >= 400:
            print(f"GitHub asset upload error HTTP {up_res.status_code}: {up_res.text}")
        up_res.raise_for_status()
        browser_download_url = up_res.json().get("browser_download_url")
        print(f"Temporary asset download URL: {browser_download_url}")

        # Wait 2 seconds for GitHub release asset CDN to propagate
        time.sleep(2)

        # Resolve 302 redirect to the direct CDN URL for Meta's crawler
        direct_video_url = browser_download_url
        try:
            head_res = requests.head(browser_download_url, allow_redirects=True, timeout=15)
            if head_res.status_code >= 400:
                print(f"GitHub asset HEAD error HTTP {head_res.status_code}: {head_res.text}")
            direct_video_url = head_res.url or browser_download_url
        except Exception as e:
            print(f"Could not resolve direct CDN URL ({e}). Falling back to release asset URL.")
        print(f"Resolved direct CDN video URL: {direct_video_url}")

        # 3. Create Reels container via Instagram Graph API
        print("Creating Instagram Reels media container...")
        container_url = f"https://graph.facebook.com/v21.0/{ig_user_id}/media"
        c_res = requests.post(
            container_url,
            data={
                "media_type": "REELS",
                "video_url": direct_video_url,
                "caption": ig_caption,
                "access_token": ig_access_token,
            },
            timeout=30
        )
        if c_res.status_code >= 400:
            print(f"Instagram container creation error HTTP {c_res.status_code}: {c_res.text}")
        c_res.raise_for_status()
        creation_id = c_res.json().get("id")
        print(f"Reels container created. Creation ID: {creation_id}")

        # 4. Poll status until FINISHED (up to 90 seconds)
        status_url = f"https://graph.facebook.com/v21.0/{creation_id}"
        poll_start = time.time()
        is_ready = False

        while time.time() - poll_start < 90:
            time.sleep(5)
            s_res = requests.get(
                status_url,
                params={"fields": "status_code", "access_token": ig_access_token},
                timeout=15
            )
            if s_res.status_code >= 400:
                print(f"Instagram status check error HTTP {s_res.status_code}: {s_res.text}")
            s_res.raise_for_status()
            status_code = s_res.json().get("status_code")
            print(f"Instagram container status: {status_code}")

            if status_code == "FINISHED":
                is_ready = True
                break
            elif status_code == "ERROR":
                raise RuntimeError(f"Instagram media processing failed: {s_res.text}")

        if not is_ready:
            raise TimeoutError("Timed out waiting for Instagram Reel container to finish processing.")

        # 5. Publish the Reel
        print("Publishing Reel to Instagram...")
        publish_url = f"https://graph.facebook.com/v21.0/{ig_user_id}/media_publish"
        p_res = requests.post(
            publish_url,
            data={"creation_id": creation_id, "access_token": ig_access_token},
            timeout=30
        )
        if p_res.status_code >= 400:
            print(f"Instagram publish error HTTP {p_res.status_code}: {p_res.text}")
        p_res.raise_for_status()
        published_id = p_res.json().get("id")
        print(f"Successfully published Instagram Reel! Reel ID: {published_id}")
        return True

    except Exception as e:
        print(f"Instagram Reel upload failed: {e}")
        return False

    finally:
        # 6. Cleanup temporary release and git tag
        if release_id:
            print(f"Deleting temporary release ID {release_id}...")
            try:
                requests.delete(f"https://api.github.com/repos/{repo}/releases/{release_id}", headers=headers_gh, timeout=15)
            except Exception as e:
                print(f"Failed to delete release {release_id}: {e}")

        print(f"Deleting temporary git tag {tag_name}...")
        try:
            requests.delete(f"https://api.github.com/repos/{repo}/git/refs/tags/{tag_name}", headers=headers_gh, timeout=15)
        except Exception as e:
            print(f"Failed to delete tag {tag_name}: {e}")


def run_minecraft_batch(schedule, clip_count=4, upload_yt3=True, upload_yt2=False, yt2_count=0):
    """
    Select, render, and distribute a Minecraft batch from Twitch clips.
    NudeNet screens each clip before rendering; rejected clips are logged and
    skipped so backup candidates can fill the batch. Channel #3 receives Clip 1
    public + Clips 2-4 scheduled (private/publishAt) at the 19:00 IST / 13:30 UTC
    evening peak slot, each with a final-3s 'SUBSCRIBE FOR MORE CLIPS' CTA badge.
    When upload_yt2 is set, reuse rendered clips for upcoming Channel #2 Morning
    IST slots (no re-rendering).
    """
    try:
        twitch_token = get_twitch_token()
    except Exception as e:
        print(f"Could not get Twitch token for Minecraft batch: {e}")
        return False

    clips = fetch_minecraft_twitch_clips(twitch_token, PROCESSED, needed_count=clip_count)
    if not clips:
        print("No unused Minecraft Twitch clips found. Skipping batch.")
        return False

    rendered = []
    temp_paths = []
    uploaded_any = False

    try:
        for i, clip in enumerate(clips):
            if len(rendered) >= clip_count:
                break
            clip_id = clip["id"]
            raw_path = Path(f"mc_{clip_id}_raw.mp4")
            ass_path = Path(f"mc_{clip_id}.ass")
            out_path = Path(f"mc_{clip_id}_short.mp4")
            sfx_out_path = Path(f"mc_{clip_id}_sfx.mp4")
            temp_paths.extend([raw_path, ass_path, sfx_out_path])

            try:
                print(f"Downloading Minecraft Twitch clip {i + 1}/{len(clips)}: {clip_id}")
                subprocess.run(
                    ["yt-dlp", "-f", "b[ext=mp4]/mp4", "-o", str(raw_path), clip["url"]],
                    check=True,
                )
                if contains_nsfw(raw_path):
                    print(
                        f"Minecraft clip {clip_id} rejected by NudeNet "
                        "(NSFW/suggestive). Logging and trying next candidate."
                    )
                    mark_processed(clip_id)
                    try:
                        if raw_path.exists():
                            raw_path.unlink()
                    except Exception:
                        pass
                    continue
                dur = get_video_duration(raw_path)

                words, _info, transcript = transcribe_and_verify(raw_path)
                if words is None:
                    words = []
                    transcript = clip.get("title", "")

                remapped_words = [
                    {"word": w.word, "start": max(0.0, w.start), "end": min(w.end, dur)}
                    for w in words if w.start < dur
                ]
                cam_box = detect_facecam_safe(raw_path)
                creator = (
                    clip.get("creator")
                    or clip.get("broadcaster_name")
                    or clip.get("creator_name")
                    or "Minecraft"
                )
                metadata = generate_minecraft_metadata(
                    creator,
                    clip.get("title") or "",
                    transcript,
                )
                write_ass_subtitles(
                    remapped_words, ass_path, dur, metadata["hook_title"],
                    has_webcam=bool(cam_box),
                )
                render_split_vertical(
                    raw_path, ass_path, out_path,
                    [{"start": 0.0, "end": dur}], cam_box,
                )

                upload_path = out_path
                sfx_files = get_available_sfx()
                if sfx_files and remapped_words:
                    try:
                        sfx_segments = build_sfx_transcript_segments(remapped_words)
                        sfx_cues = select_funny_sfx_cues(sfx_segments, dur, sfx_files)
                        if sfx_cues and apply_sfx_cues_to_video(out_path, sfx_cues, sfx_out_path):
                            upload_path = sfx_out_path
                            try:
                                if out_path.exists():
                                    out_path.unlink()
                            except Exception:
                                pass
                    except Exception as sfx_err:
                        print(f"Minecraft clip {clip_id} SFX mixing failed ({sfx_err}); using clean render.")
                        upload_path = out_path
                        try:
                            if sfx_out_path.exists():
                                sfx_out_path.unlink()
                        except Exception:
                            pass

                rendered.append({
                    "path": upload_path,
                    "title": metadata["yt_title"],
                    "description": metadata["description"],
                    "clip_id": clip_id,
                    "duration": dur,
                })
                mark_processed(clip_id)
                print(f"Rendered Minecraft clip {i + 1}: {out_path}")
            except Exception as e:
                print(f"Minecraft clip {clip_id} failed: {e}")
                continue

        if not rendered:
            print("No Minecraft clips rendered successfully.")
            return False

        yt3_token = os.getenv("YT_REFRESH_TOKEN_3", "").strip()

        if upload_yt3 and yt3_token:
            def _yt3_cta_upload_path(item):
                """Add the final-3s subscribe CTA badge for Channel #3 uploads."""
                cta_path = Path(f"mc_{item['clip_id']}_cta.mp4")
                temp_paths.append(cta_path)
                try:
                    return apply_end_cta_overlay(
                        item["path"], cta_path, item.get("duration")
                    )
                except Exception as cta_err:
                    print(
                        f"yt3 CTA overlay failed for {item['clip_id']} ({cta_err}); "
                        "using clean video."
                    )
                    return Path(item["path"])

            # Clip 1: publish immediately with end-card subscribe CTA.
            yt3_clip0_path = _yt3_cta_upload_path(rendered[0])
            try:
                video_id = upload_youtube(
                    yt3_clip0_path,
                    rendered[0]["title"],
                    refresh_token=yt3_token,
                    channel_label="Channel #3",
                    privacy_status="public",
                    description=rendered[0]["description"],
                )
                uploaded_any = True
                print(f"Channel #3 immediate upload: {video_id}")
            except Exception as e:
                print(f"Channel #3 immediate upload failed: {e}")

            # Clips 2-4: schedule at the next 19:00 IST (13:30 UTC) evening peak slots.
            scheduled_clips = rendered[1:4]
            if scheduled_clips:
                slots = next_ist_slots(len(scheduled_clips))
                last_scheduled = None
                for clip, slot in zip(scheduled_clips, slots):
                    publish_at = to_utc_iso(slot)
                    cta_clip_path = _yt3_cta_upload_path(clip)
                    try:
                        video_id = upload_youtube(
                            cta_clip_path,
                            clip["title"],
                            refresh_token=yt3_token,
                            channel_label="Channel #3",
                            privacy_status="private",
                            publish_at=publish_at,
                            description=clip["description"],
                        )
                        uploaded_any = True
                        last_scheduled = publish_at
                        print(
                            f"Channel #3 scheduled upload: {video_id} at {publish_at} "
                            "(19:00 IST evening peak)"
                        )
                    except Exception as e:
                        print(f"Channel #3 scheduled upload failed for {publish_at}: {e}")
                if last_scheduled:
                    schedule["yt3_last_scheduled_utc"] = last_scheduled
                    save_mc_schedule(schedule)
                    print(f"Channel #3 queue set through {last_scheduled}")

            # Reuse rendered clips for Channel #2 Morning IST slots.
            if upload_yt2 and os.getenv("YT_REFRESH_TOKEN_2"):
                now_ist = ist_now()
                today_ist = now_ist.strftime("%Y-%m-%d")
                dates = [
                    d for d in schedule.get("yt2_morning_scheduled_dates", [])
                    if d >= today_ist
                ]

                if now_ist.hour < 12:
                    if yt2_count == 0:
                        try:
                            upload_youtube(
                                rendered[0]["path"],
                                rendered[0]["title"],
                                refresh_token=os.getenv("YT_REFRESH_TOKEN_2"),
                                channel_label="Channel #2",
                                privacy_status="public",
                                description=rendered[0]["description"],
                            )
                            increment_daily_count("yt2")
                            uploaded_any = True
                            if today_ist not in dates:
                                dates.append(today_ist)
                            print("Channel #2 Morning Minecraft upload complete (Clip 1).")
                        except Exception as e:
                            print(f"Channel #2 Morning upload failed: {e}")

                    if len(rendered) >= 3:
                        slot = next_morning_ist_slot(1)
                        slot_date = slot.strftime("%Y-%m-%d")
                        try:
                            upload_youtube(
                                rendered[2]["path"],
                                rendered[2]["title"],
                                refresh_token=os.getenv("YT_REFRESH_TOKEN_2"),
                                channel_label="Channel #2",
                                privacy_status="private",
                                publish_at=to_utc_iso(slot),
                                description=rendered[2]["description"],
                            )
                            uploaded_any = True
                            if slot_date not in dates:
                                dates.append(slot_date)
                            print(f"Channel #2 scheduled Clip 3 for {slot_date} 09:00 IST.")
                        except Exception as e:
                            print(f"Channel #2 scheduled upload failed: {e}")

                elif now_ist.hour >= 18 and len(rendered) >= 4:
                    for clip_index, day_offset in ((1, 1), (3, 2)):
                        slot = next_morning_ist_slot(day_offset)
                        slot_date = slot.strftime("%Y-%m-%d")
                        try:
                            upload_youtube(
                                rendered[clip_index]["path"],
                                rendered[clip_index]["title"],
                                refresh_token=os.getenv("YT_REFRESH_TOKEN_2"),
                                channel_label="Channel #2",
                                privacy_status="private",
                                publish_at=to_utc_iso(slot),
                                description=rendered[clip_index]["description"],
                            )
                            uploaded_any = True
                            if slot_date not in dates:
                                dates.append(slot_date)
                            print(f"Channel #2 scheduled Clip {clip_index + 1} for {slot_date} 09:00 IST.")
                        except Exception as e:
                            print(f"Channel #2 scheduled upload failed for {slot_date}: {e}")

                schedule["yt2_morning_scheduled_dates"] = sorted(set(dates))
                save_mc_schedule(schedule)

        elif upload_yt2 and os.getenv("YT_REFRESH_TOKEN_2"):
            # Single immediate Channel #2 Minecraft upload (manual test / no Channel #3).
            try:
                upload_youtube(
                    rendered[0]["path"],
                    rendered[0]["title"],
                    refresh_token=os.getenv("YT_REFRESH_TOKEN_2"),
                    channel_label="Channel #2",
                    privacy_status="public",
                    description=rendered[0]["description"],
                )
                increment_daily_count("yt2")
                uploaded_any = True
                print("Channel #2 Minecraft upload complete (Clip 1).")
            except Exception as e:
                print(f"Channel #2 Minecraft upload failed: {e}")

        return uploaded_any

    finally:
        for path in temp_paths + [item["path"] for item in rendered]:
            try:
                if Path(path).exists():
                    Path(path).unlink()
            except Exception:
                pass


def process_and_upload_candidate(clip, can_upload_yt, can_upload_yt2, can_upload_ig):
    clip_id = clip["id"]
    title = clip.get("title", "")
    broadcaster = clip.get("broadcaster_name", "")
    print(f"\nEvaluating candidate clip ({clip.get('view_count', 0)} views): {clip_id} - '{title}' by {broadcaster}")

    raw_mp4 = Path(f"{clip_id}_raw.mp4")
    ass_path = Path(f"{clip_id}.ass")
    out_mp4 = Path(f"{clip_id}_short.mp4")
    sfx_mp4 = Path(f"{clip_id}_sfx.mp4")
    yt2_sfx_mp4 = Path(f"{clip_id}_yt2_sfx.mp4")
    ig_reel_path = Path(f"{clip_id}_ig_reel.mp4")

    attempted_upload = False

    try:
        subprocess.run(["yt-dlp", "-f", "b[ext=mp4]/mp4", "-o", str(raw_mp4), clip["url"]], check=True)

        # 1. Strict Nudity & Adult-Content Guard
        if contains_nsfw(raw_mp4):
            print(f"WARNING: Clip {clip_id} flagged for NSFW/nudity content! Skipping.")
            mark_processed(clip_id)
            return False, False

        # 2. Audio transcription & English check
        words, info, transcript = transcribe_and_verify(raw_mp4)
        if words is None:
            print(f"Clip {clip_id} audio was not verified English. Skipping.")
            mark_processed(clip_id)
            return False, False

        # 3. Safe streamer webcam detection (None -> clean full-frame fallback)
        cam_box = detect_facecam_safe(raw_mp4)

        # 4. Jump-cut silence removal & timeline remapping
        orig_dur = get_video_duration(raw_mp4)
        timeline_segments, remapped_words, total_dur = build_jumpcut_timeline(words, orig_dur)

        # 5. Gemini AI Metadata Generation (hook_title, yt_title, ig_caption)
        metadata = generate_ai_metadata(broadcaster, title, transcript)
        hook_title = metadata["hook_title"]
        yt_title = metadata["yt_title"]
        ig_caption = metadata["ig_caption"]

        # 6. Build hook banner text and write ASS subtitles (Hook style at y=680, Default style at MarginV=420)
        write_ass_subtitles(remapped_words, ass_path, total_dur, hook_title, has_webcam=bool(cam_box))

        # 7. Render stacked split-screen vertical video (top 1080x680 webcam, bottom 1080x1240 gameplay)
        render_split_vertical(raw_mp4, ass_path, out_mp4, timeline_segments, cam_box)

        # 7b. Mix AI-timed local funny SFX into YouTube Shorts audio (video stream copied)
        yt_upload_path = out_mp4
        sfx_files = get_available_sfx()
        if sfx_files and remapped_words:
            try:
                sfx_segments = build_sfx_transcript_segments(remapped_words)
                sfx_cues = select_funny_sfx_cues(sfx_segments, total_dur, sfx_files)
                if sfx_cues and apply_sfx_cues_to_video(out_mp4, sfx_cues, sfx_mp4):
                    yt_upload_path = sfx_mp4
            except Exception as sfx_err:
                print(f"Clip {clip_id} SFX mixing failed ({sfx_err}); using clean render.")
                yt_upload_path = out_mp4
                try:
                    if sfx_mp4.exists():
                        sfx_mp4.unlink()
                except Exception:
                    pass

        # Clip has passed checks, rendered successfully, and is ready for upload attempt
        attempted_upload = True
        any_upload_succeeded = False

        # 8. Upload to YouTube Channel #1 (if within daily limit)
        if can_upload_yt:
            try:
                print("Uploading to YouTube Shorts (Primary channel)...")
                upload_youtube(yt_upload_path, yt_title, channel_label="Primary")
                increment_daily_count("yt")
                any_upload_succeeded = True
            except Exception as e:
                print(f"YouTube upload failed: {e}")
        else:
            print("YouTube daily limit reached for today. Skipping YouTube upload.")

        # 9. Upload the exact same rendered Short to YouTube Channel #2 (Morning/Noon/Night IST runs)
        if can_upload_yt2:
            yt2_upload_path = yt_upload_path
            if yt2_upload_path == out_mp4:
                # Shared SFX mix was unavailable; try a dedicated SFX mix for
                # Channel #2 right before upload, falling back to clean render.
                sfx2_files = get_available_sfx()
                if sfx2_files and remapped_words:
                    try:
                        sfx2_segments = build_sfx_transcript_segments(remapped_words)
                        sfx2_cues = select_funny_sfx_cues(sfx2_segments, total_dur, sfx2_files)
                        if sfx2_cues and apply_sfx_cues_to_video(out_mp4, sfx2_cues, yt2_sfx_mp4):
                            yt2_upload_path = yt2_sfx_mp4
                        else:
                            print(f"Clip {clip_id} has no Channel #2 SFX cues; using clean render.")
                    except Exception as sfx2_err:
                        print(
                            f"Clip {clip_id} Channel #2 SFX mixing failed ({sfx2_err}); "
                            "using clean render."
                        )
                        yt2_upload_path = out_mp4
                        try:
                            if yt2_sfx_mp4.exists():
                                yt2_sfx_mp4.unlink()
                        except Exception:
                            pass
                else:
                    print(f"Clip {clip_id} has no SFX files/cues for Channel #2; using clean render.")
            try:
                print("Uploading to YouTube Shorts (Channel #2)...")
                upload_youtube(
                    yt2_upload_path,
                    yt_title,
                    refresh_token=os.getenv("YT_REFRESH_TOKEN_2"),
                    channel_label="Channel #2",
                )
                increment_daily_count("yt2")
                any_upload_succeeded = True
            except Exception as e:
                print(f"YouTube Channel #2 upload failed: {e}")
        else:
            print("YouTube Channel #2 not eligible (token missing, daily cap reached, or outside IST window). Skipping.")

        # 10. Build a narrated blurred intro and upload to Instagram Reels
        has_ig_creds = bool(
            os.environ.get("IG_USER_ID", "").strip()
            and os.environ.get("IG_ACCESS_TOKEN", "").strip()
        )
        if can_upload_ig and has_ig_creds:
            try:
                print("Generating narrated blurred intro for Instagram Reels...")
                narration = generate_ig_intro_narration(transcript, title, broadcaster)
                ig_video_path = out_mp4
                try:
                    render_instagram_reel_with_intro(
                        raw_mp4, hook_title, narration, out_mp4, ig_reel_path
                    )
                    ig_video_path = ig_reel_path
                except Exception as intro_err:
                    print(
                        f"Instagram narrated intro failed ({intro_err}); "
                        "falling back to the plain vertical Reel."
                    )
                print("Uploading to Instagram Reels...")
                if upload_instagram_reel(ig_video_path, ig_caption, clip_id):
                    increment_daily_count("ig")
                    any_upload_succeeded = True
            except Exception as e:
                print(f"Instagram upload failed: {e}")
        elif not has_ig_creds:
            print("Instagram credentials not set. Skipping Instagram upload.")
        else:
            print("Instagram daily limit reached for today. Skipping Instagram upload.")

        mark_processed(clip_id)
        return any_upload_succeeded, attempted_upload

    except Exception as e:
        print(f"Error processing clip {clip_id}: {e}")
        mark_processed(clip_id)
        return False, attempted_upload

    finally:
        for p in (raw_mp4, ass_path, out_mp4, sfx_mp4, yt2_sfx_mp4, ig_reel_path):
            if p.exists():
                p.unlink()


def run_gta_pipeline(can_upload_yt, can_upload_yt2, can_upload_ig):
    token = get_twitch_token()
    game_id = get_gta6_game_id(token)
    if not game_id:
        print("Grand Theft Auto VI category not found on Twitch.")
        return False

    uploaded = False
    upload_attempts = 0

    # Stage 1: Prioritize top streamers first
    print("\n=== Stage 1: Checking Priority Streamers for GTA VI Clips ===")
    try:
        broadcaster_ids = get_broadcaster_ids(token, PRIORITY_STREAMERS)
        print(f"Found {len(broadcaster_ids)} broadcaster IDs for priority streamers.")
    except Exception as e:
        print(f"Failed to fetch priority broadcaster IDs: {e}")
        broadcaster_ids = []

    if broadcaster_ids:
        for p_hours in [24, 48]:
            print(f"\n--- Checking Priority Streamers in the last {p_hours} hours ---")
            priority_clips = []
            for b_id in broadcaster_ids:
                try:
                    b_clips = fetch_clips_for_broadcaster(token, b_id, p_hours)
                    for c in b_clips:
                        if (
                            c.get("game_id") == game_id
                            and c.get("id") not in PROCESSED
                            and (10 <= c.get("duration", 0) <= 60)
                            and c.get("language") == "en"
                        ):
                            priority_clips.append(c)
                except Exception as e:
                    print(f"Error fetching clips for broadcaster {b_id}: {e}")

            # Sort priority clips by view_count descending
            priority_clips.sort(key=lambda c: c.get("view_count", 0), reverse=True)

            for clip in priority_clips:
                clip_id = clip["id"]
                if clip_id in PROCESSED:
                    continue

                title = clip.get("title", "")
                if not is_ascii_english_title(title):
                    print(f"Skipping priority clip {clip_id}: title failed ASCII English check ('{title}').")
                    mark_processed(clip_id)
                    continue

                if has_blocked_keywords(title):
                    print(f"Skipping priority clip {clip_id}: title contains blocked adult keyword ('{title}').")
                    mark_processed(clip_id)
                    continue

                success, attempted = process_and_upload_candidate(clip, can_upload_yt, can_upload_yt2, can_upload_ig)
                if attempted:
                    upload_attempts += 1

                if success:
                    uploaded = True
                    print(f"Successfully processed and published priority streamer clip {clip_id} from {p_hours}h window!")
                    break

                if upload_attempts >= MAX_UPLOAD_ATTEMPTS_PER_RUN:
                    print("Reached max upload attempts for this run. Exiting cleanly.")
                    return uploaded

            if uploaded:
                break

    # Stage 2: General viral GTA VI clips fallback across progressive time windows
    if not uploaded:
        print("\n=== Stage 2: Falling back to General Viral GTA VI Clips ===")
        for hours in FALLBACK_HOURS:
            print(f"\n--- Searching Twitch clips in the last {hours} hours window ---")
            clips = fetch_clips_for_window(token, game_id, hours)

            for clip in clips:
                clip_id = clip["id"]
                if clip_id in PROCESSED:
                    continue

                title = clip.get("title", "")
                # Strict English check on metadata & title
                if clip.get("language") != "en":
                    print(f"Skipping clip {clip_id}: language is '{clip.get('language')}', not 'en'.")
                    mark_processed(clip_id)
                    continue

                if not is_ascii_english_title(title):
                    print(f"Skipping clip {clip_id}: title failed ASCII English check ('{title}').")
                    mark_processed(clip_id)
                    continue

                # Nudity & adult-content keyword blocklist
                if has_blocked_keywords(title):
                    print(f"Skipping clip {clip_id}: title contains blocked adult keyword ('{title}').")
                    mark_processed(clip_id)
                    continue

                duration = clip.get("duration", 0)
                if not (10 <= duration <= 60):
                    print(f"Skipping clip {clip_id}: duration {duration}s not between 10-60s.")
                    mark_processed(clip_id)
                    continue

                # Process candidate and upload to eligible platforms
                success, attempted = process_and_upload_candidate(clip, can_upload_yt, can_upload_yt2, can_upload_ig)
                if attempted:
                    upload_attempts += 1

                if success:
                    uploaded = True
                    print(f"Successfully processed and published clip {clip_id} from {hours}h window!")
                    break

                if upload_attempts >= MAX_UPLOAD_ATTEMPTS_PER_RUN:
                    print("Reached max upload attempts for this run. Exiting cleanly.")
                    return uploaded

            if uploaded:
                break

            print(f"No clean, valid clips found in {hours}h window. Expanding search window...")

    if not uploaded:
        print("No valid GTA VI clips found across all progressive fallback windows.")
    return uploaded


def _get_broadcaster_pairs(token, usernames):
    """Resolve Twitch logins to (display_name, broadcaster_id) pairs, preserving order."""
    if not usernames:
        return []
    headers = {
        "Client-ID": os.environ["TWITCH_CLIENT_ID"],
        "Authorization": f"Bearer {token}",
    }
    resp = requests.get(
        "https://api.twitch.tv/helix/users",
        headers=headers,
        params=[("login", login) for login in usernames],
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json().get("data", [])
    by_login = {str(u.get("login", "")).lower(): u for u in data}
    pairs = []
    for login in usernames:
        user = by_login.get(login.lower())
        if user and user.get("id"):
            pairs.append((user.get("display_name") or login, user["id"]))
    return pairs


def _pick_top3_window(words, duration):
    """
    Pick a ~16.1s source window (≈14s after the 1.15x speed-up) with the most speech.
    Returns (start, source_length). Clips shorter than the target use the whole clip.
    """
    target_source = TOP3_TARGET_OUTPUT_SEGMENT * TOP3_SEGMENT_SPEED
    if duration <= target_source:
        return 0.0, duration

    source_len = min(duration, target_source)
    best_start = 0.0
    best_score = -1
    step = 0.25
    t = 0.0
    while t + source_len <= duration + 1e-6:
        score = sum(
            1 for w in words
            if getattr(w, "start", 0.0) >= t
            and getattr(w, "end", 0.0) <= t + source_len
        )
        if score > best_score:
            best_score = score
            best_start = t
        t += step
    return best_start, source_len


def _fallback_top3_name(title):
    clean = re.sub(r"[^A-Za-z0-9 ]", " ", title or "")
    stop = {
        "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for",
        "with", "this", "that", "is", "was", "he", "she", "they", "it", "his",
        "her", "my", "your", "at", "by", "from", "so", "just",
    }
    words = [w for w in clean.split() if w.lower() not in stop]
    if not words:
        words = clean.split() or ["BIG", "MOMENT"]
    if len(words) < 2:
        words.append("MOMENT")
    return " ".join(words[:4]).upper()


def _clean_top3_name(name, fallback):
    clean = re.sub(r"[^A-Za-z0-9 ]", " ", str(name or "")).upper()
    words = clean.split()
    if len(words) < 2:
        return fallback
    return " ".join(words[:4])


def generate_top3_metadata(streamer_name, play_items):
    """
    Generate a 1-sentence countdown intro plus 2-4 word names for the #3/#2/#1 clips.
    play_items must be in playback order: [#3, #2, #1].
    """
    fallback_names = {
        item["rank"]: _fallback_top3_name(item["clip"].get("title", ""))
        for item in play_items
    }
    fallback_intro = (
        f"Three moments from {streamer_name} that prove why the internet "
        "cannot stop watching."
    )
    result = {
        "intro_line": fallback_intro,
        "names": dict(fallback_names),
    }

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key or not genai:
        return result

    clip_blocks = []
    for item in play_items:
        rank = item["rank"]
        clip = item["clip"]
        transcript = (item.get("transcript") or "").strip()
        if len(transcript) > 700:
            transcript = transcript[:700]
        clip_blocks.append(
            f"#{rank} title: {clip.get('title', '')}\n"
            f"#{rank} transcript: {transcript}\n"
        )

    prompt = (
        "You are a viral short-form editor building an Instagram Reel countdown of a "
        "streamer's top 3 moments.\n\n"
        f"Streamer: {streamer_name}\n\n"
        "The clips will play in this order: #3, then #2, then #1.\n\n"
        + "\n".join(clip_blocks)
        + "\nReturn a strictly valid JSON object with EXACTLY these four fields:\n"
        "1. 'intro_line': one punchy spoken sentence (8-14 words) that sets up the "
        "countdown and the streamer.\n"
        "2. 'clip_3_name': a 2-4 word title for the #3 clip.\n"
        "3. 'clip_2_name': a 2-4 word title for the #2 clip.\n"
        "4. 'clip_1_name': a 2-4 word title for the #1 clip.\n"
        "Use uppercase-friendly short phrases, no hashtags, no emojis, no quotes. "
        "Return ONLY the raw JSON object."
    )

    for model_name in ["gemini-2.5-flash", "gemini-3.8-flash"]:
        try:
            client = genai.Client(api_key=gemini_key, http_options={"api_version": "v1beta"})
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            data = json.loads(response.text.strip())

            intro_line = re.sub(r"\s+", " ", (data.get("intro_line") or "").strip())
            if not intro_line or not (5 <= len(intro_line.split()) <= 18):
                intro_line = fallback_intro
            names = {
                3: _clean_top3_name(data.get("clip_3_name"), fallback_names[3]),
                2: _clean_top3_name(data.get("clip_2_name"), fallback_names[2]),
                1: _clean_top3_name(data.get("clip_1_name"), fallback_names[1]),
            }
            print(f"Gemini AI ({model_name}) Top-3 intro: {intro_line}")
            print(f"Gemini AI ({model_name}) Top-3 names: {names}")
            return {"intro_line": intro_line, "names": names}
        except Exception as e:
            print(f"Gemini {model_name} Top-3 metadata failed: {type(e).__name__}: {e}")
            continue

    print("All Gemini models failed for Top-3 metadata. Using fallback names.")
    return result


def find_top3_streamer_clips(token, game_id):
    """
    Find one streamer with at least 3 unused, NudeNet-clean clips of 12s+.
    Searches PRIORITY_STREAMERS first, then the most-viewed recent GTA VI
    broadcasters. Returns (streamer_display_name, clip_items) with downloaded
    local paths, or (None, []).
    """
    try:
        candidate_pairs = _get_broadcaster_pairs(token, PRIORITY_STREAMERS)
    except Exception as e:
        print(f"Top-3 priority streamer lookup failed: {e}")
        candidate_pairs = []
    seen_broadcaster_ids = {bid for _, bid in candidate_pairs}

    try:
        recent = fetch_clips_for_window(token, game_id, 168)
    except Exception as e:
        print(f"Top-3 recent GTA clip fetch failed: {e}")
        recent = []

    best_views = {}
    display_names = {}
    for clip in recent:
        bid = str(clip.get("broadcaster_id") or "")
        if not bid:
            continue
        best_views[bid] = max(best_views.get(bid, 0), clip.get("view_count") or 0)
        display_names[bid] = clip.get("broadcaster_name") or bid

    ranked_broadcasters = sorted(best_views.items(), key=lambda kv: kv[1], reverse=True)
    for bid, _views in ranked_broadcasters:
        if bid in seen_broadcaster_ids:
            continue
        seen_broadcaster_ids.add(bid)
        candidate_pairs.append((display_names.get(bid, bid), bid))
        if len(candidate_pairs) >= len(PRIORITY_STREAMERS) + 10:
            break

    for display_name, broadcaster_id in candidate_pairs:
        print(f"\nTop-3 candidate streamer: {display_name}")
        collected = {}
        for hours in (168, 720):
            try:
                raw_clips = fetch_clips_for_broadcaster(token, broadcaster_id, hours)
            except Exception as e:
                print(f"Top-3 clip fetch failed for {display_name} ({hours}h): {e}")
                continue
            for clip in raw_clips:
                clip_id = clip.get("id")
                if not clip_id or clip_id in PROCESSED or clip_id in collected:
                    continue
                if str(clip.get("language", "")).lower() != "en":
                    continue
                try:
                    duration = float(clip.get("duration") or 0)
                except (TypeError, ValueError):
                    continue
                if duration < TOP3_MIN_CLIP_DURATION:
                    continue
                title = clip.get("title", "")
                if not is_ascii_english_title(title):
                    continue
                if has_blocked_keywords(title):
                    continue
                collected[clip_id] = clip
            if len(collected) >= 3:
                break

        clips = sorted(
            collected.values(), key=lambda c: c.get("view_count") or 0, reverse=True
        )
        if len(clips) < 3:
            print(f"Only {len(clips)} usable clip(s) for {display_name}.")
            continue

        clean_items = []
        downloaded = []
        for clip in clips[:TOP3_MAX_CANDIDATE_CLIPS]:
            clip_id = clip["id"]
            raw_path = Path(f"top3_{clip_id}_raw.mp4")
            try:
                subprocess.run(
                    ["yt-dlp", "-f", "b[ext=mp4]/mp4", "-o", str(raw_path), clip["url"]],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except Exception as e:
                print(f"Top-3 download failed for {clip_id}: {e}")
                continue
            downloaded.append(raw_path)

            try:
                if contains_nsfw(raw_path):
                    print(f"Top-3 clip {clip_id} rejected by NudeNet. Marking processed.")
                    mark_processed(clip_id)
                    try:
                        raw_path.unlink()
                    except Exception:
                        pass
                    continue

                duration = get_video_duration(raw_path)
                words, _info, transcript = transcribe_and_verify(raw_path)
            except Exception as e:
                print(f"Top-3 screening failed for {clip_id}: {e}")
                try:
                    raw_path.unlink()
                except Exception:
                    pass
                continue

            if words is None:
                print(
                    f"Top-3 clip {clip_id} audio was not verified English; "
                    "using title context and a default trim window."
                )
                words = []
                transcript = clip.get("title", "")

            clean_items.append({
                "clip": clip,
                "path": raw_path,
                "duration": duration,
                "words": words,
                "transcript": transcript,
            })
            if len(clean_items) >= 3:
                break

        if len(clean_items) >= 3:
            used_paths = {item["path"] for item in clean_items}
            for path in downloaded:
                if path not in used_paths:
                    try:
                        path.unlink()
                    except Exception:
                        pass
            print(f"Top-3 streamer selected: {display_name}")
            return display_name, clean_items

        for item in clean_items:
            try:
                item["path"].unlink()
            except Exception:
                pass
        for path in downloaded:
            try:
                path.unlink()
            except Exception:
                pass

    return None, []


def render_top3_countdown(streamer_name, play_items, intro_line, out_path):
    """
    Render the 1080x1920 Noon countdown Reel:
    ~3.5s blurred narrated intro + #3 -> #2 -> #1 segments at 1.15x,
    each with a persistent '#N • CLIP NAME' pill and a TTS callout.
    Each segment preserves the streamer facecam using the same split-screen
    layout as the Shorts/Reels renderer: facecam on top + gameplay on bottom
    when detected, or full 16:9 gameplay over a blurred 9:16 background.
    """
    if edge_tts is None or Image is None:
        raise RuntimeError("edge-tts and Pillow are required for the Top-3 countdown.")

    temp_dir = tempfile.mkdtemp(prefix="top3_render_")
    try:
        intro_path = os.path.join(temp_dir, "intro.mp4")
        banner = f"TOP 3 {streamer_name.upper()} MOMENTS"
        build_blurred_narrated_intro(
            play_items[2]["path"], banner, intro_line, intro_path
        )

        callouts = {3: "Number three.", 2: "Number two.", 1: "And number one."}
        segment_paths = []
        for item in play_items:
            rank = item["rank"]
            segment_path = os.path.join(temp_dir, f"segment_{rank}.mp4")
            callout_mp3 = os.path.join(temp_dir, f"callout_{rank}.mp3")
            pill_png = os.path.join(temp_dir, f"pill_{rank}.png")

            # Detect the facecam on the untrimmed raw clip before speeding it up.
            cam_box = detect_facecam_safe(item["path"])

            generate_tts_audio(callouts[rank], callout_mp3)
            start, source_len = _pick_top3_window(
                item.get("words") or [], item["duration"]
            )
            output_dur = source_len / TOP3_SEGMENT_SPEED
            _create_pill_overlay(f"#{rank} • {item['name']}", pill_png)

            if cam_box:
                cx, cy, cw, ch = cam_box
                # Facecam split-screen: top 1080x680 facecam, bottom 1080x1240 gameplay.
                # Keep the pill just above the seam so it never covers the face.
                layout_filter = (
                    f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale=1080:680,"
                    "setsar=1,format=yuv420p[top];"
                    "[0:v]scale=1080:1240:force_original_aspect_ratio=increase,"
                    "crop=1080:1240,setsar=1,format=yuv420p[bottom];"
                    "[top][bottom]vstack=inputs=2,"
                    f"setpts=PTS/{TOP3_SEGMENT_SPEED},fps=30[sv];"
                    "[sv][1:v]overlay=(W-w)/2:680-h-24[v];"
                )
                print(
                    f"Top-3 segment #{rank}: facecam split layout "
                    f"(box={cam_box}, pill above seam)"
                )
            else:
                # Faceless fallback: full 16:9 gameplay over a blurred 9:16 background.
                layout_filter = (
                    "[0:v]split=2[bg][fg];"
                    "[bg]scale=1080:1920:force_original_aspect_ratio=increase,"
                    "crop=1080:1920,boxblur=24:2,setsar=1[bgblur];"
                    "[fg]scale=1080:-2,setsar=1[fgscaled];"
                    "[bgblur][fgscaled]overlay=(W-w)/2:(H-h)/2,"
                    f"setpts=PTS/{TOP3_SEGMENT_SPEED},fps=30[sv];"
                    "[sv][1:v]overlay=(W-w)/2:110[v];"
                )
                print(
                    f"Top-3 segment #{rank}: full-frame blurred layout "
                    "(no confident facecam)"
                )

            filtergraph = (
                layout_filter
                + f"[0:a]atempo={TOP3_SEGMENT_SPEED},aresample=44100,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo,volume=0.22[duck];"
                "[2:a]aresample=44100,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                "adelay=120|120,volume=1.8[call];"
                "[duck][call]amix=inputs=2:duration=first:dropout_transition=0,"
                f"apad=whole_dur={output_dur:.3f}[a]"
            )
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{start:.3f}", "-t", f"{source_len:.3f}",
                "-i", str(item["path"]),
                "-loop", "1", "-i", pill_png,
                "-i", callout_mp3,
                "-filter_complex", filtergraph,
                "-map", "[v]", "-map", "[a]",
                "-t", f"{output_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                segment_path,
            ]
            subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
            )
            print(
                f"Rendered Top-3 segment #{rank} ({output_dur:.2f}s) "
                f"from {start:.2f}s"
            )
            segment_paths.append(segment_path)

        concat_inputs = ["-i", intro_path]
        for path in segment_paths:
            concat_inputs += ["-i", path]

        filter_parts = []
        for i in range(4):
            filter_parts.append(f"[{i}:v]fps=30,format=yuv420p,setsar=1[v{i}];")
            filter_parts.append(
                f"[{i}:a]aresample=44100,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo[a%d];" % i
            )
        filter_parts.append(
            "".join(f"[v{i}][a{i}]" for i in range(4))
            + "concat=n=4:v=1:a=1[v][a]"
        )

        cmd = (
            ["ffmpeg", "-y"] + concat_inputs
            + [
                "-filter_complex", "".join(filter_parts),
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                "-movflags", "+faststart",
                str(out_path),
            ]
        )
        subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        total_dur = get_video_duration(out_path)
        print(f"Rendered Top-3 countdown Reel ({total_dur:.2f}s): {out_path}")
        return True
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def run_noon_top3_pipeline():
    """Discover, render, and publish the Noon Top-3 streamer countdown Reel."""
    if not os.environ.get("IG_USER_ID", "").strip() or not os.environ.get(
        "IG_ACCESS_TOKEN", ""
    ).strip():
        print("Instagram credentials not set. Skipping Noon Top-3 Reel.")
        return False

    try:
        token = get_twitch_token()
        game_id = get_gta6_game_id(token)
    except Exception as e:
        print(f"Twitch setup failed for Noon Top-3 Reel: {e}")
        return False

    if not game_id:
        print("Grand Theft Auto VI category not found. Cannot build Top-3 Reel.")
        return False

    try:
        streamer_name, items = find_top3_streamer_clips(token, game_id)
    except Exception as e:
        print(f"Top-3 streamer discovery failed: {e}")
        return False
    if len(items) < 3:
        print("No streamer with 3 unused, NudeNet-clean clips was found.")
        return False

    out_path = Path(
        "top3_"
        + re.sub(r"[^A-Za-z0-9]", "", streamer_name)[:24]
        + "_reel.mp4"
    )
    try:
        items.sort(key=lambda it: it["clip"].get("view_count") or 0, reverse=True)
        # Playback order is #3 (third-highest), #2, then #1 (highest views).
        play_items = [items[2], items[1], items[0]]
        for idx, item in enumerate(play_items):
            item["rank"] = 3 - idx

        metadata = generate_top3_metadata(streamer_name, play_items)
        for item in play_items:
            item["name"] = metadata["names"][item["rank"]]

        render_top3_countdown(
            streamer_name, play_items, metadata["intro_line"], out_path
        )

        caption = (
            f"Top 3 {streamer_name} moments 🔥\n\n"
            f"#3 {play_items[0]['name']}\n"
            f"#2 {play_items[1]['name']}\n"
            f"#1 {play_items[2]['name']}\n\n"
            "Follow for daily streamer moments!\n"
            "#Gaming #Twitch #Reels #GTA6 #StreamerClips #GamingMoments"
        )
        tag_id = re.sub(r"[^A-Za-z0-9_-]", "", streamer_name)[:20] + "-top3"
        if not upload_instagram_reel(out_path, caption, tag_id):
            print("Instagram upload failed for the Noon Top-3 Reel.")
            return False

        increment_daily_count("ig")
        for item in play_items:
            mark_processed(item["clip"]["id"])
        print(
            "Published Noon Top-3 Reel for "
            f"{streamer_name}: {[item['clip']['id'] for item in play_items]}"
        )
        return True
    except Exception as e:
        print(f"Noon Top-3 Reel failed: {e}")
        return False
    finally:
        for item in items:
            try:
                Path(item["path"]).unlink()
            except Exception:
                pass
        try:
            if out_path.exists():
                out_path.unlink()
        except Exception:
            pass


def _build_gdrive_client():
    """Build a Google Drive v3 client from the shared Google OAuth credentials."""
    refresh_token = (
        os.environ.get("GDRIVE_REFRESH_TOKEN", "").strip()
        or os.environ.get("YT_REFRESH_TOKEN", "").strip()
    )
    if not refresh_token:
        print("GDRIVE_REFRESH_TOKEN / YT_REFRESH_TOKEN not set. Cannot access Google Drive.")
        return None

    client_id = os.environ.get("YT_CLIENT_ID", "").strip()
    client_secret = os.environ.get("YT_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        print("YT_CLIENT_ID / YT_CLIENT_SECRET not set. Cannot access Google Drive.")
        return None

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
    )
    return build("drive", "v3", credentials=creds)


def _list_queued_carousel_folders(drive):
    """Return unpublished IG_CAROUSEL_ folders ordered oldest first."""
    query = (
        "mimeType = 'application/vnd.google-apps.folder' "
        "and name contains 'IG_CAROUSEL_' "
        "and not name contains 'PUBLISHED_' "
        "and trashed = false"
    )
    response = drive.files().list(
        q=query,
        orderBy="createdTime asc",
        fields="files(id,name,createdTime)",
        pageSize=100,
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
    ).execute()
    return response.get("files", [])


def _list_drive_folder_files(drive, folder_id):
    """List every non-trashed item directly inside a Drive folder."""
    response = drive.files().list(
        q=f"'{folder_id}' in parents and trashed = false",
        fields="files(id,name,mimeType,createdTime)",
        pageSize=1000,
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
    ).execute()
    return response.get("files", [])


def _natural_sort_key(name):
    """Sort slide_1, slide_2, slide_10 in human order."""
    key = []
    for part in re.split(r"(\d+)", name or ""):
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part.lower()))
    return key


def _clean_carousel_caption(raw_text):
    """
    Keep only the clean hook/story/CTA/hashtags from a CAPTION Google Doc.
    Drops the 'READY-TO-POST CAPTION' marker line and everything from 'SOURCES' on.
    """
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    for index, line in enumerate(lines):
        if "READY-TO-POST CAPTION" in line.upper():
            lines = lines[index + 1:]
            break

    for index, line in enumerate(lines):
        if line.strip().upper().startswith("SOURCES"):
            lines = lines[:index]
            break

    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned[:2200]


def _export_carousel_caption(drive, doc_id):
    """Export a Google Doc as plain text and return the cleaned caption."""
    exported = drive.files().export_media(
        fileId=doc_id, mimeType="text/plain"
    ).execute()
    if isinstance(exported, bytes):
        text = exported.decode("utf-8", errors="replace")
    else:
        text = str(exported)
    return _clean_carousel_caption(text)


def _create_temp_github_release(tag_prefix, release_name):
    """Create a temporary public GitHub release used as an image CDN."""
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not github_token:
        print("GITHUB_TOKEN not provided. Cannot host carousel images.")
        return None

    repo = os.environ.get("GITHUB_REPOSITORY", "Anvillll/yt-shorts-pipeline")
    headers = {
        "Authorization": f"Bearer {github_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    tag_name = f"{tag_prefix}-{int(time.time())}"

    try:
        response = requests.post(
            f"https://api.github.com/repos/{repo}/releases",
            headers=headers,
            json={
                "tag_name": tag_name,
                "name": release_name,
                "body": "Temporary release for Instagram carousel hosting.",
                "draft": False,
                "prerelease": True,
            },
            timeout=20,
        )
        if response.status_code >= 400:
            print(
                f"GitHub release creation error HTTP "
                f"{response.status_code}: {response.text}"
            )
        response.raise_for_status()
        data = response.json()
        return {
            "repo": repo,
            "headers": headers,
            "github_token": github_token,
            "tag_name": tag_name,
            "release_id": data["id"],
            "upload_url": data["upload_url"].split("{")[0],
        }
    except Exception as e:
        print(f"Could not create temporary GitHub release: {e}")
        return None


def _upload_release_asset(release_info, file_path, asset_name, content_type):
    """Upload one file to a temporary GitHub release and return its download URL."""
    with open(file_path, "rb") as file_obj:
        response = requests.post(
            f"{release_info['upload_url']}?name={asset_name}",
            headers={
                "Authorization": f"Bearer {release_info['github_token']}",
                "Content-Type": content_type,
            },
            data=file_obj,
            timeout=120,
        )
    if response.status_code >= 400:
        print(
            f"GitHub asset upload error HTTP "
            f"{response.status_code}: {response.text}"
        )
    response.raise_for_status()
    return response.json().get("browser_download_url")


def _delete_temp_github_release(release_info):
    """Delete the temporary release and its git tag, ignoring cleanup errors."""
    if not release_info:
        return
    try:
        requests.delete(
            f"https://api.github.com/repos/{release_info['repo']}"
            f"/releases/{release_info['release_id']}",
            headers=release_info["headers"],
            timeout=15,
        )
    except Exception as e:
        print(f"Failed to delete temporary release: {e}")
    try:
        requests.delete(
            f"https://api.github.com/repos/{release_info['repo']}"
            f"/git/refs/tags/{release_info['tag_name']}",
            headers=release_info["headers"],
            timeout=15,
        )
    except Exception as e:
        print(f"Failed to delete temporary tag: {e}")


def _resolve_public_url(url):
    """Resolve the GitHub release redirect to the direct public CDN URL."""
    if not url:
        return url
    try:
        response = requests.head(url, allow_redirects=True, timeout=15)
        if response.status_code >= 400:
            print(
                f"Asset HEAD error HTTP "
                f"{response.status_code}: {response.text}"
            )
        return response.url or url
    except Exception as e:
        print(f"Could not resolve direct CDN URL ({e}); using release asset URL.")
        return url


def _publish_carousel_folder(drive, folder, ig_user_id, ig_access_token):
    """Publish one Drive IG_CAROUSEL_ folder as an Instagram carousel."""
    folder_id = folder["id"]
    folder_name = folder.get("name") or "IG_CAROUSEL_"
    temp_dir = Path(tempfile.mkdtemp(prefix="ig_carousel_"))
    release_info = None

    try:
        files = _list_drive_folder_files(drive, folder_id)

        caption_doc = next(
            (
                item for item in files
                if item.get("mimeType") == "application/vnd.google-apps.document"
                and "caption" in (item.get("name") or "").lower()
            ),
            None,
        )
        if not caption_doc:
            caption_doc = next(
                (
                    item for item in files
                    if item.get("mimeType") == "application/vnd.google-apps.document"
                ),
                None,
            )
        if not caption_doc:
            print(f"No CAPTION Google Doc found in Drive folder {folder_name}.")
            return False

        caption = _export_carousel_caption(drive, caption_doc["id"])
        if not caption:
            print(f"CAPTION Google Doc in {folder_name} is empty after cleaning.")
            return False

        image_files = [
            item for item in files
            if "image/" in (item.get("mimeType") or "")
        ]
        image_files.sort(key=lambda item: _natural_sort_key(item.get("name")))
        if len(image_files) < 2:
            print(
                f"Drive folder {folder_name} has {len(image_files)} image(s); "
                "Instagram carousels need at least 2."
            )
            return False

        slide_paths = []
        for index, image_file in enumerate(image_files, start=1):
            image_bytes = drive.files().get_media(
                fileId=image_file["id"]
            ).execute()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image = ImageOps.fit(image, (1080, 1350), method=Image.LANCZOS)
            slide_path = temp_dir / f"slide_{index}.jpg"
            image.save(slide_path, "JPEG", quality=95)
            slide_paths.append(slide_path)
            print(
                f"Prepared carousel slide {index}: "
                f"{image_file.get('name')} -> {slide_path.name}"
            )

        release_info = _create_temp_github_release(
            tag_prefix=f"temp-carousel-{folder_id}",
            release_name=f"Temp Carousel {folder_name}",
        )
        if not release_info:
            return False

        image_urls = []
        for index, slide_path in enumerate(slide_paths, start=1):
            asset_url = _upload_release_asset(
                release_info,
                slide_path,
                f"slide_{index}.jpg",
                "image/jpeg",
            )
            image_urls.append(_resolve_public_url(asset_url))
            print(f"Uploaded carousel slide {index} to temporary CDN.")

        # Give GitHub's asset CDN a moment before Meta fetches the images.
        time.sleep(2)

        container_url = (
            f"https://graph.facebook.com/v21.0/{ig_user_id}/media"
        )
        child_ids = []
        for index, image_url in enumerate(image_urls, start=1):
            response = requests.post(
                container_url,
                data={
                    "image_url": image_url,
                    "is_carousel_item": "true",
                    "access_token": ig_access_token,
                },
                timeout=30,
            )
            if response.status_code >= 400:
                print(
                    f"Instagram carousel item {index} error HTTP "
                    f"{response.status_code}: {response.text}"
                )
            response.raise_for_status()
            child_id = response.json().get("id")
            if not child_id:
                raise RuntimeError(
                    f"Instagram did not return a carousel item ID for slide {index}."
                )
            child_ids.append(child_id)
            print(f"Created Instagram carousel item {index}: {child_id}")

        print("Creating Instagram CAROUSEL container...")
        parent_response = requests.post(
            container_url,
            data={
                "media_type": "CAROUSEL",
                "children": ",".join(child_ids),
                "caption": caption,
                "access_token": ig_access_token,
            },
            timeout=30,
        )
        if parent_response.status_code >= 400:
            print(
                f"Instagram carousel container error HTTP "
                f"{parent_response.status_code}: {parent_response.text}"
            )
        parent_response.raise_for_status()
        creation_id = parent_response.json().get("id")
        print(f"Instagram carousel container created: {creation_id}")

        status_url = f"https://graph.facebook.com/v21.0/{creation_id}"
        poll_start = time.time()
        is_ready = False
        while time.time() - poll_start < 90:
            time.sleep(5)
            status_response = requests.get(
                status_url,
                params={
                    "fields": "status_code",
                    "access_token": ig_access_token,
                },
                timeout=15,
            )
            if status_response.status_code >= 400:
                print(
                    f"Instagram carousel status error HTTP "
                    f"{status_response.status_code}: {status_response.text}"
                )
            status_response.raise_for_status()
            status_code = status_response.json().get("status_code")
            print(f"Instagram carousel status: {status_code}")
            if status_code == "FINISHED":
                is_ready = True
                break
            if status_code == "ERROR":
                raise RuntimeError(
                    f"Instagram carousel processing failed: "
                    f"{status_response.text}"
                )

        if not is_ready:
            raise TimeoutError(
                "Timed out waiting for Instagram carousel container to finish processing."
            )

        print("Publishing Instagram carousel...")
        publish_response = requests.post(
            f"https://graph.facebook.com/v21.0/{ig_user_id}/media_publish",
            data={
                "creation_id": creation_id,
                "access_token": ig_access_token,
            },
            timeout=30,
        )
        if publish_response.status_code >= 400:
            print(
                f"Instagram carousel publish error HTTP "
                f"{publish_response.status_code}: {publish_response.text}"
            )
        publish_response.raise_for_status()
        published_id = publish_response.json().get("id")
        print(f"Successfully published Instagram carousel! Post ID: {published_id}")

        # Mark the folder as published so it is never picked up again.
        new_name = f"PUBLISHED_{folder_name}"
        renamed = False
        for attempt in range(3):
            try:
                drive.files().update(
                    fileId=folder_id,
                    body={"name": new_name},
                    supportsAllDrives=True,
                ).execute()
                renamed = True
                break
            except Exception as e:
                print(
                    f"Drive folder rename attempt {attempt + 1} failed: {e}"
                )
                time.sleep(2)
        if renamed:
            print(f"Renamed Drive folder to {new_name}")
        else:
            print(
                f"WARNING: Carousel published but folder {folder_name} could not "
                "be renamed; it may be published again."
            )

        try:
            increment_daily_count("ig")
        except Exception as e:
            print(f"Could not increment Instagram daily count: {e}")

        return True
    finally:
        _delete_temp_github_release(release_info)
        shutil.rmtree(temp_dir, ignore_errors=True)


def process_gdrive_ig_carousel():
    """
    Publish the oldest queued IG_CAROUSEL_ folder from Google Drive.
    Returns True when a carousel was successfully published.
    """
    ig_user_id = os.environ.get("IG_USER_ID", "").strip()
    ig_access_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    if not ig_user_id or not ig_access_token:
        print("Instagram credentials (IG_USER_ID / IG_ACCESS_TOKEN) not set. Skipping carousel.")
        return False

    if not os.environ.get("GITHUB_TOKEN", "").strip():
        print("GITHUB_TOKEN not provided. Cannot host carousel images.")
        return False

    if Image is None or ImageOps is None:
        print("Pillow is required to prepare Google Drive carousel slides.")
        return False

    try:
        drive = _build_gdrive_client()
    except Exception as e:
        print(f"Could not build Google Drive client: {e}")
        return False
    if not drive:
        return False

    try:
        folders = _list_queued_carousel_folders(drive)
    except Exception as e:
        print(f"Could not list Google Drive carousel folders: {e}")
        return False

    if not folders:
        print("No queued IG_CAROUSEL_ folders found on Google Drive.")
        return False

    for folder in folders:
        print(
            f"\nChecking Drive carousel folder: "
            f"{folder.get('name')} ({folder.get('id')})"
        )
        try:
            if _publish_carousel_folder(
                drive, folder, ig_user_id, ig_access_token
            ):
                return True
        except Exception as e:
            print(
                f"Carousel folder {folder.get('name')} failed: "
                f"{type(e).__name__}: {e}"
            )
            continue

    print("No queued Drive carousel could be published.")
    return False


def main():
    schedule = load_mc_schedule()
    yt_count, yt2_count, ig_count = get_daily_counts()

    now_ist = ist_now()
    today_ist = now_ist.strftime("%Y-%m-%d")
    is_morning = now_ist.hour < 12
    is_night = now_ist.hour >= 18
    is_noon = 11 <= now_ist.hour < 17

    has_yt2 = bool(os.getenv("YT_REFRESH_TOKEN_2", "").strip())
    has_yt3 = bool(os.getenv("YT_REFRESH_TOKEN_3", "").strip())
    has_ig = bool(
        os.getenv("IG_USER_ID", "").strip()
        and os.getenv("IG_ACCESS_TOKEN", "").strip()
    )

    print(f"Today's current upload count: YouTube={yt_count}/{MAX_YT_PER_DAY}, YouTube#2={yt2_count}/{MAX_YT2_PER_DAY}, Instagram={ig_count}/{MAX_IG_PER_DAY}")
    print(f"Current IST time: {now_ist.strftime('%Y-%m-%d %H:%M')} | UPLOAD_TARGET={UPLOAD_TARGET}")

    yt3_resting = UPLOAD_TARGET == "all" and yt3_queue_is_resting(schedule)
    yt2_morning_covered = is_morning and today_ist in schedule.get("yt2_morning_scheduled_dates", [])

    can_upload_yt = yt_count < MAX_YT_PER_DAY
    # Channel #2 GTA 6 uploads are eligible in the Noon/Afternoon and Night IST
    # windows (Morning IST is handled by the Minecraft batch path) so that
    # Morning + Noon + Night runs can each publish 1 Short to yt2 (3/day).
    can_upload_yt2 = has_yt2 and yt2_count < MAX_YT2_PER_DAY and not is_morning
    can_upload_ig = ig_count < MAX_IG_PER_DAY
    run_yt3 = False
    run_yt2_mc = False

    if UPLOAD_TARGET == "ig_carousel_only":
        if not has_ig:
            print("UPLOAD_TARGET=ig_carousel_only: Instagram credentials are not set. Nothing to do.")
            return
        if ig_count >= MAX_IG_PER_DAY:
            print("UPLOAD_TARGET=ig_carousel_only: Instagram daily limit reached. Nothing to do.")
            return
        print("UPLOAD_TARGET=ig_carousel_only: publishing the oldest queued Google Drive carousel.")
        process_gdrive_ig_carousel()
        return
    elif UPLOAD_TARGET == "ig_noon_only":
        if not has_ig:
            print("UPLOAD_TARGET=ig_noon_only: Instagram credentials are not set. Nothing to do.")
            return
        if ig_count >= MAX_IG_PER_DAY:
            print("UPLOAD_TARGET=ig_noon_only: Instagram daily limit reached. Nothing to do.")
            return
        print("UPLOAD_TARGET=ig_noon_only: rendering the Noon Top-3 streamer countdown Reel.")
        run_noon_top3_pipeline()
        return
    elif UPLOAD_TARGET == "yt3_only":
        can_upload_yt = False
        can_upload_yt2 = False
        can_upload_ig = False
        run_yt3 = has_yt3
        print("UPLOAD_TARGET=yt3_only: forcing Channel #3 Minecraft batch; Channels #1/#2 and Instagram disabled.")
        if not has_yt3:
            print("YT_REFRESH_TOKEN_3 is not set. Nothing to do.")
            return
    elif UPLOAD_TARGET == "yt2_only":
        can_upload_yt = False
        can_upload_ig = False
        can_upload_yt2 = has_yt2 and yt2_count < MAX_YT2_PER_DAY and not is_morning
        run_yt2_mc = has_yt2 and yt2_count < MAX_YT2_PER_DAY and is_morning
        print("UPLOAD_TARGET=yt2_only: Channel #2 only (Minecraft in Morning IST, GTA 6 otherwise).")
        if not has_yt2:
            print("YT_REFRESH_TOKEN_2 is not set. Nothing to do.")
            return
    else:
        # Channel #3 (yt3 Minecraft) is evening-only in normal "all" runs:
        # 09:00 IST and 14:00 IST cron runs skip yt3 so they only handle
        # GTA 6 (yt / yt2) and Instagram. yt3_only still runs any time.
        run_yt3 = has_yt3 and not yt3_resting and is_night
        if is_morning:
            if yt2_morning_covered:
                print("Channel #2 Morning Minecraft slot is already scheduled. Skipping Minecraft for Channel #2.")
            else:
                # Channel #3 is evening-only; Channel #2 still needs its
                # Morning Minecraft clip, so allow a Channel #2-only render.
                run_yt2_mc = has_yt2 and yt2_count < MAX_YT2_PER_DAY
        elif is_night:
            # Night batch reuses rendered clips for upcoming Channel #2 Morning slots.
            run_yt2_mc = has_yt2 and run_yt3
        if not is_night and has_yt3:
            print("Channel #3 (yt3) is evening-only in UPLOAD_TARGET=all; skipping until 18:00 IST.")
        elif yt3_resting:
            print(f"Channel #3 queue is still scheduled through {schedule.get('yt3_last_scheduled_utc')}. Channel #3 rests this run.")
        elif not has_yt3:
            print("YT_REFRESH_TOKEN_3 is not set. Channel #3 Minecraft scheduling disabled.")

    # Normal runs: prioritize queued Google Drive carousels before regular IG work.
    carousel_published = False
    if UPLOAD_TARGET == "all" and can_upload_ig and has_ig:
        print("\n=== Google Drive Instagram Carousel Queue ===")
        try:
            carousel_published = process_gdrive_ig_carousel()
        except Exception as e:
            print(f"Google Drive carousel publisher failed: {e}")
        if carousel_published:
            can_upload_ig = False
            _, _, ig_count = get_daily_counts()

    # Noon IST: publish the Top-3 streamer countdown Reel instead of a regular IG Reel.
    noon_top3_done = False
    if UPLOAD_TARGET == "all" and is_noon and can_upload_ig and has_ig:
        print("\n=== Noon Top-3 Streamer Countdown Reel ===")
        try:
            noon_top3_done = run_noon_top3_pipeline()
        except Exception as e:
            print(f"Noon Top-3 pipeline failed: {e}")
        if noon_top3_done:
            can_upload_ig = False
        else:
            print(
                "Noon Top-3 Reel was not published; regular Instagram upload "
                "remains available this run."
            )

    gta_needed = can_upload_yt or can_upload_yt2 or can_upload_ig

    if (
        not gta_needed
        and not run_yt3
        and not run_yt2_mc
        and not noon_top3_done
        and not carousel_published
    ):
        print("No eligible upload targets for this run. Exiting cleanly.")
        return

    mc_uploaded = False
    if run_yt3 or run_yt2_mc:
        clip_count = 4 if run_yt3 else 1
        print(f"\n=== Minecraft Batch: rendering {clip_count} clip(s) ===")
        try:
            mc_uploaded = run_minecraft_batch(
                schedule,
                clip_count=clip_count,
                upload_yt3=run_yt3,
                upload_yt2=run_yt2_mc,
                yt2_count=yt2_count,
            )
        except Exception as e:
            print(f"Minecraft batch failed: {e}")

    gta_uploaded = False
    if gta_needed:
        print("\n=== GTA 6 Twitch Pipeline ===")
        try:
            gta_uploaded = run_gta_pipeline(can_upload_yt, can_upload_yt2, can_upload_ig)
        except Exception as e:
            print(f"GTA pipeline failed: {e}")

    if (
        not mc_uploaded
        and not gta_uploaded
        and not noon_top3_done
        and not carousel_published
    ):
        print("No uploads completed this run.")


if __name__ == "__main__":
    main()
