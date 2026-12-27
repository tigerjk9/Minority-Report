"""마이너리티 리포트 증강현실: 웹캠 앞에서 검지와 중지를 붙이면 화면 속 상자를 잡아 옮길 수 있다.

실행: python "Minority Report.py"   (다시 놓기: r, 끝내기: q 또는 Esc, 창 닫기)
옵션: --free (빈자리 없이 그냥 옮기기), --camera 1 (다른 카메라), --width 1280 --height 720 (카메라 해상도)
"""
import argparse
import functools
import math
import pathlib
import random
import sys
import time
import urllib.error
import zipfile
from collections import namedtuple

import cv2
import cvzone
import numpy as np

colorR = 255, 0, 255      # 상자 색 (BGR, 보라)
colorGrab = 0, 200, 0     # 잡고 있는 상자 색 (초록)

# 아래 문턱은 만화 손 그림으로 정한 값이다. 진짜 손으로 맞춘 값이 아니니 잘 안 맞으면 바꿔도 된다.
PINCH_RATIO = 0.35        # 두 손끝 거리가 손 크기(손목~중지 뿌리)의 이 비율보다 가까우면 '잡기'
RELEASE_RATIO = 0.49      # 잡은 뒤에는 이 비율보다 멀어져야 '놓기' (떨려도 안 놓치게 더 크게)
PINCH_PX = 30             # 손 크기를 못 구했을 때 쓰는 '잡기' 거리(픽셀)
GRACE_FRAMES = 5          # 잡고 있던 손이 이만큼의 프레임까지 안 보여도 놓지 않고 기다린다
SAME_HAND_RATIO = 0.4     # 두 손의 손끝이 손 크기의 이 비율 안에 겹치면 한 손을 두 번 찾은 것으로 본다
FOLLOW_RATIO = 3.0        # 한 프레임에 손 크기의 이 배수보다 멀리 가면 다른 손으로 본다
FOLLOW_EXTRA = 0.5        # 안 보인 프레임마다 위 배수에 더하는 값(그동안 움직였을 거리)
MAX_HANDS = 4             # 한꺼번에 찾는 손의 수. 여러 손이 보일 때 느리면 2로 줄인다
SNAP_RATIO = 0.5          # 빈자리까지의 거리가 상자 크기의 이 비율 안이면 붙는다
DONE_SECONDS = 4          # "다 했어요!"를 보여 주는 시간(초)
BOXES = 5

WINDOW = "Minority Report"
FONT = pathlib.Path(__file__).resolve().parent / "fonts" / "guide-font.ttf"
# 글꼴 파일에는 여기 있는 글자만 들어 있다. 문구를 바꾸면 글꼴도 다시 만든다(README 참고).
TEXT = {
    "idle": "검지와 중지를 붙여 상자를 잡고, 번호가 같은 빈자리에 놓아 보세요",
    "held": "잡았어요! {}번 빈자리로 옮긴 뒤 두 손가락을 벌려요",
    "done": "다 했어요!",
    "next": "잠시 뒤에 상자를 새로 섞어요",
    "free": "검지와 중지를 붙이면 상자를 잡아 옮길 수 있어요",
    "free_held": "잡았어요! 두 손가락을 벌리면 놓아요",
    "keys": "r 다시 놓기 · q 끝내기",
}

Hand = namedtuple("Hand", "tips size")   # tips: (검지 끝, 중지 끝), size: 손 크기(픽셀) 또는 None


class DragRect():
    def __init__(self, posCenter, size=(200, 200), number=None):
        self.posCenter = posCenter
        self.size = size
        self.number = number
        self.offset = (0, 0)    # 잡은 순간 손끝에서 상자 중심까지의 차이
        self.locked = False     # 빈자리에 붙어 더는 잡히지 않는 상자

    def contains(self, cursor):
        cx, cy = self.posCenter
        w, h = self.size
        # If the index finger tip is in the rectangle region
        return cx - w // 2 < cursor[0] < cx + w // 2 and \
            cy - h // 2 < cursor[1] < cy + h // 2

    def update(self, cursor):
        """옛 코드가 쓰던 이름. 지금은 step()이 상자를 옮긴다."""
        if self.contains(cursor):
            self.posCenter = list(cursor)


# ---- 손 읽기 ----

def hand_size(points):
    """손 크기(픽셀): 손목(0)~중지 뿌리(9), 손이 누워 짧아 보이면 손바닥 너비(5~17). 못 구하면 None."""
    if len(points) < 18:
        return None
    return max(math.dist(points[a][:2], points[b][:2]) for a, b in ((0, 9), (5, 17))) or None


def find_hands(detector, img):
    """보이는 손을 모두 Hand 목록으로 돌려준다.

    findPosition이 있는 옛 cvzone(손 하나)과 findHands가 손 목록을 돌려주는 cvzone을 모두 받는다.
    """
    if hasattr(detector, "findPosition"):
        img = detector.findHands(img)
        found = [detector.findPosition(img)[0]]
    else:
        # draw=False: 상자와 헷갈리는 보라색 손 테두리를 그리지 않게. 1.5는 이때 손 목록만 돌려준다
        found = detector.findHands(img, draw=False, flipType=False)
        if isinstance(found, tuple):
            found, img = found
        found = [hand["lmList"] for hand in found]
    return [Hand((tuple(p[8][:2]), tuple(p[12][:2])), hand_size(p)) for p in found if p], img


def drop_twins(hands):
    """손 인식이 한 손을 두 번 찾았으면 하나만 남긴다. 그냥 두면 잡은 손을 겹친 손과 헷갈려 놓친다."""
    kept = []
    for hand in hands:
        if not any(hand.size and max(map(math.dist, hand.tips, other.tips)) < hand.size * SAME_HAND_RATIO
                   for other in kept):
            kept.append(hand)
    return kept


def finger_tips(detector, img):
    """첫 번째 손의 검지 끝(8)과 중지 끝(12)의 (x, y)를 돌려준다. 손이 안 보이면 None."""
    hands, img = find_hands(detector, img)
    return (hands[0].tips if hands else None), img


# ---- 잡기와 옮기기 ----

def is_pinching(tips, size=None, holding=False):
    """두 손끝이 붙었는가. 이미 잡고 있으면(holding) 더 많이 벌어져야 뗀 것으로 본다."""
    size = size or PINCH_PX / PINCH_RATIO
    return math.dist(*tips) < size * (RELEASE_RATIO if holding else PINCH_RATIO)


def clamp(center, size, area):
    """상자 전체가 area(왼쪽, 위, 오른쪽, 아래) 안에 들어오도록 중심을 옮긴다."""
    return [min(max(c, low + s // 2), high - s // 2)
            for c, s, low, high in zip(center, size, area[:2], area[2:])]


def step(rectList, tips, grabbed, size=None, area=None):
    """손가락 위치로 상자를 옮긴다. 잡고 있는 상자 하나만 따라오게 한다.

    grabbed: 지금 잡고 있는 상자(DragRect) 또는 None. 새로 잡은 상자는 맨 위(목록 끝)로 올린다.
    size: 손 크기(픽셀), area: 상자가 벗어나지 못하는 범위. 없으면 PINCH_PX로 판정하고 막지 않는다.
    돌려주는 값: 다음 프레임의 grabbed.
    """
    if tips is None or not is_pinching(tips, size, grabbed is not None):
        return None
    cursor = tips[0]
    if grabbed is None:
        # 겹친 상자 중 맨 위(나중에 그린 것) 하나만 잡는다. 여러 상자가 한 덩어리로 붙지 않게
        for rect in reversed(rectList):
            if not rect.locked and rect.contains(cursor):
                grabbed = rect
                rect.offset = rect.posCenter[0] - cursor[0], rect.posCenter[1] - cursor[1]
                rectList.remove(rect)
                rectList.append(rect)
                break
    if grabbed is not None:
        center = [cursor[0] + grabbed.offset[0], cursor[1] + grabbed.offset[1]]
        grabbed.posCenter = clamp(center, grabbed.size, area) if area else center
    return grabbed


class Track:
    """프레임이 바뀌어도 같은 손인지 이어 주는 기록."""
    def __init__(self, hand):
        self.missed = 0         # 연달아 안 보인 프레임 수
        self.pinched = False    # 화면 표시용: 지금 붙인 것으로 보는가
        self.tips, self.size = hand

    def see(self, hand):
        self.tips, self.size = hand.tips, hand.size or self.size
        self.missed = 0


def layout(width, height):
    """화면 크기에 맞춘 (안내 띠 높이, 상자 한 변, 가로 자리 목록, 상자 줄 y, 빈자리 줄 y).

    빈자리도 화면 가운데쯤에 둔다. 더 아래면 손목이 화면 밖으로 나가 손 인식이 끊긴다.
    """
    bar = max(24, round(height * 0.08))
    side = int(min(width * 0.155, (height - bar) * 0.25))
    xs = [int(width * (i + 0.5) / BOXES) for i in range(BOXES)]
    box_y = bar + int(height * 0.03) + side // 2
    return bar, side, xs, box_y, box_y + side + int(height * 0.06)


class Game:
    """상자·빈자리·손의 상태. 첫 프레임의 실제 크기로 만든다."""
    def __init__(self, width, height, free=False):
        self.frame = width, height
        self.free = free
        self.bar, self.side, self.xs, self.box_y, self.slot_y = layout(width, height)
        self.area = 0, self.bar, width, height
        self.tracks = []
        self.reset()

    def reset(self):
        """상자를 처음 자리에 다시 놓는다. 빈자리 모드에서는 순서도 새로 섞는다."""
        numbers = list(range(1, BOXES + 1))
        size = [self.side, self.side]
        self.slots = []
        if not self.free:
            self.slots = [DragRect([x, self.slot_y], size, n) for x, n in zip(self.xs, numbers)]
            # 바로 아래가 제자리인 상자가 없게 섞는다
            while any(n == i + 1 for i, n in enumerate(numbers)):
                random.shuffle(numbers)
        self.rects = [DragRect([x, self.box_y], size, None if self.free else n)
                      for x, n in zip(self.xs, numbers)]
        self.grabbed = self.holder = self.done_at = None

    def near_slot(self, rect):
        """rect를 지금 놓으면 붙을 빈자리. 없으면 None."""
        for slot in self.slots:
            if rect is not None and slot.number == rect.number and \
                    math.dist(slot.posCenter, rect.posCenter) <= self.side * SNAP_RATIO:
                return slot
        return None

    def follow(self, hands):
        """이번 프레임의 손을 직전 손끝에 가장 가까운 기록에 이어 붙인다."""
        pairs = sorted((math.dist(track.tips[0], hand.tips[0]), t, h)
                       for t, track in enumerate(self.tracks) for h, hand in enumerate(hands))
        seen, used = set(), set()
        for distance, t, h in pairs:
            track = self.tracks[t]
            size, reach = track.size or hands[h].size, FOLLOW_RATIO + FOLLOW_EXTRA * track.missed
            if t in seen or h in used or (size and distance > size * reach):
                continue
            track.see(hands[h])
            seen.add(t)
            used.add(h)
        for t, track in enumerate(self.tracks):
            if t not in seen:
                track.missed += 1
        self.tracks += [Track(hand) for h, hand in enumerate(hands) if h not in used]

    def release(self, now):
        rect, self.grabbed, self.holder = self.grabbed, None, None
        slot = self.near_slot(rect)
        if slot is None:
            return
        rect.posCenter = list(slot.posCenter)
        rect.locked = True
        self.rects.remove(rect)
        self.rects.insert(0, rect)      # 붙은 상자는 맨 아래에 그려 남은 상자를 가리지 않게
        if all(r.locked for r in self.rects):
            self.done_at = now

    def update(self, hands, now):
        """한 프레임만큼 진행한다. hands는 find_hands의 손 목록, now는 초 단위 시각."""
        if self.done_at is not None and now - self.done_at >= DONE_SECONDS:
            self.reset()
        self.follow(drop_twins(hands))
        holder = self.holder
        if holder is None:
            # 손을 편 사람이 먼저 보여도 상관없이, 상자 위에서 붙인 손이 잡는다
            for track in self.tracks:
                if track.missed == 0:
                    self.grabbed = step(self.rects, track.tips, None, track.size, self.area)
                    if self.grabbed is not None:
                        self.holder = track
                        break
        elif holder.missed == 0:
            if step(self.rects, holder.tips, self.grabbed, holder.size, self.area) is None:
                self.release(now)
        elif holder.missed > GRACE_FRAMES:
            self.release(now)
        self.tracks = [t for t in self.tracks if t.missed <= GRACE_FRAMES]
        for track in self.tracks:
            track.pinched = is_pinching(track.tips, track.size, track is self.holder)

    def message(self):
        if self.done_at is not None:
            return TEXT["next"]
        if self.grabbed is None:
            return TEXT["free" if self.free else "idle"]
        return TEXT["free_held"] if self.free else TEXT["held"].format(self.grabbed.number)


# ---- 그리기: 그림 조각(tile)은 한 번 만들어 두고 다시 쓴다 ----

DARK, LIGHT, YELLOW = (45, 10, 45), (255, 225, 255), (0, 220, 255)


@functools.lru_cache(maxsize=None)
def load_font(px):
    """안내 글꼴. Pillow나 글꼴 파일을 못 읽으면 None(화면 글자만 빠지고 나머지는 그대로 돈다)."""
    try:
        from PIL import ImageFont
        return ImageFont.truetype(str(FONT), px)
    except (ImportError, OSError):
        return None


def text_mask(text, px):
    """글자 모양(0~255). cv2.putText는 한글을 못 써서 Pillow로 그린다. 그릴 수 없으면 None."""
    font = load_font(px)
    if font is not None:
        from PIL import Image, ImageDraw
        left, top, right, bottom = font.getbbox(text)
        image = Image.new("L", (right - left, bottom - top))
        ImageDraw.Draw(image).text((-left, -top), text, fill=255, font=font)
        return np.array(image)
    if not text.isascii():
        return None
    scale, face = px / 30, cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, face, scale, max(1, px // 10))
    mask = np.zeros((h + base, w), np.uint8)
    cv2.putText(mask, text, (0, h), face, scale, 255, max(1, px // 10), cv2.LINE_AA)
    return mask


def put_mask(color, alpha, mask, center, ink):
    """조각(color, alpha)의 center에 글자를 ink 색으로 얹는다."""
    h, w = mask.shape
    x, y = int(center[0] - w / 2), int(center[1] - h / 2)
    part = np.s_[y:y + h, x:x + w]
    m = mask[..., None] / 255
    color[part] = color[part] * (1 - m) + np.array(ink) * m
    alpha[part] = np.maximum(alpha[part], mask)


def finish(color, alpha):
    """붙이기 빠른 꼴로 바꾼다: (색×불투명도, 256-불투명도)."""
    a = (alpha.astype(np.uint16) * 256 + 127) // 255
    return color.astype(np.uint16) * a[..., None], 256 - a[..., None]


def paste(img, tile, x, y):
    """조각을 (x, y)에 섞어 붙인다. 화면 밖으로 나간 부분은 자른다."""
    ink, keep = tile
    h, w = ink.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x0 < x1 and y0 < y1:
        part = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * keep[part] + ink[part]) >> 8


@functools.lru_cache(maxsize=128)
def box_tile(kind, number, w, h):
    """상자(box)·잡은 상자(held)·붙은 상자(placed)·빈자리(slot)·지금 놓으면 붙는 빈자리(near) 그림."""
    fill, opacity = {"held": (colorGrab, 128), "slot": (DARK, 90), "near": (colorGrab, 90)}.get(kind, (colorR, 128))
    color = np.full((h, w, 3), fill, np.uint8)
    alpha = np.full((h, w), opacity, np.uint8)
    t = max(2, min(w, h) // 50)

    def frame(inset, ink):
        for canvas, value in ((color, ink), (alpha, 255)):
            for part in (np.s_[inset:inset + t], np.s_[h - inset - t:h - inset]):
                canvas[part, inset:w - inset] = value
            for part in (np.s_[inset:inset + t], np.s_[w - inset - t:w - inset]):
                canvas[inset:h - inset, part] = value

    # 짙은 테두리는 밝은 벽에서, 그 안의 밝은 선은 어두운 벽에서 상자를 드러낸다
    frame(0, DARK)
    frame(t, LIGHT)
    if kind == "slot":          # 빈자리는 밝은 선을 끊어 점선으로
        gap = max(4, min(w, h) // 9)
        for i in range(gap, max(w, h) - gap, gap * 2):
            color[t:t * 2, i:i + gap] = color[h - t * 2:h - t, i:i + gap] = DARK
            color[i:i + gap, t:t * 2] = color[i:i + gap, w - t * 2:w - t] = DARK
    elif kind in ("box", "held"):
        corner = {"l": min(w, h) // 8, "t": t * 2, "rt": 0}
        area = t, t, w - t * 2, h - t * 2
        cvzone.cornerRect(color, area, colorC=(0, 255, 0) if kind == "box" else (255, 255, 255), **corner)
        cvzone.cornerRect(alpha, area, colorC=255, **corner)
    mask = None if number is None else text_mask(str(number), max(8, int(min(w, h) * 0.5)))
    if mask is not None:
        edge = cv2.copyMakeBorder(mask, t * 2, t * 2, t * 2, t * 2, cv2.BORDER_CONSTANT)
        edge = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t * 3, t * 3)))
        put_mask(color, alpha, edge, (w / 2, h / 2), DARK)
        put_mask(color, alpha, mask, (w / 2, h / 2), (255, 255, 255))
    if kind == "placed":        # 색 말고 모양으로도 알 수 있게 체크 표시
        check = np.array([[w * .70, h * .20], [w * .78, h * .28], [w * .90, h * .12]], np.int32)
        for width, ink in ((t * 5, DARK), (t * 2, (0, 255, 0))):
            cv2.polylines(color, [check], False, ink, width, cv2.LINE_AA)
            cv2.polylines(alpha, [check], False, 255, width, cv2.LINE_AA)
    return finish(color, alpha)


@functools.lru_cache(maxsize=64)
def banner_tile(text, max_width, height, full=False):
    """어두운 띠에 흰 글자. max_width에 맞게 글자를 줄인다. full이면 띠를 끝까지 편다. 글꼴이 없으면 None."""
    px = max(8, int(height * 0.56))
    mask = text_mask(text, px)
    while mask is not None and mask.shape[1] > max_width - height * 0.5 and px > 8:
        px -= 1
        mask = text_mask(text, px)
    if mask is None:
        return None
    width = max_width if full else min(max_width, mask.shape[1] + height)
    color = np.full((height, width, 3), (40, 22, 40), np.uint8)
    alpha = np.full((height, width), 215, np.uint8)
    put_mask(color, alpha, mask[:height, :width], (width / 2, height / 2), (255, 255, 255))
    return finish(color, alpha)


def draw(img, rectList, grabbed=None, slots=(), near=None):
    """상자와 빈자리를 반투명하게 얹은 새 그림을 돌려준다."""
    out = img.copy()
    filled = {rect.number for rect in rectList if rect.locked}
    items = [("near" if slot is near else "slot", slot) for slot in slots if slot.number not in filled]
    items += [("held" if rect is grabbed else "placed" if rect.locked else "box", rect) for rect in rectList]
    for kind, rect in items:
        w, h = rect.size
        number = None if kind == "near" else rect.number    # 겹친 상자의 번호와 두 겹으로 보이지 않게
        paste(out, box_tile(kind, number, w, h), rect.posCenter[0] - w // 2, rect.posCenter[1] - h // 2)
    return out


def draw_tips(img, tips, pinched):
    """손끝 표시: 떨어져 있으면 흰 고리 두 개, 붙이면 노란 마름모 하나."""
    r = max(6, img.shape[0] // 55)
    if pinched:
        (x, y), r = tips[0], int(r * 1.6)
        shape = np.array([[x, y - r], [x + r, y], [x, y + r], [x - r, y]], np.int32)
        cv2.fillPoly(img, [shape], YELLOW, cv2.LINE_AA)
        cv2.polylines(img, [shape], True, DARK, max(2, r // 5), cv2.LINE_AA)
        return
    for tip in tips:
        cv2.circle(img, tip, r, DARK, max(4, r // 2), cv2.LINE_AA)
        cv2.circle(img, tip, r, (255, 255, 255), max(2, r // 5), cv2.LINE_AA)


def render(img, game):
    """한 프레임의 화면 전체: 상자와 빈자리, 손끝, 안내 글."""
    out = draw(img, game.rects, game.grabbed, game.slots, game.near_slot(game.grabbed))
    for track in game.tracks:
        if track.missed == 0:
            draw_tips(out, track.tips, track.pinched)
    width, height = game.frame
    small = max(20, int(game.bar * 0.7))
    items = [(banner_tile(game.message(), width, game.bar, full=True), 0),
             (banner_tile(TEXT["keys"], width, small), height - small)]
    if game.done_at is not None:
        items.append((banner_tile(TEXT["done"], width, int(height * 0.2)), int(height * 0.68)))
    for tile, y in items:
        if tile is not None:
            paste(out, tile, (width - tile[0].shape[1]) // 2, y)
    return out


# ---- 실행 ----

def model_broken(path):
    """손 인식 모델(zip 꼴)이 받다 만 것처럼 깨졌는가."""
    try:
        with zipfile.ZipFile(path) as model:
            return model.testzip() is not None
    except zipfile.BadZipFile:
        return True


def make_detector():
    """손 인식기를 만든다. 모델 파일을 못 받았거나 깨졌으면 까닭을 알려 주고 None. 다른 오류는 그대로 낸다."""
    from cvzone.HandTrackingModule import HandDetector

    model = pathlib.Path(getattr(HandDetector, "MODEL_NAME", "hand_landmarker.task")).resolve()
    had_model = model.exists()
    try:
        return HandDetector(detectionCon=0.8, maxHands=MAX_HANDS)
    except Exception as error:
        if not had_model and isinstance(error, (urllib.error.URLError, ConnectionError, TimeoutError)):
            model.unlink(missing_ok=True)   # 받다 만 파일이 남으면 다음 실행도 실패한다
            print("손 인식 모델 파일을 인터넷에서 받지 못했어요. 처음 한 번은 인터넷이 필요해요.\n"
                  "인터넷 연결을 확인하고 다시 실행하세요. 한 번 받아 두면 다음부터는 인터넷 없이도 돼요.\n"
                  f"  받을 곳: {model}\n  까닭: {error}")
            return None
        if model.exists() and model_broken(model):
            print("손 인식 모델 파일이 깨져 있어요. 받는 도중에 끊긴 것 같아요.\n"
                  "아래 파일을 지우고, 인터넷에 연결한 뒤 다시 실행하세요. 그러면 새로 받아요.\n"
                  f"  지울 파일: {model}")
            return None
        raise


def window_visible():
    """창이 보이면 1 이상, 닫혔으면 0. 창이 이미 사라져 물을 수 없으면 None."""
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
    except cv2.error:       # OpenCV 5의 리눅스(Qt) 창은 닫힌 뒤에 물으면 오류를 낸다
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="마이너리티 리포트 증강현실: 손가락으로 상자 옮기기")
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호 (기본 0)")
    parser.add_argument("--width", type=int, default=1400, help="카메라 가로 해상도 (기본 1400)")
    parser.add_argument("--height", type=int, default=1000, help="카메라 세로 해상도 (기본 1000)")
    parser.add_argument("--free", action="store_true", help="빈자리 없이 상자를 그냥 옮기기")
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"카메라 {args.camera}번을 열 수 없어요. 웹캠이 연결됐는지, 다른 프로그램이 쓰고 있지 않은지 확인하세요."
              " 다른 카메라는 --camera 1 처럼 번호를 바꿔 보세요.")
        cap.release()
        return 1
    try:
        cap.set(3, args.width)
        cap.set(4, args.height)
        detector = make_detector()
        if detector is None:
            return 1
        if load_font(20) is None:
            print("안내 글꼴(fonts/guide-font.ttf)이나 Pillow를 읽지 못해 화면 속 안내 글 없이 실행해요.")
        print(TEXT["free" if args.free else "idle"] + ". 다시 놓으려면 화면에서 r, 끝내려면 q 또는 Esc를 누르세요.")
        return run(cap, detector, args.free)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run(cap, detector, free):
    game = None
    misses = 0
    window_seen = False   # 창 상태를 알려 주지 않는 OpenCV(일부 macOS)에서는 X로 닫기 감지를 건너뛴다
    while True:
        success, img = cap.read()
        if not success:
            misses += 1
            if misses > 30:
                print("카메라 화면을 받지 못하고 있어요. 연결을 확인하고 다시 실행하세요.")
                return 1
            continue
        misses = 0
        img = cv2.flip(img, 1)
        size = img.shape[1], img.shape[0]
        if game is None or game.frame != size:      # 요청한 해상도가 아니라 실제로 온 크기에 맞춘다
            game = Game(*size, free=free)
        hands, img = find_hands(detector, img)
        game.update(hands, time.monotonic())

        cv2.imshow(WINDOW, render(img, game))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return 0
        if key == ord("r"):
            game.reset()
        visible = window_visible()
        if visible is None or (window_seen and visible < 1):    # 창을 X로 닫음
            return 0
        window_seen = window_seen or visible >= 1


if __name__ == "__main__":
    sys.exit(main())
