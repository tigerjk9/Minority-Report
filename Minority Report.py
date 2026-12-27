"""마이너리티 리포트 증강현실: 웹캠 앞에서 검지와 중지를 붙이면 화면 속 상자를 잡아 옮길 수 있다.

실행: python "Minority Report.py"   (끝내기: q 또는 Esc, 창 닫기)
옵션: --camera 1 (다른 카메라), --width 1280 --height 720 (카메라 해상도)
"""
import argparse
import math
import pathlib
import sys
import urllib.error
import zipfile

import cv2
import cvzone
import numpy as np

colorR = 255, 0, 255      # 상자 색 (BGR, 보라)
colorGrab = 0, 200, 0     # 잡고 있는 상자 색 (초록)
PINCH_PX = 30             # 검지 끝과 중지 끝이 이 거리(픽셀)보다 가까우면 '잡기'


class DragRect():
    def __init__(self, posCenter, size=[200, 200]):
        self.posCenter = posCenter
        self.size = size

    def contains(self, cursor):
        cx, cy = self.posCenter
        w, h = self.size
        # If the index finger tip is in the rectangle region
        return cx - w // 2 < cursor[0] < cx + w // 2 and \
            cy - h // 2 < cursor[1] < cy + h // 2

    def update(self, cursor):
        if self.contains(cursor):
            self.posCenter = list(cursor)


def finger_tips(detector, img):
    """검지 끝(8)과 중지 끝(12)의 (x, y)를 돌려준다. 손이 안 보이면 None.

    cvzone 1.4 이하(findPosition)와 1.5 이상(findHands가 손 목록을 돌려줌)을 모두 받는다.
    """
    if hasattr(detector, "findPosition"):
        img = detector.findHands(img)
        lmList, _ = detector.findPosition(img)
        points = lmList
    else:
        hands, img = detector.findHands(img, flipType=False)
        points = hands[0]["lmList"] if hands else None
    if not points:
        return None, img
    return (tuple(points[8][:2]), tuple(points[12][:2])), img


def step(rectList, tips, grabbed):
    """손가락 위치로 상자를 옮긴다. 잡고 있는 상자 하나만 따라오게 한다.

    grabbed: 지금 잡고 있는 상자(DragRect) 또는 None. 새로 잡은 상자는 맨 위(목록 끝)로 올린다.
    돌려주는 값: 다음 프레임의 grabbed.
    """
    if tips is None:
        return None
    index_tip, middle_tip = tips
    pinching = math.dist(index_tip, middle_tip) < PINCH_PX
    if not pinching:
        return None
    cursor = index_tip
    if grabbed is None:
        # 겹친 상자 중 맨 위(나중에 그린 것) 하나만 잡는다. 여러 상자가 한 덩어리로 붙지 않게
        for rect in reversed(rectList):
            if rect.contains(cursor):
                grabbed = rect
                rectList.remove(rect)
                rectList.append(rect)
                break
    if grabbed is not None:
        grabbed.posCenter = list(cursor)
    return grabbed


def draw(img, rectList, grabbed=None):
    ## Draw solid
    #for rect in rectList:
    #    cx, cy = rect.posCenter
    #    w, h = rect.size
    #    cv2.rectangle(img, (cx - w // 2, cy - h // 2),
    #              (cx + w // 2, cy + h // 2), colorR, cv2.FILLED)
    #    cvzone.cornerRect(img, (cx - w // 2, cy - h // 2, w, h), 20, rt=0)

    ## Draw Transperency
    imgNew = np.zeros_like(img, np.uint8)
    for rect in rectList:
        cx, cy = rect.posCenter
        w, h = rect.size
        color = colorGrab if rect is grabbed else colorR
        cv2.rectangle(imgNew, (cx - w // 2, cy - h // 2),
                      (cx + w // 2, cy + h // 2), color, cv2.FILLED)
        cvzone.cornerRect(imgNew, (cx - w // 2, cy - h // 2, w, h), 20, rt=0)

    out = img.copy()
    alpha = 0.5
    mask = imgNew.astype(bool)
    out[mask] = cv2.addWeighted(img, alpha, imgNew, 1 - alpha, 0)[mask]
    return out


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
        return HandDetector(detectionCon=0.8)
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


def window_visible(window):
    """창이 보이면 1 이상, 닫혔으면 0. 창이 이미 사라져 물을 수 없으면 None."""
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
    except cv2.error:       # OpenCV 5의 리눅스(Qt) 창은 닫힌 뒤에 물으면 오류를 낸다
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="마이너리티 리포트 증강현실: 손가락으로 상자 옮기기")
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호 (기본 0)")
    parser.add_argument("--width", type=int, default=1400, help="카메라 가로 해상도 (기본 1400)")
    parser.add_argument("--height", type=int, default=1000, help="카메라 세로 해상도 (기본 1000)")
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"카메라 {args.camera}번을 열 수 없어요. 웹캠이 연결됐는지, 다른 프로그램이 쓰고 있지 않은지 확인하세요."
              " 다른 카메라는 --camera 1 처럼 번호를 바꿔 보세요.")
        cap.release()
        return 1
    cap.set(3, args.width)
    cap.set(4, args.height)
    detector = make_detector()
    if detector is None:
        cap.release()
        return 1

    rectList = []
    for x in range(5):
        rectList.append(DragRect([x * 250 + 150, 150]))

    print("검지와 중지를 붙이면 상자를 잡아 옮길 수 있어요. 끝내려면 화면에서 q 또는 Esc를 누르세요.")
    window = "Minority Report"
    grabbed = None
    misses = 0
    window_seen = False   # 창 상태를 알려 주지 않는 OpenCV(일부 macOS)에서는 X로 닫기 감지를 건너뛴다
    try:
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
            tips, img = finger_tips(detector, img)
            grabbed = step(rectList, tips, grabbed)

            cv2.imshow(window, draw(img, rectList, grabbed))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            visible = window_visible(window)
            if visible is None:
                break
            if visible >= 1:
                window_seen = True
            elif window_seen:   # 창을 X로 닫음
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
