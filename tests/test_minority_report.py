"""카메라 없이 도는 테스트: python -m unittest discover tests"""
import contextlib
import importlib.util
import io
import pathlib
import tempfile
import unittest
import urllib.error
import zipfile
from unittest import mock

import numpy as np

PATH = pathlib.Path(__file__).resolve().parent.parent / "Minority Report.py"
spec = importlib.util.spec_from_file_location("minority_report", PATH)
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def hand(index_tip, middle_tip):
    """21개 관절 중 검지 끝(8)·중지 끝(12)만 의미 있는 가짜 손."""
    pts = [[0, 0, 0] for _ in range(21)]
    pts[8] = [*index_tip, 0]
    pts[12] = [*middle_tip, 0]
    return pts


class NewDetector:
    """cvzone 1.5 이상: findHands가 (손 목록, 그림)을 돌려준다."""
    def __init__(self, pts):
        self.pts = pts

    def findHands(self, img, draw=True, flipType=True):
        return ([{"lmList": self.pts}] if self.pts else []), img


class OldDetector:
    """cvzone 1.4 이하: findHands가 그림만, findPosition이 관절 목록을 돌려준다."""
    def __init__(self, pts):
        self.pts = pts

    def findHands(self, img):
        return img

    def findPosition(self, img):
        return ([p[:2] for p in self.pts] if self.pts else []), None


class FingerTips(unittest.TestCase):
    img = np.zeros((480, 640, 3), np.uint8)

    def test_new_and_old_cvzone(self):
        for det in (NewDetector(hand((300, 200), (310, 205))), OldDetector(hand((300, 200), (310, 205)))):
            tips, out = mr.finger_tips(det, self.img)
            self.assertEqual(tips, ((300, 200), (310, 205)))
            self.assertIs(out, self.img)

    def test_no_hand(self):
        for det in (NewDetector(None), OldDetector(None)):
            tips, _ = mr.finger_tips(det, self.img)
            self.assertIsNone(tips)


class Step(unittest.TestCase):
    def rects(self):
        return [mr.DragRect([x * 250 + 150, 150]) for x in range(5)]

    def test_pinch_grabs_and_moves(self):
        rects = self.rects()
        g = mr.step(rects, ((150, 150), (160, 150)), None)
        self.assertIs(g, rects[-1])
        self.assertEqual(g.posCenter, [150, 150])
        g = mr.step(rects, ((500, 400), (505, 400)), g)   # 상자 밖으로 빨리 움직여도 놓치지 않음
        self.assertEqual(g.posCenter, [500, 400])

    def test_open_fingers_release(self):
        rects = self.rects()
        g = mr.step(rects, ((150, 150), (150, 150)), None)
        self.assertIsNotNone(g)
        self.assertIsNone(mr.step(rects, ((150, 150), (250, 150)), g))
        self.assertIsNone(mr.step(rects, None, g))

    def test_only_top_box_moves_when_overlapping(self):
        rects = self.rects()
        a, b = rects[0], rects[1]
        b.posCenter = [200, 150]           # a(150,150)와 겹침
        g = mr.step(rects, ((180, 150), (180, 152)), None)
        self.assertIs(g, b)                # 나중에 그린 b만 잡힌다
        mr.step(rects, ((400, 400), (400, 402)), g)
        self.assertEqual(a.posCenter, [150, 150])

    def test_pinch_outside_boxes_grabs_nothing(self):
        rects = self.rects()
        self.assertIsNone(mr.step(rects, ((600, 450), (600, 452)), None))

    def test_update_kept_for_old_code(self):
        r = mr.DragRect([100, 100])
        r.update((120, 110))
        self.assertEqual(r.posCenter, [120, 110])
        r.update((400, 400))
        self.assertEqual(r.posCenter, [120, 110])


class Draw(unittest.TestCase):
    def test_draws_boxes_half_transparent(self):
        img = np.full((480, 640, 3), 100, np.uint8)
        rects = [mr.DragRect([150, 150])]
        out = mr.draw(img, rects)
        self.assertEqual(out.shape, img.shape)
        self.assertFalse((out[150, 150] == img[150, 150]).all())   # 상자 안은 색이 섞임
        self.assertTrue((out[400, 600] == img[400, 600]).all())    # 상자 밖은 그대로
        grabbed = mr.draw(img, rects, rects[0])
        self.assertFalse((grabbed[150, 150] == out[150, 150]).all())  # 잡으면 색이 바뀜


class Model(unittest.TestCase):
    """인터넷이 없거나 모델 파일이 깨졌을 때."""

    def make(self, error, content=None, leave_partial=False):
        import cvzone.HandTrackingModule as htm

        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "hand_landmarker.task"
            if content is not None:
                path.write_bytes(content)

            class Det:
                MODEL_NAME = str(path)
                def __init__(self, **kw):
                    if leave_partial:
                        path.write_bytes(b"half")
                    raise error

            said = io.StringIO()
            with mock.patch.object(htm, "HandDetector", Det), contextlib.redirect_stdout(said):
                try:
                    self.assertIsNone(mr.make_detector())
                finally:
                    self.left = path.exists()
            return said.getvalue()

    def test_no_internet(self):
        said = self.make(urllib.error.URLError("no route"), leave_partial=True)
        self.assertIn("인터넷 연결을 확인", said)
        self.assertFalse(self.left)     # 받다 만 파일을 남기지 않는다

    def test_broken_file(self):
        said = self.make(RuntimeError("Unable to open zip archive."), content=b"PK half")
        self.assertIn("깨져", said)
        self.assertIn("hand_landmarker.task", said)
        self.assertTrue(self.left)      # 파일은 사용자가 지운다

    def test_other_errors_are_not_hidden(self):
        good = io.BytesIO()
        with zipfile.ZipFile(good, "w") as z:
            z.writestr("a", "b")
        for error in (OSError("libGLESv2.so.2: cannot open shared object file"), RuntimeError("x"), urllib.error.URLError("x")):
            with self.assertRaises(type(error)):
                self.make(error, content=good.getvalue())
        with self.assertRaises(OSError):
            self.make(OSError("libGLESv2.so.2"))


class MainLoop(unittest.TestCase):
    """가짜 카메라·가짜 손으로 main()을 끝까지 돌린다(창은 띄우지 않음)."""

    def run_main(self, frames, keys, hands, visible=(), argv=(), opened=True):
        import cvzone.HandTrackingModule as htm

        class Cap:
            released = False
            def __init__(self, idx): self.frames = list(frames)
            def isOpened(self): return opened
            def set(self, *a): asked.append(a)
            def read(self):
                f = self.frames.pop(0) if self.frames else None
                return (f is not None), f
            def release(self): Cap.released = True

        class Det:
            def __init__(self, **kw): self.hands = list(hands)
            def findHands(self, img, draw=True, flipType=True):
                pts = self.hands.pop(0) if self.hands else None
                return ([{"lmList": pts}] if pts else []), img

        shown = []
        self.asked = asked = []
        key_iter = iter(keys)
        vis_iter = iter(visible)

        def window_property(*a):
            value = next(vis_iter, 1)
            if isinstance(value, Exception):
                raise value
            return value

        with mock.patch.object(mr.cv2, "VideoCapture", Cap), \
             mock.patch.object(htm, "HandDetector", Det), \
             mock.patch.object(mr.cv2, "imshow", lambda name, img: shown.append(img)), \
             mock.patch.object(mr.cv2, "waitKey", lambda ms: next(key_iter, -1)), \
             mock.patch.object(mr.cv2, "getWindowProperty", window_property), \
             mock.patch.object(mr.cv2, "destroyAllWindows", lambda: None):
            code = mr.main(list(argv))
        return code, shown, Cap.released

    def test_pinch_then_quit_with_q(self):
        frame = np.full((720, 1280, 3), 80, np.uint8)
        hands = [hand((150, 150), (152, 150)), hand((640, 500), (642, 500)), None]
        code, shown, released = self.run_main([frame] * 3, [-1, -1, ord("q")], hands)
        self.assertEqual((code, len(shown), released), (0, 3, True))
        # 둘째 프레임에서 상자가 (640, 500)으로 옮겨져 그 자리 색이 바뀐다
        self.assertFalse((shown[1][500, 640] == shown[0][500, 640]).all())

    def test_camera_stops_sending_frames(self):
        code, shown, released = self.run_main([], [], [])
        self.assertEqual((code, released), (1, True))

    def test_closing_window_with_x(self):
        frame = np.full((720, 1280, 3), 80, np.uint8)
        code, shown, released = self.run_main([frame] * 5, [], [], visible=[1, 1, 0])
        self.assertEqual((code, len(shown), released), (0, 3, True))

    def test_closing_window_when_opencv_raises(self):
        # OpenCV 5.1(리눅스 Qt)은 창이 닫힌 뒤 상태를 물으면 0 대신 cv2.error를 낸다
        frame = np.full((720, 1280, 3), 80, np.uint8)
        gone = mr.cv2.error("NULL guiReceiver (please create a window)")
        for visible, count in (([1, 1, gone], 3), ([gone], 1)):
            code, shown, released = self.run_main([frame] * 5, [], [], visible=visible)
            self.assertEqual((code, len(shown), released), (0, count, True))

    def test_camera_that_does_not_open(self):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code, shown, released = self.run_main([], [], [], opened=False)
        self.assertEqual((code, shown, released), (1, [], True))
        self.assertIn("--camera 1", said.getvalue())

    def test_no_model_ends_with_code_1_and_releases_camera(self):
        with mock.patch.object(mr, "make_detector", lambda: None):
            code, shown, released = self.run_main([np.zeros((480, 640, 3), np.uint8)], [], [])
        self.assertEqual((code, shown, released), (1, [], True))

    def test_asks_camera_for_requested_size(self):
        self.run_main([], [], [], argv=["--width", "800", "--height", "600"])
        self.assertEqual(self.asked, [(mr.cv2.CAP_PROP_FRAME_WIDTH, 800), (mr.cv2.CAP_PROP_FRAME_HEIGHT, 600)])

    def test_picture_is_mirrored(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:, :320] = 200                            # 카메라 그림의 왼쪽이 밝으면
        _, shown, _ = self.run_main([frame], [ord("q")], [])
        self.assertEqual((shown[0][350, 20].max(), shown[0][350, 620].min()), (0, 200))     # 화면은 오른쪽이 밝다

    def test_opencv_without_window_state_keeps_running(self):
        # 일부 OpenCV는 창 상태를 -1로만 알려 준다. 그래도 첫 프레임에서 끝나면 안 된다.
        frame = np.full((720, 1280, 3), 80, np.uint8)
        code, shown, released = self.run_main([frame] * 4, [-1, -1, -1, 27], [], visible=[-1] * 4)
        self.assertEqual((code, len(shown), released), (0, 4, True))


if __name__ == "__main__":
    unittest.main()
