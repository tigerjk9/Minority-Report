"""카메라 없이 도는 테스트: python -m unittest discover tests"""
import contextlib
import importlib.util
import io
import pathlib
import random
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


def real_hand(x, y, gap, size=100):
    """손 크기를 아는 손: 검지 끝이 (x, y), 중지 끝은 손 크기의 gap배만큼 떨어져 있다."""
    return mr.Hand(((x, y), (x + round(gap * size), y)), size)


CLOSE, OPEN = 0.28, 0.6     # 붙인 손, 벌린 손(손 크기에 대한 비율)


class PinchRatio(unittest.TestCase):
    def test_hand_size_uses_wrist_to_middle_knuckle(self):
        pts = hand((300, 200), (310, 205))
        pts[0], pts[9] = [100, 300, 0], [100, 210, 0]
        self.assertEqual(mr.hand_size(pts), 90)
        pts[5], pts[17] = [80, 200, 0], [200, 200, 0]      # 손이 카메라 쪽으로 누우면 손바닥 너비를 쓴다
        self.assertEqual(mr.hand_size(pts), 120)
        for det in (NewDetector(pts), OldDetector(pts)):
            self.assertEqual(mr.find_hands(det, FingerTips.img)[0], [(((300, 200), (310, 205)), 120)])

    def test_same_gesture_same_answer_near_and_far(self):
        for size in (30, 60, 120, 240):
            for gap, start, keep in ((0.28, True, True), (0.42, False, True), (0.56, False, False)):
                tips = real_hand(0, 0, gap, size).tips
                self.assertEqual((mr.is_pinching(tips, size), mr.is_pinching(tips, size, True)), (start, keep), (size, gap))

    def test_unknown_size_falls_back_to_pixels(self):
        self.assertIsNone(mr.hand_size(hand((1, 1), (2, 2))))
        self.assertIsNone(mr.hand_size([[0, 0]] * 13))
        for gap, start, keep in ((28, True, True), (35, False, True), (50, False, False)):
            tips = ((0, 0), (gap, 0))
            self.assertEqual((mr.is_pinching(tips), mr.is_pinching(tips, None, True)), (start, keep), gap)

    def test_shaky_fingers_keep_holding(self):
        rng = random.Random(1)
        rects = [mr.DragRect([150, 150])]
        g = mr.step(rects, real_hand(150, 150, 0.3).tips, None, 100)
        for i in range(300):
            tips = real_hand(150 + i, 150, 0.3 + rng.gauss(0, 0.04)).tips
            g = mr.step(rects, tips, g, 100)
            self.assertIsNotNone(g, i)

    def test_box_keeps_the_spot_where_it_was_grabbed(self):
        rects = [mr.DragRect([150, 150])]
        g = mr.step(rects, ((220, 90), (222, 90)), None)
        self.assertEqual(g.posCenter, [150, 150])          # 잡는 순간 튀지 않는다
        mr.step(rects, ((320, 190), (322, 190)), g)
        self.assertEqual(g.posCenter, [250, 250])


class GamePlay(unittest.TestCase):
    def game(self, size=(1280, 720), **kw):
        random.seed(5)
        return mr.Game(*size, **kw)

    def box(self, game, number):
        return next(r for r in game.rects if r.number == number)

    def carry(self, game, start, end, gap=CLOSE, frames=12, others=(), now=0):
        for i in range(frames + 1):
            x, y = (round(a + (b - a) * i / frames) for a, b in zip(start, end))
            game.update([*others, real_hand(x, y, gap)], now)

    def put(self, game, number, now=0):
        target = game.slots[number - 1].posCenter
        self.carry(game, self.box(game, number).posCenter, target, now=now)
        game.update([real_hand(*target, OPEN)], now)
        for _ in range(mr.GRACE_FRAMES + 1):
            game.update([], now)

    def test_everything_is_visible_and_apart_at_common_sizes(self):
        for size in ((640, 480), (1280, 720), (1400, 1000), (1920, 1080), (320, 240)):
            game = self.game(size)
            spots = [(r.posCenter, r.size) for r in game.rects + game.slots]
            self.assertEqual(len(spots), 10)
            for i, ((x, y), (w, h)) in enumerate(spots):
                self.assertEqual(mr.clamp([x, y], (w, h), game.area), [x, y], size)
                for (x2, y2), _ in spots[:i]:
                    self.assertTrue(abs(x - x2) > w or abs(y - y2) > h, (size, x, y, x2, y2))
            self.assertLess(game.slot_y, size[1] * 0.55)   # 손목까지 화면에 들어올 만큼 위쪽

    def test_shuffle_never_starts_solved(self):
        for seed in range(50):
            random.seed(seed)
            game = mr.Game(1280, 720)
            self.assertEqual(sorted(r.number for r in game.rects), [1, 2, 3, 4, 5])
            self.assertFalse([1 for r, s in zip(game.rects, game.slots) if r.number == s.number])

    def test_box_stays_inside_the_screen(self):
        game = self.game()
        box = self.box(game, 1)
        self.carry(game, box.posCenter, (1279, 719))
        self.assertIs(game.grabbed, box)
        self.assertEqual(mr.clamp(box.posCenter, box.size, game.area), box.posCenter)

    def test_near_slot_snaps_far_or_wrong_slot_does_not(self):
        game = self.game()
        box, slot = self.box(game, 2), game.slots[1]
        for dx, target, locked in ((game.side, slot, False), (0, game.slots[3], False), (game.side // 3, slot, True)):
            end = target.posCenter[0] + dx, target.posCenter[1]
            self.carry(game, box.posCenter, end)
            game.update([real_hand(*end, OPEN)], 0)
            self.assertIsNone(game.grabbed)
            self.assertEqual((box.locked, box.posCenter), (locked, list(slot.posCenter if locked else end)))
        self.carry(game, slot.posCenter, (640, 600))        # 붙은 상자는 다시 잡히지 않는다
        self.assertEqual(box.posCenter, slot.posCenter)

    def test_fill_all_then_message_then_new_round(self):
        for size in ((640, 480), (1280, 720)):
            game = self.game(size)
            for n in (3, 1, 5, 2, 4):
                self.assertIsNone(game.done_at)
                self.put(game, n, now=10)
            self.assertEqual((game.done_at, game.message()), (10, mr.TEXT["next"]))
            game.update([], 10 + mr.DONE_SECONDS - 0.1)
            self.assertTrue(all(r.locked for r in game.rects))
            game.update([], 10 + mr.DONE_SECONDS)
            self.assertFalse(any(r.locked for r in game.rects))
            self.assertIsNone(game.done_at)

    def test_free_mode_has_no_slots(self):
        game = self.game(free=True)
        box = game.rects[0]
        self.carry(game, box.posCenter, (640, 500))
        self.assertEqual((game.slots, box.posCenter, box.number), ([], [640, 500], None))
        game.reset()
        self.assertEqual([r.posCenter for r in game.rects], [[x, game.box_y] for x in game.xs])

    def test_short_loss_keeps_box_in_place_long_loss_drops_it(self):
        game = self.game()
        box = self.box(game, 1)
        self.carry(game, box.posCenter, (640, 560))
        for _ in range(mr.GRACE_FRAMES):
            game.update([], 0)
            self.assertIs(game.grabbed, box)
            self.assertEqual(box.posCenter, [640, 560])
        game.update([real_hand(1040, 560, CLOSE)], 0)       # 빨리 움직여 손 크기 4배 떨어진 곳에서 다시 보여도 이어진다
        self.assertEqual((game.grabbed, box.posCenter), (box, [1040, 560]))
        for _ in range(mr.GRACE_FRAMES + 1):
            game.update([], 0)
        self.assertEqual((game.grabbed, box.posCenter), (None, [1040, 560]))

    def test_open_hand_does_not_block_another_person(self):
        game = self.game()
        box = self.box(game, 1)
        self.carry(game, box.posCenter, (640, 560), others=[real_hand(100, 600, OPEN)])
        self.assertEqual((game.grabbed, box.posCenter), (box, [640, 560]))

    def test_box_does_not_jump_to_another_hand(self):
        for other_x in (900, 520):                          # 멀리 있는 손, 바로 옆에 있는 손
            game = self.game()
            box = self.box(game, 1)
            other = real_hand(other_x, 560, CLOSE)
            self.carry(game, box.posCenter, (400, 560), others=[other])
            for _ in range(mr.GRACE_FRAMES + 3):
                game.update([other], 0)                     # 잡고 있던 손만 화면 밖으로 나감
                self.assertEqual(box.posCenter, [400, 560])
        game = self.game()                                  # 손이 사라진 순간 먼 곳에 새 손이 나타남
        box = self.box(game, 1)
        self.carry(game, box.posCenter, (400, 560))
        game.update([real_hand(1000, 560, CLOSE)], 0)
        self.assertEqual(box.posCenter, [400, 560])

    def test_order_of_hands_does_not_matter(self):
        game = self.game()
        box = self.box(game, 1)
        other = real_hand(900, 560, CLOSE)
        self.carry(game, box.posCenter, (400, 560), others=[other])
        game.update([real_hand(420, 560, CLOSE), other], 0)
        self.assertEqual(box.posCenter, [420, 560])


    def test_one_hand_found_twice_is_one_hand(self):
        game = self.game()
        box = self.box(game, 1)
        self.carry(game, box.posCenter, (400, 560))
        game.update([real_hand(405, 560, CLOSE), real_hand(415, 565, CLOSE)], 0)
        self.assertEqual(len(game.tracks), 1)
        for x in range(440, 1000, 40):                      # 겹친 손이 사라져도 이어서 끌린다
            game.update([real_hand(x, 565, CLOSE)], 0)
            self.assertEqual(box.posCenter, [x, 565])


def luminance(color):
    b, g, r = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in np.array(color) / 255)
    return 0.0722 * b + 0.7152 * g + 0.2126 * r


class Look(unittest.TestCase):
    def test_boxes_stand_out_on_any_wall(self):
        for wall in range(256):
            img = np.full((300, 600, 3), wall, np.uint8)
            rects = [mr.DragRect([120, 150], number=1), mr.DragRect([420, 150], number=2)]
            out = mr.draw(img, rects, rects[1])
            base = luminance([wall] * 3)
            for cx in (120, 420):
                inside = out[80, cx].astype(int)
                self.assertGreaterEqual(abs(inside - wall).max(), 50, wall)
                self.assertGreater(np.ptp(inside), 60, wall)        # 벽은 무채색, 상자는 색이 있다
                edge = [luminance(out[y, cx]) for y in range(50, 60)]
                contrast = max((max(e, base) + 0.05) / (min(e, base) + 0.05) for e in edge)
                self.assertGreaterEqual(contrast, 3, wall)

    def test_pinched_tips_change_shape_not_only_color(self):
        shapes = []
        for pinched in (False, True):
            img = np.full((720, 1280, 3), 128, np.uint8)
            mr.draw_tips(img, ((300, 300), (420, 300)), pinched)
            shapes.append((img != 128).any(axis=2))
        self.assertFalse(shapes[0][300, 300])                       # 떨어짐: 속이 빈 고리 둘
        self.assertTrue(shapes[0][280:320, 400:440].any())
        self.assertTrue(shapes[1][300, 300])                        # 붙임: 속이 찬 마름모 하나
        self.assertFalse(shapes[1][280:320, 400:440].any())

    def test_font_has_every_letter_on_screen(self):
        font = mr.load_font(40)
        self.assertIsNotNone(font)
        missing = bytes(font.getmask("\uffff"))
        for letter in set("".join(mr.TEXT.values()) + "12345") - set(" {}"):
            self.assertNotEqual(bytes(font.getmask(letter)), missing, letter)

    def test_guides_fit_the_screen(self):
        for width in (320, 640, 1280):
            for text in mr.TEXT.values():
                tile = mr.banner_tile(text.format(5), width, max(24, width * 9 // 200))
                self.assertLessEqual(tile[0].shape[1], width)
                self.assertFalse((tile[0][:, :3] > 100 * 256).any(), text)      # 글자가 가장자리에 닿지 않는다

    def test_works_without_font(self):
        def clear():
            for cached in (mr.load_font, mr.box_tile, mr.banner_tile):
                cached.cache_clear()
        self.addCleanup(clear)
        clear()
        with mock.patch.object(mr, "FONT", pathlib.Path("없는-글꼴.ttf")):
            game = mr.Game(640, 480)
            img = np.full((480, 640, 3), 100, np.uint8)
            out = mr.render(img, game)
            self.assertIsNone(mr.banner_tile(mr.TEXT["idle"], 640, 38))
            box = game.rects[0].posCenter
            part = out[box[1] - 20:box[1] + 20, box[0] - 20:box[0] + 20]
            self.assertTrue((part == 255).all(axis=2).any())        # 번호는 그대로 보인다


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

    def test_layout_follows_real_frame_size(self):
        frame = np.full((480, 640, 3), 80, np.uint8)    # 1400x1000을 청해도 640x480이 온 경우
        _, shown, _ = self.run_main([frame], [ord("q")], [])
        _, side, xs, box_y, _ = mr.layout(640, 480)
        for x in xs:
            self.assertGreater(np.ptp(shown[0][box_y - side // 3, x - side // 3].astype(int)), 60)

    def test_r_puts_boxes_back(self):
        frame = np.full((720, 1280, 3), 80, np.uint8)
        hands = [hand((150, 150), (152, 150)), hand((640, 500), (642, 500))]
        _, shown, _ = self.run_main([frame] * 4, [-1, ord("r"), -1, ord("q")], hands, argv=["--free"])
        self.assertFalse((shown[1] == shown[0]).all())
        self.assertTrue((shown[3][60:] == self.run_main([frame], [ord("q")], [], argv=["--free"])[1][0][60:]).all())

    def test_opencv_without_window_state_keeps_running(self):
        # 일부 OpenCV는 창 상태를 -1로만 알려 준다. 그래도 첫 프레임에서 끝나면 안 된다.
        frame = np.full((720, 1280, 3), 80, np.uint8)
        code, shown, released = self.run_main([frame] * 4, [-1, -1, -1, 27], [], visible=[-1] * 4)
        self.assertEqual((code, len(shown), released), (0, 4, True))


if __name__ == "__main__":
    unittest.main()
