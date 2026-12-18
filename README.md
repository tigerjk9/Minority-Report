# Minority-Report

파이썬으로 제작한 마이너리티 리포트 증강현실입니다.
웹캠 앞에서 **검지와 중지를 붙이면** 화면 위 보라색 상자를 잡아 옮길 수 있어요. 손가락을 떼면 놓아요.

## 준비

파이썬 3.9 이상과 웹캠이 필요해요. mediapipe가 지원하는 파이썬 버전인지 먼저 확인하세요.

```bash
pip install -r requirements.txt
```

처음 실행할 때 cvzone이 손 인식 모델 파일(`hand_landmarker.task`)을 실행한 폴더에 내려받아요.

## 실행

```bash
python "Minority Report.py"
```

- 끝내기: 화면에서 `q` 또는 `Esc`를 누르거나 창을 닫아요.
- 다른 카메라 쓰기: `python "Minority Report.py" --camera 1`
- 해상도 바꾸기: `python "Minority Report.py" --width 1280 --height 720`

## 쓰는 법

- 상자 위에서 검지와 중지 끝을 붙이면(약 30픽셀 안) 그 상자를 잡아요. 잡은 상자는 초록색이 돼요.
- 상자가 겹쳐 있으면 맨 위 상자 하나만 잡혀요.
- 잘 안 잡히면 손을 화면 가운데로 가져오고 밝은 곳에서 해 보세요. 붙었다고 보는 거리는 파일 위쪽의 `PINCH_PX`로 바꿀 수 있어요.

## 테스트

카메라 없이 도는 테스트예요.

```bash
python -m unittest discover tests
```

## 참고

- 손 인식은 [cvzone](https://github.com/cvzone/cvzone)의 HandDetector(mediapipe)를 써요. cvzone 1.4 이하와 1.5 이상을 둘 다 지원해요.
- 영상은 컴퓨터 안에서만 처리하고 저장하거나 보내지 않아요.
