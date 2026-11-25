from .inference import model, preprocess, device
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from PIL import Image
from io import BytesIO
from pathlib import Path
from django.core.files.base import ContentFile
from matplotlib import colormaps
import numpy as np

'''
    1. 모델을 eval() 모드로 변경
    2. target_layers를 지정
    3. CAM 객체 생성
    4. cam() 호출 -> (B, H, W) 크기의 0~1 범위의 numpy 히트맵 반환
'''

def generate_cam(image_file):

    image = Image.open(image_file).convert('L')
    # (3, 224, 224) -> (1, 3, 224, 224)
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    model.eval()
    # avgpool 전 layer4의 마지막 블록 (1, 512, 7, 7)
    target_layers = [model.layer4[-1]]

    # 요청마다 target_layers에 hook 등록
    with GradCAM(
        model=model,
        target_layers=target_layers
    ) as cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            # BinaryClassifierOutputTarget(1) : 모델 출력 logit tensor
            # class1을 기준으로 마지막 conv 출력에 대한 gradient를 계산
            targets=[BinaryClassifierOutputTarget(1)]
        )[0]  # (1, 224, 224) -> (224, 224)

    # 0~1 값의 (224, 224) 배열 -> 0~1 값의 (224, 224, 4) 배열
    # (R, G, B, A)
    heatmap = colormaps['jet'](grayscale_cam)[:, :, :3] # 마지막 A는 버림 -> (224, 224, 3)
    # 0 ~ 255값의 uint8로 변경
    heatmap = (heatmap * 255).astype(np.uint8)

    # buffer 생성
    buffer = BytesIO()
    # uint8 배열 (224, 224, 3) -> PIL 이미지
    # PNG 형식으로 buffer(메모리)에 저장
    Image.fromarray(heatmap).save(buffer, format='PNG')

    # 입력 이미지 파일 이름 가져오기
    img_name = Path(image_file.name).stem
    # .getvalue() : buffer에 기록된 PNG파일의 바이트 데이터를 꺼냄.
    # ContentFile() : 바이트 데이터를 Django 파일 객체로 감싸기.
    # name : 파일 이름
    # 업로드된 원본 파일명(확장자 제외) + "_heatmap.png"
    # 예: benign_1.png -> benign_1_heatmap.png
    return ContentFile(buffer.getvalue(), name=f"{img_name}_heatmap.png")

