# 베이스 이미지
FROM python:3.12-slim

# 환경변수
# PYTHONDONTWRITEBYTECODE=1 : __pycache__와 .pyc 파일을 만들지 않음
# PYTHONUNBUFFERED=1 : log를 버퍼에 모으지 않고 바로 출력 
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 리눅스 시스템 라이브러리 설치
# libgl1, libglib2.0-0 : grad-cam에서 OpenCV가 필요로 하는 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 작업 폴더 지정
WORKDIR /app

# requirements.txt 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 나머지 코드 전부 복사 (inf_server/ 내용을 컨테이너 내의 /app으로)
COPY . .

# 8000번 포트 사용
EXPOSE 8000
# 컨테이너 시작 시 실행되는 명령(migrate & runserver)
CMD ["sh", "-c", "python manage.py migrate && python manage.py runserver 0.0.0.0:8000"]