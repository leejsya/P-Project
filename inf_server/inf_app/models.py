from django.db import models

# Create your models here.

# 결과 저장 형태
class ResultModel(models.Model):
    # 입력 이미지 저장 필드
    image = models.ImageField(upload_to="results/%Y/%m/%d/")
    # 추론 결과(malignant prob) 저장 필드
    malignant_prob = models.FloatField()
    # 생성 시각(자동 생성) 저장 필드
    created_time = models.DateTimeField(auto_now_add=True)
    # 히트맵 이미지 저장 필드
    heatmap = models.ImageField(upload_to="heatmap/%Y/%m/%d", null=True, blank=True)
    
    # 생성 시각을 기준으로 정렬
    class Meta:
        ordering = ['-created_time']

    # id를 통해 instance 접근 가능
    def __str__(self):
        return f"{self.id}"