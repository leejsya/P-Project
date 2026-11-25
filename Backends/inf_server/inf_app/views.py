from rest_framework import generics, status
from rest_framework.response import Response

from .serializers import ResultSerializer, UploadSerializer
from .models import ResultModel
from .ML_serve.inference import predict
from .ML_serve.cam import generate_cam

# Create your views here.

# 결과 목록 조회(GET) + 이미지 업로드 및 추론(POST) View
class ResultListCreateView(generics.ListCreateAPIView):
    queryset = ResultModel.objects.order_by('-created_time')
    serializer_class = ResultSerializer

    def create(self, request, *args, **kwargs):
        # 업로드 이미지 검증
        upload = UploadSerializer(data=request.data)
        upload.is_valid(raise_exception=True)
        image = upload.validated_data['image']

        # 추론
        malignant_prob = predict(image)
        image.seek(0)
        heatmap_img = generate_cam(image)
        image.seek(0)

        # 추론 결과를 바로 저장
        result = ResultModel.objects.create(
            image=image,
            malignant_prob=malignant_prob,
            heatmap=heatmap_img,
        )
        data = ResultSerializer(result, context={"request":request}).data
        return Response(data, status=status.HTTP_201_CREATED)
    

# 개별결과조회(GET) + 결과삭제(DELETE) View
class ResultDetailView(generics.RetrieveDestroyAPIView):
    queryset = ResultModel.objects.all()
    serializer_class = ResultSerializer

    def perform_destroy(self, instance):
        # media image 파일 삭제
        instance.image.delete(save=False)
        # heatmap image 삭제
        if instance.heatmap:
            instance.heatmap.delete(save=False)
        # DB 레코드 삭제
        instance.delete()