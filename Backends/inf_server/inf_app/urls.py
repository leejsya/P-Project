from django.urls import path
from .views import ResultListCreateView, ResultDetailView

urlpatterns = [
    path("results/", ResultListCreateView.as_view(), name='result_list'),
    path("results/<int:pk>/", ResultDetailView.as_view(), name="result_detail"),
]
