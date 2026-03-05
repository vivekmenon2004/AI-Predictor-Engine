from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('slr/', views.slr, name='slr'),
    path('mlr/', views.mlr, name='mlr'),
    path('logistic/', views.logistic, name='logistic'),
    path('knn/', views.knn, name='knn'),
    path('polynomial/', views.polynomial, name='polynomial'),
]
