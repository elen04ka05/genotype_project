
from ml.predict import AscochytaPredictor

print("Загружаю модель...")

predictor = AscochytaPredictor()

print("Модель успешно загружена!")
print("Устройство:", predictor.device)
print("Размер словаря:", predictor.vocab_size)
print("Длина последовательности:", predictor.max_seq_len)
