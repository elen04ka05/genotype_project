import math

PAD_ID = 0
MASK_ID = 22777
NUM_CLASSES = 4

def calculate_sequence_metrics(sequence):
    """
    Рассчитывает количество PAD и MASK и долю маскирования.
    """

    pad_count = sum(1 for token in sequence if token == PAD_ID)
    mask_count = sum(1 for token in sequence if token == MASK_ID)

    # Все позиции, кроме PAD, считаются частью исходной последовательности.
    effective_length = len(sequence) - pad_count

    mask_percent = (
        mask_count / effective_length * 100
        if effective_length > 0
        else 0.0
    )

    return {
        "mask_count": mask_count,
        "pad_count": pad_count,
        "effective_sequence_length": effective_length,
        "mask_percent": round(mask_percent, 2)
    }

def calculate_prediction_metrics(probabilities):
    """
    Рассчитывает уверенность модели и энтропию предсказания.
    """

    if len(probabilities) != NUM_CLASSES:
        raise ValueError(
            f"Ожидалось {NUM_CLASSES} вероятности, "
            f"получено {len(probabilities)}."
        )

    probabilities = [float(p) for p in probabilities]

    if any(not math.isfinite(p) or p < 0 for p in probabilities):
        raise ValueError("Некорректные значения вероятностей.")

    total = sum(probabilities)

    if total <= 0:
        raise ValueError("Сумма вероятностей должна быть больше нуля.")

    # Нормализация на случай округления вероятностей.
    probabilities = [p / total for p in probabilities]

    confidence = max(probabilities)

    entropy = -sum(
        p * math.log(p)
        for p in probabilities
        if p > 0
    )

    max_entropy = math.log(NUM_CLASSES)
    normalized_entropy = entropy / max_entropy

    return {
        "prediction_confidence": round(confidence * 100, 2),
        "prediction_entropy": round(entropy, 4),
        "normalized_entropy": round(normalized_entropy, 4)
    }

def analyze_sample(sequence, probabilities):
    """
    Объединяет показатели последовательности и предсказания.
    """

    sequence_metrics = calculate_sequence_metrics(sequence)
    prediction_metrics = calculate_prediction_metrics(probabilities)

    return {
        **sequence_metrics,
        **prediction_metrics
    }

def calculate_analysis_summary(results):
    """
    Рассчитывает общую статистику по всем образцам.
    """

    if not results:
        return {}

    total = len(results)

    return {
        "mean_confidence": round(
            sum(r["prediction_confidence"] for r in results) / total,
            2
        ),
        "mean_entropy": round(
            sum(r["normalized_entropy"] for r in results) / total,
            4
        ),
        "mean_mask_percent": round(
            sum(r["mask_percent"] for r in results) / total,
            2
        ),
        "total_masked_tokens": sum(
            r["mask_count"] for r in results
        ),
        "total_pad_tokens": sum(
            r["pad_count"] for r in results
        )
    }