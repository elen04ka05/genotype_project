
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request

from ml.predict import AscochytaPredictor
from ml.data_loader import parse_sequences

from ml.biological_analysis import (
    analyze_sample,
    calculate_analysis_summary
)


app = FastAPI(title="Ascochyta ML")

templates = Jinja2Templates(directory="templates")

# Временное хранилище результатов анализов
analyses = {}

# Загружаем модель один раз при запуске сервера
predictor = AscochytaPredictor()


def calculate_confusion_matrix(results):
    matrix = [[0] * 4 for _ in range(4)]

    for result in results:
        true_class = result["true_class"]
        predicted_class = result["predicted_class"]

        matrix[true_class][predicted_class] += 1

    return matrix

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="mockup-01-welcome.html",
        context={}
    )


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Пожалуйста, загрузите CSV-файл."
        )

    content = await file.read()

    try:
        sequences = parse_sequences(
            content=content,
            max_seq_len=predictor.max_seq_len,
            vocab_size=predictor.vocab_size,
        )

        results = predictor.predict(sequences)

        for sequence, result in zip(sequences, results):
            metrics = analyze_sample(
                sequence=sequence,
                probabilities=result["probabilities"]
            )
            result.update(metrics)

        quality_metrics = predictor.compute_metrics(results)
        roc_data = predictor.compute_roc_auc(results)

        confusion_matrix = calculate_confusion_matrix(results)
        analysis_summary = calculate_analysis_summary(results)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    analysis_id = str(uuid4())

    # Считаем количество предсказаний каждого класса
    class_counts = {
        class_id: sum(
            1 for result in results
            if result["predicted_class"] == class_id
        )
        for class_id in range(4)
    }

    # Считаем долю каждого класса в процентах
    class_percentages = {
        class_id: round(count / len(results) * 100, 2)
        for class_id, count in class_counts.items()
    }
    top_20_results = sorted(
        results,
        key = lambda result: result["prediction_confidence"],
        reverse=True
    )[:20]
    analyses[analysis_id] = {
        "total_samples": len(results),
        "results": results,
        "top_20_results": top_20_results,
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "confusion_matrix": confusion_matrix,
        "analysis_summary": analysis_summary,
        "quality_metrics": quality_metrics,
        "roc_data": roc_data,
    }

    return {
        "analysis_id": analysis_id,
        "total_samples": len(results),
        "results": results
    }


@app.get("/results/{analysis_id}", response_class=HTMLResponse)
async def show_results(request: Request, analysis_id: str):
    analysis = analyses.get(analysis_id)

    if analysis is None:
        raise HTTPException(
            status_code=404,
            detail="Результаты анализа не найдены."
        )

    return templates.TemplateResponse(
        request=request,
        name="mockup-03-results.html",
        context={
            "analysis": analysis,
            "request": request
        }
    )


@app.get("/intermediate/{analysis_id}", response_class=HTMLResponse)
async def show_intermediate(request: Request, analysis_id: str):
    analysis = analyses.get(analysis_id)

    if analysis is None:
        raise HTTPException(
            status_code=404,
            detail="Результаты анализа не найдены."
        )

    #print("roc_data:", analysis.get("roc_data"))
    #print("quality_metrics:", analysis.get("quality_metrics"))
    return templates.TemplateResponse(
        request=request,
        name="mockup-02-intermediate.html",
        context={
            "request": request,
            "analysis": analysis,
            "analysis_id": analysis_id
        }
    )
