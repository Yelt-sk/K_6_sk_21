"""Предобработка фото перед распознаванием: контраст, наклон, размер.

Борьба с типовыми дефектами из ТЗ: блики, тени, наклон, слабый контраст.
Заодно измеряем качество исходника — размытое/маленькое/блёклое фото
резко повышает шанс ошибки распознавания, и об этом надо предупредить.
"""

from __future__ import annotations

import cv2
import numpy as np

_MAX_SIDE = 1600


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Выравнивает небольшой наклон страницы (до ~15°) по тексту."""
    inverted = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(inverted > 0))
    if len(coords) < 100:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle > 45:
        angle -= 90
    if abs(angle) < 0.5 or abs(angle) > 15:  # не трогаем ровные и «подозрительные»
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _assess_quality(gray: np.ndarray) -> dict:
    """Оценка качества исходного фото: penalty 0–30 и причины для отчёта."""
    penalty = 0
    warnings = []

    min_side = min(gray.shape)
    if min_side < 500:
        penalty += 15
        warnings.append(f"низкое разрешение ({min_side}px по меньшей стороне)")
    elif min_side < 800:
        penalty += 8
        warnings.append("разрешение ниже рекомендуемого")

    # размытость: дисперсия Лапласиана (классическая метрика фокуса)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur < 60:
        penalty += 15
        warnings.append("фото размытое — переснимите с фокусом на текст")
    elif blur < 120:
        penalty += 7
        warnings.append("фото слегка не в фокусе")

    # контраст: стандартное отклонение яркости
    if float(gray.std()) < 35:
        penalty += 8
        warnings.append("слабый контраст (тень или засветка)")

    return {"penalty": min(penalty, 30), "warnings": warnings,
            "blur": round(float(blur), 1), "min_side": int(min_side)}


def prepare_photo(image_bytes: bytes) -> tuple[bytes, dict]:
    """JPEG/PNG -> (подготовленный JPEG, метрики качества исходника)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return image_bytes, {"penalty": 20,
                             "warnings": ["не удалось разобрать файл изображения"]}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    quality = _assess_quality(gray)

    # выравнивание освещения (тени/блики): вычитаем размытый фон
    background = cv2.medianBlur(gray, 31)
    gray = cv2.divide(gray, background, scale=255)

    # локальный контраст
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = _deskew(gray)

    h, w = gray.shape
    scale = _MAX_SIDE / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return (encoded.tobytes() if ok else image_bytes), quality
