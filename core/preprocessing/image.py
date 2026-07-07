"""Предобработка фото перед распознаванием: контраст, наклон, размер.

Борьба с типовыми дефектами из ТЗ: блики, тени, наклон, слабый контраст.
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


def prepare_photo(image_bytes: bytes) -> bytes:
    """JPEG/PNG -> подготовленный JPEG (grayscale, CLAHE, deskew, resize)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return image_bytes  # не картинка/битый файл — отдаём как есть

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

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
    return encoded.tobytes() if ok else image_bytes
