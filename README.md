# 1. Установите пакеты
pip install playwright opencv-python numpy pillow pytesseract

# 2. Установите браузеры для Playwright
playwright install chromium

# 3. (Опционально) Установите Tesseract OCR для распознавания текста
# Скачать: https://github.com/UB-Mannheim/tesseract/wiki
# После установки добавьте путь к tesseract.exe в PATH или укажите:
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
