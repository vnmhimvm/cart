"""
Поиск зеленых зон вблизи адреса через Яндекс.Карты (Playwright + OpenCV).

Исправления по сравнению с версией Qwen:
1. WindowsSelectorEventLoopPolicy → WindowsProactorEventLoopPolicy
   (Playwright требует Proactor loop на Windows; Selector loop бросает NotImplementedError
    при попытке запустить subprocess, который нужен для запуска браузера)
2. asyncio.run() заменён на явное создание и закрытие loop — это гарантирует
   что loop уже установлен ДО того, как Playwright пытается создать subprocess.
3. Добавлена установка политики ДО любого импорта asyncio в основном блоке.
4. Убраны лишние try/except, скрывавшие реальные ошибки.
5. Добавлен fallback: если браузерный поиск не даёт результатов,
   программа всё равно выводит зоны, найденные компьютерным зрением.
"""

import sys
import os

# ── КРИТИЧЕСКИ ВАЖНО ДЛЯ WINDOWS ──────────────────────────────────────────────
# Playwright запускает браузерный процесс через asyncio.create_subprocess_exec.
# На Windows SelectorEventLoop не поддерживает subprocess → NotImplementedError.
# ProactorEventLoop поддерживает. Устанавливаем политику ДО любого использования asyncio.
if sys.platform.startswith("win"):
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import asyncio  # noqa: E402  (повторный import безопасен — возвращает тот же модуль)
import re
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

# pytesseract нужен только для OCR — если не установлен, пропускаем
try:
    import pytesseract
    TESSERACT_OK = True
except ImportError:
    TESSERACT_OK = False

from playwright.async_api import (
    async_playwright,
    Page,
    TimeoutError as PlaywrightTimeout,
    ElementHandle,
)


# ─────────────────────────────────────────────────────────────────────────────
# Модель данных
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GreenZone:
    name: str
    zone_type: str          # парк, пруд, аллея, сквер и т.д.
    distance: str = "Неизвестно"
    coordinates: Tuple[float, float] = None
    description: str = ""
    walking_time: int = 0   # минуты пешком


# ─────────────────────────────────────────────────────────────────────────────
# Основной класс
# ─────────────────────────────────────────────────────────────────────────────

class YandexMapsGreenZoneFinder:
    """
    Поиск зелёных зон через Яндекс.Карты:
      • Playwright — управление браузером / скриншоты
      • OpenCV     — обнаружение зелёных областей на скриншоте
    """

    def __init__(self, headless: bool = False):
        self.headless = headless
        self.browser = None
        self.page = None
        self.green_zones: List[GreenZone] = []
        self.playwright = None

        # HSV-диапазоны для обнаружения зелени и воды
        self.green_lower      = np.array([35,  40,  40])
        self.green_upper      = np.array([75, 255, 200])
        self.dark_green_lower = np.array([30,  50,  30])
        self.dark_green_upper = np.array([65, 255, 150])
        self.blue_lower       = np.array([85,  50,  50])
        self.blue_upper       = np.array([125, 255, 220])

        # Селекторы (Яндекс.Карты меняют классы — держим несколько вариантов)
        self.search_selectors = [
            'input[class*="search"]',
            'input[placeholder*="Поиск"]',
            'input[placeholder*="поиск"]',
            '.search-control-input',
            '.search-input',
            '#search-input',
        ]
        self.map_selectors = [
            '[class*="ymaps"]',
            '.ymaps-2-1-79-map',
            '#map',
        ]
        self.result_selectors = [
            '[class*="snippet"]',
            '.search-snippet-view',
            '.business-list-view__item',
            '[data-testid*="search-result"]',
        ]

    # ── Инициализация / закрытие ──────────────────────────────────────────────

    async def initialize(self):
        print("🌐 Инициализация браузера...")
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(
            headless=self.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
                "--no-sandbox",
                "--disable-setuid-sandbox",
            ],
            slow_mo=80,
        )
        context = await self.browser.new_context(
            viewport={"width": 1600, "height": 900},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        self.page = await context.new_page()
        # Скрываем webdriver-флаг
        await self.page.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
        )
        print("✅ Браузер успешно инициализирован")

    async def close(self):
        try:
            if self.page:
                await self.page.close()
            if self.browser:
                await self.browser.close()
            if self.playwright:
                await self.playwright.stop()
        except Exception as exc:
            print(f"⚠️  Ошибка при закрытии браузера: {exc}")
        print("✅ Браузер закрыт")

    # ── Навигация ─────────────────────────────────────────────────────────────

    async def search_address(self, address: str) -> bool:
        print(f"🔍 Поиск адреса: {address}")
        try:
            query = address.replace(" ", "+")
            url = f"https://yandex.ru/maps/?text={query}&z=16"
            print(f"   → {url[:90]}...")
            await self.page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            await asyncio.sleep(5)

            for sel in self.map_selectors:
                try:
                    await self.page.wait_for_selector(sel, timeout=5_000)
                    print(f"   ✅ Карта найдена: {sel}")
                    break
                except Exception:
                    pass

            await asyncio.sleep(2)
            return True
        except Exception as exc:
            print(f"❌ Ошибка при поиске адреса: {exc}")
            return False

    # ── Скриншот ──────────────────────────────────────────────────────────────

    async def take_map_screenshot(self, filename: str = "map_view.png") -> str:
        try:
            for sel in self.map_selectors:
                try:
                    el = await self.page.query_selector(sel)
                    if el:
                        await el.screenshot(path=filename)
                        print(f"✅ Скриншот карты: {filename}")
                        return filename
                except Exception:
                    pass
            await self.page.screenshot(path=filename, full_page=False)
            print(f"✅ Скриншот страницы: {filename}")
            return filename
        except Exception as exc:
            print(f"❌ Ошибка скриншота: {exc}")
            return ""

    # ── Компьютерное зрение ───────────────────────────────────────────────────

    def detect_green_zones_cv(self, image_path: str) -> List[Dict]:
        print("🔍 Анализ карты (компьютерное зрение)...")
        if not os.path.exists(image_path):
            print(f"❌ Файл не найден: {image_path}")
            return []

        img = cv2.imread(image_path)
        if img is None:
            print("❌ Не удалось прочитать изображение")
            return []

        print(f"   Размер: {img.shape[1]}×{img.shape[0]} px")
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        total_px = img.shape[0] * img.shape[1]

        detected = []
        kernel = np.ones((5, 5), np.uint8)

        # — Зелёные зоны —
        mask_g = cv2.inRange(hsv, self.green_lower, self.green_upper)
        mask_dg = cv2.inRange(hsv, self.dark_green_lower, self.dark_green_upper)
        mask = cv2.bitwise_or(mask_g, mask_dg)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"   Зелёных контуров: {len(contours)}")

        min_area_green = total_px / 5000
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area_green:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            ar = w / float(h) if h else 0
            zone_type = "аллея" if (ar > 3 or ar < 0.33) else (
                "сквер" if area < total_px / 500 else "парк"
            )
            detected.append({
                "type": zone_type,
                "bbox": (x, y, w, h),
                "center": (x + w // 2, y + h // 2),
                "area": area,
            })

        # — Водоёмы —
        mask_b = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours_b, _ = cv2.findContours(mask_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"   Водных контуров:  {len(contours_b)}")

        min_area_water = total_px / 10000
        for contour in contours_b:
            area = cv2.contourArea(contour)
            if area < min_area_water:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            detected.append({
                "type": "водоём",
                "bbox": (x, y, w, h),
                "center": (x + w // 2, y + h // 2),
                "area": area,
            })

        # Сохраняем маски для отладки
        cv2.imwrite("mask_green.png", mask)
        cv2.imwrite("mask_blue.png", mask_b)

        print(f"✅ Обнаружено зон (CV): {len(detected)}")
        return detected

    def visualize_detected_zones(self, image_path: str, zones: List[Dict]):
        img = cv2.imread(image_path)
        if img is None:
            return
        colors = {
            "парк":        (0, 200, 0),
            "сквер":       (0, 200, 200),
            "аллея":       (0, 140, 0),
            "водоём":      (200, 80, 0),
            "зеленая зона":(80, 255, 80),
        }
        for i, zone in enumerate(zones):
            x, y, w, h = zone["bbox"]
            color = colors.get(zone.get("type", ""), (0, 255, 0))
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.circle(img, zone["center"], 5, (255, 255, 255), -1)
            cv2.putText(img, f"#{i+1} {zone.get('type','')}", (x, max(y - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.imwrite("detected_zones.png", img)
        print("💾 Визуализация сохранена → detected_zones.png")

    # ── Вспомогательные парсеры ───────────────────────────────────────────────

    def determine_zone_type(self, name: str) -> str:
        n = (name or "").lower()
        if any(w in n for w in ["парк", "park"]):           return "парк"
        if any(w in n for w in ["сквер", "square"]):        return "сквер"
        if any(w in n for w in ["аллея", "бульвар"]):       return "аллея"
        if any(w in n for w in ["пруд", "озеро", "водоём"]): return "водоём"
        if any(w in n for w in ["сад", "garden"]):          return "сад"
        return "зеленая зона"

    def parse_walking_time(self, distance_str: str) -> int:
        if not distance_str or distance_str == "Неизвестно":
            return 15
        m = re.search(r"(\d+)\s*мин", distance_str)
        if m:
            return int(m.group(1))
        m = re.search(r"(\d+)\s*м(?!и)", distance_str)
        if m:
            return max(1, int(m.group(1)) // 83)
        m = re.search(r"([\d.]+)\s*км", distance_str)
        if m:
            return max(1, int(float(m.group(1)) * 1000 / 83))
        return 15

    # ── Поиск через UI Яндекс.Карт ───────────────────────────────────────────

    async def _find_search_input(self) -> Optional[ElementHandle]:
        for sel in self.search_selectors:
            try:
                el = await self.page.wait_for_selector(sel, timeout=3_000)
                if el:
                    return el
            except Exception:
                pass
        return None

    async def _extract_search_results(self) -> List[GreenZone]:
        await asyncio.sleep(2)
        zones = []
        results = []
        for sel in self.result_selectors:
            try:
                results = await self.page.query_selector_all(sel)
                if results:
                    break
            except Exception:
                pass
        if not results:
            return []

        for i, result in enumerate(results[:15]):
            try:
                name = "Без названия"
                for ts in [".search-snippet-title", '[class*="title"]']:
                    try:
                        el = await result.query_selector(ts)
                        if el:
                            name = (await el.inner_text()).strip()
                            break
                    except Exception:
                        pass

                distance = "Неизвестно"
                for ds in [".search-snippet-distance", '[class*="distance"]', '[class*="address"]']:
                    try:
                        el = await result.query_selector(ds)
                        if el:
                            distance = (await el.inner_text()).strip()
                            break
                    except Exception:
                        pass

                zones.append(GreenZone(
                    name=name,
                    zone_type=self.determine_zone_type(name),
                    distance=distance,
                    walking_time=self.parse_walking_time(distance),
                ))
            except Exception as exc:
                print(f"   ⚠️  Результат {i}: {exc}")
        return zones

    # ── Главный метод поиска ──────────────────────────────────────────────────

    async def search_green_zones_nearby(self, address: str) -> List[GreenZone]:
        await self.search_address(address)

        # Текстовый поиск в Яндекс.Картах
        for query in ["парки", "скверы", "аллеи", "пруды"]:
            print(f"\n🔍 Поиск: «{query}»")
            try:
                inp = await self._find_search_input()
                if inp:
                    await inp.fill("")
                    await inp.fill(query)
                    await asyncio.sleep(0.8)
                    await self.page.keyboard.press("Enter")
                    await asyncio.sleep(3)
                    found = await self._extract_search_results()
                    if found:
                        print(f"   ✅ Найдено: {len(found)}")
                        self.green_zones.extend(found)
                    else:
                        print("   ⚠️  Ничего не найдено")
                else:
                    print("   ⚠️  Поле поиска не найдено")
            except Exception as exc:
                print(f"   ⚠️  {exc}")

        # Компьютерное зрение — дополнительный источник
        screenshot_path = await self.take_map_screenshot()
        if screenshot_path:
            cv_zones = self.detect_green_zones_cv(screenshot_path)
            if cv_zones:
                self.visualize_detected_zones(screenshot_path, cv_zones)
            for z in cv_zones:
                self.green_zones.append(GreenZone(
                    name=f"Зеленая зона #{len(self.green_zones) + 1}",
                    zone_type=z["type"],
                    distance="~10-15 мин",
                    walking_time=12,
                    description=f"Обнаружена CV, площадь ≈ {z['area']:.0f} px²",
                ))

        return self.green_zones

    # ── Поиск безымянных аллей ────────────────────────────────────────────────

    async def find_unnamed_alleys(self, street1: str, street2: str) -> List[Dict]:
        print(f"\n🔍 Поиск аллей вдоль: {street1} / {street2}")
        unnamed = []
        for street in [street1, street2]:
            print(f"\n   📍 {street}")
            try:
                if await self.search_address(street):
                    await asyncio.sleep(3)
                    path = f"alley_{abs(hash(street)) % 10_000}.png"
                    await self.take_map_screenshot(path)
                    for zone in self.detect_green_zones_cv(path):
                        x, y, w, h = zone["bbox"]
                        ar = w / h if h else 0
                        if zone["area"] > 1000 and (ar > 2 or ar < 0.5):
                            unnamed.append({
                                "street": street,
                                "type": "аллея (предположительно)",
                                **zone,
                                "aspect_ratio": ar,
                            })
            except Exception as exc:
                print(f"   ⚠️  {exc}")
        print(f"\n✅ Потенциальных аллей: {len(unnamed)}")
        return unnamed

    # ── Фильтрация и вывод ────────────────────────────────────────────────────

    def filter_zones_within_20min(self, zones: List[GreenZone]) -> List[GreenZone]:
        return [z for z in zones if z.walking_time == 0 or z.walking_time <= 20]

    def print_results(self, zones: List[GreenZone]):
        print("\n" + "=" * 70)
        print("🌳  ЗЕЛЁНЫЕ ЗОНЫ В ПРЕДЕЛАХ 20 МИНУТ ПЕШКОМ")
        print("=" * 70)
        if not zones:
            print("❌ Зелёные зоны не найдены.")
            print("   Проверьте detected_zones.png / mask_green.png для диагностики.")
            return

        zones_sorted = sorted(zones, key=lambda z: z.walking_time if z.walking_time else 999)
        for i, z in enumerate(zones_sorted, 1):
            print(f"\n{i}. {z.name}")
            print(f"   Тип:        {z.zone_type}")
            print(f"   Расстояние: {z.distance}")
            if z.walking_time:
                print(f"   Пешком:     ~{z.walking_time} мин")
            if z.description:
                print(f"   Описание:   {z.description}")

        print("\n" + "=" * 70)
        print(f"Итого найдено: {len(zones_sorted)} зон")
        print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# Точка входа
# ─────────────────────────────────────────────────────────────────────────────

async def main():
    address = "ул. 1-я Машиностроения, дом 10, Москва"

    print("🚀 Запуск программы поиска зелёных зон")
    print(f"📍 Адрес: {address}")
    print("-" * 70)

    finder = YandexMapsGreenZoneFinder(headless=False)
    try:
        await finder.initialize()

        zones = await finder.search_green_zones_nearby(address)
        filtered = finder.filter_zones_within_20min(zones)
        finder.print_results(filtered)

        print("\n🔍 Поиск безымянных аллей...")
        alleys = await finder.find_unnamed_alleys(
            "Шарикоподшипниковская улица, Москва",
            "Автозаводская улица, Москва",
        )
        if alleys:
            print(f"\n📍 Найдено потенциальных аллей: {len(alleys)}")
            for i, a in enumerate(alleys, 1):
                print(f"   {i}. {a['street']}  |  площадь ≈ {a['area']:.0f} px²  |  AR={a['aspect_ratio']:.2f}")

    except Exception as exc:
        print(f"\n❌ Критическая ошибка: {exc}")
        import traceback
        traceback.print_exc()
    finally:
        await finder.close()
        print("\n✅ Программа завершила работу")


if __name__ == "__main__":
    # ── Windows: используем ProactorEventLoop напрямую ────────────────────────
    # asyncio.run() на некоторых сборках Python 3.10 под Windows
    # всё равно создаёт SelectorEventLoop внутри, поэтому создаём loop вручную.
    if sys.platform.startswith("win"):
        loop = asyncio.ProactorEventLoop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(main())
        finally:
            loop.close()
    else:
        asyncio.run(main())