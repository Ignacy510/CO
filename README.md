# Detekcja ruchu w wideo (PoC)

## Co jest zrobione
- **3 metody detekcji ruchu (po jednej z każdego punktu polecenia):**
  - `diff` – różnica pomiędzy kolejnymi klatkami,
  - `mog2` – odejmowanie tła z biblioteki OpenCV (`BackgroundSubtractorMOG2`),
  - `nn` – sieć neuronowa **RAFT** (`raft_small` z `torchvision` – wyznacza przepływ optyczny, czyli wektory ruchu pikseli między klatkami).
- **Filtracja i segmentacja:** progowanie, podstawowe odszumianie morfologiczne oraz wyznaczanie pozycji obiektów pierwszoplanowych (prostokąty i środki obiektów).
- **Alarm i wizualizacja:** wypisanie alarmu z pozycjami obiektów w terminalu, czerwony napis `ALARM` na wideo, zaznaczenie ruchomych obiektów ramkami oraz wyświetlenie obrazu i maski ruchu.
- **Przestrzenie barw:** możliwość przełączenia między `rgb`, `hsv` oraz `ycrcb`.

## Wymagane biblioteki
Metody `diff` oraz `mog2` wymagają tylko `opencv-python` i `numpy`. Do metody `nn` potrzebne są dodatkowo `torch` i `torchvision`.

Instalacja wszystkiego:
```bash
pip install -r requirements.txt
```

## Jak odpalić
W terminalu podajesz nazwę swojego pliku wideo:

```bash
python main.py twoj_film.mp4
```

### Wybór metody detekcji (`-m`)
- Różnica obrazów (domyślna):
  ```bash
  python main.py twoj_film.mp4 -m diff
  ```
- OpenCV Background Subtraction (MOG2):
  ```bash
  python main.py twoj_film.mp4 -m mog2
  ```
- Sieć neuronowa:
  ```bash
  python main.py twoj_film.mp4 -m nn
  ```

### Dodatkowe opcje (opcjonalne)
- Zmiana przestrzeni barw (`rgb`, `hsv`, `ycrcb`):
  ```bash
  python main.py twoj_film.mp4 -m mog2 -c hsv
  ```
- Zmiana minimalnej wielkości wykrywanego obiektu w pikselach (domyślnie `500`):
  ```bash
  python main.py twoj_film.mp4 -m diff --min-area 1000
  ```

Aby zamknąć okno z wideo w trakcie odtwarzania, naciśnij **`q`** lub **`ESC`**.
