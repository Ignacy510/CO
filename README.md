# Detekcja ruchu w sekwencji wideo (TO - projekt)

Aplikacja do wykrywania ruchu w plikach wideo z wykorzystaniem trzech metod:
- diff - roznica miedzy klatkami
- mog2 - odejmowanie tla z OpenCV (BackgroundSubtractorMOG2)
- nn - przeplyw optyczny z sieci neuronowej RAFT (torchvision)

Program czysci maske ruchu (filtracja morfologiczna), zaznacza wykryte obiekty ramkami, wypisuje alarm w konsoli oraz pozwala przelaczac przestrzen barw (rgb, hsv, ycrcb).

## Instalacja
```bash
pip install -r requirements.txt
```
(torch i torchvision sa potrzebne tylko do metody nn)

## Uruchomienie
```bash
python main.py twoj_film.MP4
python main.py twoj_film.MP4 -m mog2 -c hsv
python main.py twoj_film.MP4 -m nn --min-area 500
```
Wyjscie z okna podgladu: q lub ESC.

## Testy
W folderze `test_data/` znajduje sie 10 krotkich klipow ze zbioru LASIESTA (5 z ruchem i 5 bez ruchu) opisanych w `test_data/cases.json`.
```bash
python test_motion.py
python test_motion.py -m diff mog2 -c rgb hsv ycrcb
python test_motion.py -m diff mog2 --show
```
