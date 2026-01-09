## Zawartość repozytorium

### Notebooki
- **Notebook 1 – sieci neuronowe (ResNet)**  
  Implementacja i analiza modeli opartych na architekturze ResNet.
- **Notebook 2 – modele klasyczne**  
  Implementacja i analiza klasycznych metod uczenia maszynowego.

Oba notebooki obejmują pełną ścieżkę przetwarzania danych, w tym:
- wczytanie i przygotowanie danych,
- implementację i trenowanie modeli,
- przeszukiwanie hiperparametrów,
- walidację oraz ocenę jakości modeli.

### Aplikacja demonstracyjna
W folderze `aplikacja_demonstracyjna` znajduje się aplikacja do rozpoznawania emocji
w czasie rzeczywistym na podstawie obrazu z kamery komputera.

Aby uruchomić aplikację:
1. Pobierz najlepiej wytrenowany model z z **[tego linku](https://frnhkcj2u67r.objectstorage.eu-frankfurt-1.oci.customer-oci.com/p/r2xfj52AIYkhCs8J1Y8-OcUiZCZooeFhTEHbtxXRJUAjuwOq52eKWDBoitO-cXxi/n/frnhkcj2u67r/b/dataset/o/best_resnet18_affectnet.pth)** i umieść go w katalogu `aplikacja_demonstracyjna`.
2. Uruchom skrypt instalacyjny: `./setup_emotion_cam_venv.sh`
3. Po zakończeniu instalacji uruchom aplikację: `ealtime_emotion_affectnet8.py`

Aplikacja działa najlepiej w systemie macOS, gdzie dzięki wykorzystaniu backendu MPS
dostępne jest sprzętowe przyspieszenie obliczeń; na pozostałych systemach aplikacja działa
bez przyspieszenia, wykorzystując CPU.
