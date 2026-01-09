import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# konfiguracja aplikacji zgodna z notebookiem treningowym
MODEL_PATH = "best_resnet18_affectnet.pth"

# etykiety emocji w języku polskim
EMOTION_LABELS_PL = {
    0: "Neutralna",
    1: "Radosc",
    2: "Smutek",
    3: "Zaskoczenie",
    4: "Strach",
    5: "Wstret",
    6: "Zlosc",
    7: "Pogarda",
}

# kolory przypisane do poszczególnych emocji
EMOTION_COLORS = {
    0: (200, 200, 200),
    1: (0, 255, 0),
    2: (255, 0, 0),
    3: (0, 255, 255),
    4: (128, 0, 128),
    5: (0, 140, 255),
    6: (0, 0, 255),
    7: (80, 80, 80),
}

NUM_CLASSES = 8
INPUT_SIZE = 224
CAM_INDEX = 0

# ścieżka do klasyfikatora Haar dostępnego w OpenCV
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# wybór urządzenia obliczeniowego (MPS na Mac M-series lub CPU)
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print("Using device:", DEVICE)

# transformacja obrazu wejściowego
TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# budowa modelu ResNet18 z warstwą klasyfikacyjną
def build_resnet18(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# wczytanie wag modelu z pliku checkpointu
def load_checkpoint(model: nn.Module, ckpt_path: str) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
    else:
        state = ckpt

    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)

    if missing:
        print("Warning: missing keys (first 10):", missing[:10])
    if unexpected:
        print("Warning: unexpected keys (first 10):", unexpected[:10])

    return model


# przygotowanie wycinka twarzy do wejścia modelu
def preprocess_face_bgr(face_bgr: np.ndarray) -> torch.Tensor:
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(face_rgb)
    x = TEST_TRANSFORM(pil).unsqueeze(0)
    return x


# rysowanie etykiety z tłem na klatce wideo
def draw_label(
    frame,
    text,
    x,
    y,
    font_scale=1.2,
    thickness=2,
    text_color=(255, 255, 255),
    bg_color=(0, 0, 0),
    padding=8,
):
    font = cv2.FONT_HERSHEY_DUPLEX

    (tw, th), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )

    # rysowanie tła pod tekst
    cv2.rectangle(
        frame,
        (x - padding, y - th - padding),
        (x + tw + padding, y + baseline + padding),
        bg_color,
        -1,
    )

    # efekt pogrubienia tekstu
    cv2.putText(
        frame,
        text,
        (x + 1, y + 1),
        font,
        font_scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def main():
    # wczytanie i przygotowanie modelu
    model = build_resnet18(NUM_CLASSES)
    model = load_checkpoint(model, MODEL_PATH)
    model.eval().to(DEVICE)

    # inicjalizacja detektora twarzy Haar
    face_cascade = cv2.CascadeClassifier(HAAR_PATH)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade at: {HAAR_PATH}")

    # uruchomienie kamery
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try CAM_INDEX=1 or check permissions.")

    fps = 0.0
    last_t = time.time()

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # konwersja do skali szarości dla detekcji Haar
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # detekcja twarzy
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80),
            )

            pred = 0
            emotion = "brak twarzy"
            conf_text = ""
            best_box = None

            if len(faces) > 0:
                # wybór największej wykrytej twarzy
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

                # dodanie marginesu wokół twarzy
                pad = int(0.18 * max(w, h))
                x1 = max(x - pad, 0)
                y1 = max(y - pad, 0)
                x2 = min(x + w + pad, frame.shape[1] - 1)
                y2 = min(y + h + pad, frame.shape[0] - 1)

                face = frame[y1:y2, x1:x2]
                best_box = (x1, y1, x2, y2)

                x_t = preprocess_face_bgr(face).to(DEVICE)

                logits = model(x_t)
                probs = torch.softmax(logits, dim=1).float().cpu().numpy()[0]
                pred = int(np.argmax(probs))
                pred_prob = float(probs[pred])

                emotion = EMOTION_LABELS_PL.get(pred, f"class_{pred}")
                conf_text = f"{pred_prob*100:.1f}%"

            # obliczenie liczby klatek na sekundę
            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # rysowanie wyników na obrazie
            if best_box is not None:
                x1, y1, x2, y2 = best_box

                label = f"{emotion} ({conf_text})" if conf_text else emotion
                color = EMOTION_COLORS.get(pred, (255, 255, 255))

                font = cv2.FONT_HERSHEY_DUPLEX
                font_scale = 1.1
                thickness = 2
                padding = 8
                gap = 6

                (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

                lx = x1 + padding
                ly = y1 - gap - padding

                if ly < th + padding:
                    ly = y1 + th + padding

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                draw_label(
                    frame,
                    label,
                    lx,
                    ly,
                    font_scale=font_scale,
                    thickness=thickness,
                    text_color=(255, 255, 255),
                    bg_color=color,
                    padding=padding,
                )

            # wyświetlenie FPS i używanego urządzenia
            draw_label(
                frame,
                f"FPS: {fps:.1f}  device: {DEVICE.type}",
                15,
                45,
                font_scale=1.0,
                thickness=2,
                text_color=(255, 255, 255),
                bg_color=(30, 30, 30),
            )

            cv2.imshow("Real-time Emotion (ResNet18, OpenCV face)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
