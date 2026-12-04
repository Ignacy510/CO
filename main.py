import argparse
from collections import deque
import os
import sys
import time

import cv2
import numpy as np


def convert_color(frame, color_space):
    if color_space == "rgb":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if color_space == "hsv":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if color_space == "ycrcb":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    return frame


def filter_and_find_objects(mask, min_area):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        objects.append((x, y, w, h, cx, cy))

    return cleaned, objects


def init_nn_model():
    try:
        import torch
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    except ImportError:
        print("Blad: Metoda 'nn' wymaga bibliotek torch oraz torchvision.")
        print("Zainstaluj je komenda: pip install torch torchvision")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Raft_Small_Weights.DEFAULT
    transforms = weights.transforms()
    model = raft_small(weights=weights, progress=True).to(device).eval()
    return torch, model, transforms, device


def parse_args():
    parser = argparse.ArgumentParser(description="PoC - Detekcja ruchu w sekwencji wideo")
    parser.add_argument("video", help="Sciezka do pliku wideo")
    parser.add_argument(
        "-m",
        "--method",
        choices=["diff", "mog2", "nn"],
        default="diff",
        help="Metoda detekcji: diff (roznica klatek), mog2 (OpenCV MOG2), nn (siec neuronowa RAFT)",
    )
    parser.add_argument(
        "-c",
        "--color",
        choices=["rgb", "hsv", "ycrcb"],
        default="rgb",
        help="Przestrzen barw: rgb, hsv, ycrcb (domyslnie: rgb)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Minimalne pole obiektu w pikselach (domyslnie: 500)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.video):
        print(f"Blad: Nie znaleziono pliku '{args.video}'.")
        sys.exit(1)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Blad: Nie mozna otworzyc pliku wideo '{args.video}'.")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_delay_ms = int(1000 / fps) if fps and fps > 0 else 30

    bg_subtractor = None
    if args.method == "mog2":
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=25, detectShadows=False
        )

    nn_ctx = None
    if args.method == "nn":
        nn_ctx = init_nn_model()

    frame_buffer = deque(maxlen=5)
    frame_idx = 0

    win_main = f"Detekcja ruchu ({args.method.upper()}, {args.color.upper()})"
    win_mask = "Maska ruchu (po filtracji)"

    print(f"Start: plik='{args.video}', metoda={args.method}, przestrzen={args.color}")
    print("Nacisnij 'q' lub ESC w oknie wideo, aby zakonczyc.")

    while True:
        t_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        proc = convert_color(frame, args.color)

        if args.method == "diff":
            blurred = cv2.GaussianBlur(proc, (5, 5), 0)
            if not frame_buffer:
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            else:
                diff = cv2.absdiff(frame_buffer[0], blurred)
                diff_max = np.ascontiguousarray(np.max(diff, axis=2))
                _, mask = cv2.threshold(diff_max, 25, 255, cv2.THRESH_BINARY)
            frame_buffer.append(blurred)

        elif args.method == "mog2":
            mask = bg_subtractor.apply(proc)
            if frame_idx == 1:
                mask[:] = 0

        elif args.method == "nn":
            torch, model, transforms, device = nn_ctx
            scale = 480.0 / max(frame.shape[1], frame.shape[0])
            nn_w = max(128, int(round(frame.shape[1] * scale / 8) * 8))
            nn_h = max(128, int(round(frame.shape[0] * scale / 8) * 8))
            small_curr = cv2.resize(proc, (nn_w, nn_h))
            if not frame_buffer:
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            else:
                ref_frame = frame_buffer[0]
                t1 = torch.from_numpy(ref_frame).permute(2, 0, 1).unsqueeze(0)
                t2 = torch.from_numpy(small_curr).permute(2, 0, 1).unsqueeze(0)
                t1, t2 = transforms(t1, t2)
                with torch.no_grad():
                    flow = model(t1.to(device), t2.to(device), num_flow_updates=6)[-1][0]
                mag = torch.linalg.vector_norm(flow, dim=0).cpu().numpy()
                mag_fg = mag - np.median(mag)
                small_mask = np.where(mag_fg > 1.2, 255, 0).astype(np.uint8)
                mask = cv2.resize(
                    small_mask,
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            frame_buffer.append(small_curr)

        cleaned_mask, objects = filter_and_find_objects(mask, args.min_area)

        output = frame.copy()
        for x, y, w, h, cx, cy in objects:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(output, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(
                output,
                f"({cx},{cy})",
                (x, max(15, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        if objects:
            positions = [(cx, cy) for _, _, _, _, cx, cy in objects]
            print(f"[Klatka {frame_idx}] ALARM! Wykryto ruch | obiekty: {len(objects)} | pozycje: {positions}")
            cv2.putText(
                output,
                f"ALARM: WYKRYTO RUCH ({len(objects)})",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
        else:
            cv2.putText(
                output,
                "Brak ruchu",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 200, 0),
                2,
            )

        cv2.imshow(win_main, output)
        cv2.imshow(win_mask, cleaned_mask)

        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        wait_ms = max(1, frame_delay_ms - elapsed_ms)
        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(win_main, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
