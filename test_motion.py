import argparse
import json
from pathlib import Path
import sys
import time

import cv2

from main import MotionDetector, init_nn_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prosty test detekcji ruchu na krotkich klipach (RUCH / BRAK RUCHU)"
    )
    parser.add_argument(
        "--dataset",
        default="test_data",
        help="Sciezka do katalogu test_data lub pliku cases.json (domyslnie: test_data)",
    )
    parser.add_argument(
        "-m",
        "--methods",
        nargs="+",
        choices=["diff", "mog2", "nn"],
        default=["diff", "mog2", "nn"],
        help="Metody do przetestowania (domyslnie: diff mog2 nn)",
    )
    parser.add_argument(
        "-c",
        "--colors",
        nargs="+",
        choices=["rgb", "hsv", "ycrcb"],
        default=["rgb"],
        help="Przestrzenie barw do przetestowania (domyslnie: rgb)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Minimalne pole obiektu w pikselach (domyslnie: 500)",
    )
    parser.add_argument(
        "--min-alarm-frames",
        type=int,
        default=3,
        help="Min. liczba klatek z ruchem, by uznac ze klip zawiera ruch (domyslnie: 3)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Odtwarza klipy na zywo z ramkami detekcji i oczekiwanym wynikiem",
    )
    return parser.parse_args()


def load_cases(dataset_arg):
    path = Path(dataset_arg)
    cases_file = path if path.is_file() else path / "cases.json"
    if not cases_file.is_file():
        print(f"Blad: Nie znaleziono pliku '{cases_file}'.")
        sys.exit(1)

    cases = json.loads(cases_file.read_text(encoding="utf-8"))
    base_dir = cases_file.parent
    for case in cases:
        clip_path = base_dir / case["file"]
        if not clip_path.is_file():
            print(f"Blad: Brak pliku klipu '{clip_path}'.")
            sys.exit(1)
        case["path"] = clip_path
    return cases


def run_clip(case, method, color, min_area, min_alarm_frames, show, nn_ctx):
    cap = cv2.VideoCapture(str(case["path"]))
    if not cap.isOpened():
        raise RuntimeError(f"Nie mozna otworzyc klipu: {case['path']}")

    detector = MotionDetector(method=method, color_space=color, min_area=min_area, nn_ctx=nn_ctx)
    alarm_frames = 0
    total_frames = 0
    user_quit = False

    expected_label = "RUCH" if case["expect_motion"] else "BRAK RUCHU"
    win_name = f"Test: {case['file']} ({method.upper()}, {color.upper()})"

    t_start = time.perf_counter()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        _, objects = detector.process_frame(frame)
        has_motion = len(objects) > 0
        if has_motion:
            alarm_frames += 1

        if show:
            vis = frame.copy()
            for x, y, w, h, cx, cy in objects:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(vis, (cx, cy), 3, (0, 0, 255), -1)

            status_txt, status_col = ("RUCH", (0, 0, 255)) if has_motion else ("BRAK", (0, 200, 0))
            cv2.putText(
                vis,
                f"{method.upper()} / {color.upper()} | Oczekiwane: {expected_label}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                vis,
                f"Klatka {total_frames}: {status_txt}",
                (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                status_col,
                2,
            )
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                user_quit = True
                break

    elapsed = time.perf_counter() - t_start
    cap.release()
    if show:
        cv2.destroyWindow(win_name)

    detected_motion = alarm_frames >= min_alarm_frames
    passed = detected_motion == case["expect_motion"]
    if passed:
        label = "OK"
    elif case["expect_motion"]:
        label = "FAIL (nie wykryl)"
    else:
        label = "FAIL (falszywy)"

    return {
        "passed": passed,
        "label": label,
        "frames": total_frames,
        "elapsed": elapsed,
        "user_quit": user_quit,
    }


def print_results(cases, methods, color, results_by_method, stats_by_method):
    motion_total = sum(1 for c in cases if c["expect_motion"])
    nomotion_total = len(cases) - motion_total
    print(
        f"\n=== Testy detekcji ruchu ({len(cases)} klipow: {motion_total} z ruchem, "
        f"{nomotion_total} bez ruchu | barwy: {color}) ==="
    )

    headers = ["Klip", "Oczekiwane", *methods]
    rows = []
    for idx, case in enumerate(cases):
        expected = "RUCH" if case["expect_motion"] else "BRAK RUCHU"
        row = [case["file"], expected]
        for method in methods:
            row.append(results_by_method[method][idx]["label"])
        rows.append(row)

    summary_row = ["PODSUMOWANIE", f"{len(cases)} klipow"]
    for method in methods:
        ok = stats_by_method[method]["ok"]
        total = len(cases)
        pct = 100.0 * ok / total if total else 0.0
        summary_row.append(f"{ok}/{total} ({pct:.0f}%)")

    all_rows = rows + [summary_row]
    widths = [max(len(h), *(len(r[i]) for r in all_rows)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)
    print(fmt.format(*summary_row))
    print(sep)

    for method in methods:
        s = stats_by_method[method]
        fps = s["frames"] / s["elapsed"] if s["elapsed"] > 0 else 0.0
        print(
            f"{method}: {s['ok']}/{len(cases)} "
            f"(ruch: {s['motion_ok']}/{motion_total}, "
            f"brak ruchu: {s['nomotion_ok']}/{nomotion_total}) | {fps:.1f} FPS"
        )


def main():
    args = parse_args()
    cases = load_cases(args.dataset)
    nn_ctx = init_nn_model() if "nn" in args.methods else None

    for color in args.colors:
        results_by_method = {m: [] for m in args.methods}
        stats_by_method = {
            m: {"ok": 0, "motion_ok": 0, "nomotion_ok": 0, "frames": 0, "elapsed": 0.0}
            for m in args.methods
        }

        aborted = False
        for case in cases:
            for method in args.methods:
                res = run_clip(
                    case=case,
                    method=method,
                    color=color,
                    min_area=args.min_area,
                    min_alarm_frames=args.min_alarm_frames,
                    show=args.show,
                    nn_ctx=nn_ctx,
                )
                results_by_method[method].append(res)
                st = stats_by_method[method]
                st["frames"] += res["frames"]
                st["elapsed"] += res["elapsed"]
                if res["passed"]:
                    st["ok"] += 1
                    if case["expect_motion"]:
                        st["motion_ok"] += 1
                    else:
                        st["nomotion_ok"] += 1
                if res["user_quit"]:
                    aborted = True
                    break
            if aborted:
                break

        if aborted:
            print("Przerwano przez uzytkownika.")
            break

        print_results(cases, args.methods, color, results_by_method, stats_by_method)

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
