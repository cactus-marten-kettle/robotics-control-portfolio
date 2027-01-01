"""Offline contest task model. No hardware or medical actions."""

import argparse
import csv
from itertools import product
from pathlib import Path


def run(q, events):
    log = []
    labels = {}
    if q not in ("11", "13", "31", "33"):
        return "REJECT", log, labels
    bed, box = map(int, q)
    expected = "ARRIVE"
    for kind, value in events:
        if kind != expected:
            return "ORDER", log, labels
        if kind == "ARRIVE":
            if bed != value:
                return "BED", log, labels
            expected = "SCAN"
        elif kind == "SCAN":
            if not str(value).isdigit() or value in labels.values():
                return "SCAN", log, labels
            labels[bed] = value
            expected = "PLACE"
        elif kind == "PLACE":
            actual, still = value
            if actual != box or not still:
                return "LOCK", log, labels
            log.append((bed, box))
            expected = "VOICE"
        elif kind == "VOICE":
            delay, still = value
            if not still or not 0 <= delay <= 5000:
                return "TIME", log, labels
            if len(log) == 2:
                expected = "HOME"
            else:
                bed, box = 4 - bed, 4 - box
                expected = "ARRIVE"
        elif kind == "HOME":
            if not value:
                return "PARK", log, labels
            expected = "DONE"
    return ("OK" if expected == "DONE" else "INCOMPLETE"), log, labels


routes = {
    "11": [(1, 1), (3, 3)],
    "13": [(1, 3), (3, 1)],
    "31": [(3, 1), (1, 3)],
    "33": [(3, 3), (1, 1)],
}


def check():
    with Path(__file__).with_name("checks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qr", "test", "expected", "observed", "actions", "retained"])

        def test(q, events, label, code):
            state, log, labels = run(q, events)
            assert state == code and log == routes.get(q, [])[: len(log)]
            if state == "OK":
                assert len(log) == len(labels) == 2
            w.writerow([q, label, code, state, len(log), len(labels)])

        for a, b in product("0123456789", repeat=2):
            if a + b not in routes:
                test(a + b, [], "unknown", "REJECT")
        for q, route in routes.items():
            ev = []
            for bed, box in route:
                ev.extend(
                    [
                        ("ARRIVE", bed),
                        ("SCAN", str(100 + bed)),
                        ("PLACE", (box, True)),
                        ("VOICE", (5000, True)),
                    ]
                )
            ev.append(("HOME", True))
            test(q, ev, "nominal", "OK")
            for i, e in enumerate(ev):
                test(
                    q, ev[:i] + ev[i + 1 :], "missing" + str(i), "ORDER" if i < 8 else "INCOMPLETE"
                )
                test(q, ev[:i] + [e] + ev[i:], "duplicate" + str(i), "ORDER")
            for j, (bed, box) in enumerate(route):
                for k, value, why in [
                    (0, 4 - bed, "BED"),
                    (1, "", "SCAN"),
                    (2, (4 - box, True), "LOCK"),
                    (2, (box, False), "LOCK"),
                    (3, (5001, True), "TIME"),
                    (3, (100, False), "TIME"),
                    (3, (4999, True), "OK"),
                ]:
                    v = ev.copy()
                    idx = j * 4 + k
                    v[idx] = (v[idx][0], value)
                    test(q, v, "event" + str(idx) + str(value), why)
            test(q, ev[:-1] + [("HOME", False)], "parking", "PARK")


def example(q, delay_ms):
    events = []
    for bed, box in routes[q]:
        events.extend(
            [
                ("ARRIVE", bed),
                ("SCAN", str(100 + bed)),
                ("PLACE", (box, True)),
                ("VOICE", (delay_ms, True)),
            ]
        )
    events.append(("HOME", True))
    state, actions, _ = run(q, events)
    print(f"Route {q}, notification after {delay_ms} ms")
    print(f"Recorded (bed, box): {actions}")
    print(f"Result: {state}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Try one offline route, or rebuild checks.csv with no options."
    )
    parser.add_argument("--route", choices=routes)
    parser.add_argument(
        "--delay-ms", type=int, help="Notification delay at each stop (default 5000)."
    )
    args = parser.parse_args()
    if args.route:
        example(args.route, 5000 if args.delay_ms is None else args.delay_ms)
    elif args.delay_ms is not None:
        parser.error("Choose --route with --delay-ms.")
    elif not __debug__:
        parser.error("Run without -O to enable test assertions.")
    else:
        check()
        print("All 232 cases matched their expected status. See robot/checks.csv.")
