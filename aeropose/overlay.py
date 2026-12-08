"""Drawing: person box, skeleton coloured by landmark reliability, asana label and correction messages."""
import cv2
import numpy as np
from .config import CONNECTIONS

GREEN, ORANGE, RED, WHITE, YELLOW = (0, 220, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255), (0, 255, 255)
STATUS_COL = {0: GREEN, 1: ORANGE, 2: RED}


def put_text(img, text, org, scale, color, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_people(frame, people, show_skeleton=True):
    """people: list of PersonResult (see aeropose.multi). Draws in place and returns the frame."""
    H, W = frame.shape[:2]
    s = max(0.5, H / 900.0)
    th = max(1, int(round(s * 2)))
    for p in people:
        x1, y1, x2, y2 = [int(v) for v in p.bbox]
        col = GREEN if not p.issues else (ORANGE if len(p.issues) < 3 else RED)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, max(2, th + 1))
        if show_skeleton and p.img_px is not None:
            pts = p.img_px.astype(int)
            for a, b in CONNECTIONS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), WHITE, max(1, th - 1), cv2.LINE_AA)
            for n in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                cv2.circle(frame, tuple(pts[n]), max(3, th + 2), STATUS_COL[int(p.lstatus[n])], -1, cv2.LINE_AA)
        head = f"P{p.id}: " + (f"{p.asana} {100 * p.asana_conf:.0f}%" if p.asana else "asana unknown")
        lines = [(head, YELLOW)] + [(m, RED) for m in p.issues]
        if p.asana and not p.issues and p.checked:
            lines.append(("Good posture", GREEN))
        lh = int(26 * s)
        top = y1 - 8 - lh * (len(lines) - 1)
        if top < lh:                                         # no room above the box: write inside it
            top = y1 + lh
        for i, (txt, c) in enumerate(lines):
            tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, th)[0][0]
            x = int(np.clip(x1, 4, max(4, W - tw - 4)))
            put_text(frame, txt, (x, top + i * lh), 0.6 * s, c, th)
    return frame


def draw_hud(frame, fps, n_people):
    s = max(0.5, frame.shape[0] / 900.0)
    put_text(frame, f"People: {n_people}   {fps:.1f} fps", (10, int(28 * s)), 0.7 * s, WHITE, max(1, int(s * 2)))
    return frame
