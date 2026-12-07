import cv2
import numpy as np

def draw(img, labels, plants):
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    s = max(0.5, max(img.shape[:2]) / 1500)
    font = cv2.FONT_HERSHEY_SIMPLEX
    centers = {}
    for i in range(1, int(labels.max()) + 1):
        ys, xs = np.where(labels == i)
        if len(xs):
            color = np.array([71 * i % 255, 149 * i % 255, 255], np.float32)
            out[ys, xs] = (0.4 * out[ys, xs] + 0.6 * color).astype(np.uint8)
            centers[i] = (int(xs.mean()), int(ys.mean()))
    for i, c in centers.items():
        cv2.putText(out, str(i), c, font, 0.6 * s, (0, 0, 0), int(3 * s))
        cv2.putText(out, str(i), c, font, 0.6 * s, (255, 255, 255), max(1, int(s)))
    for p in plants:
        x0, y0, x1, y1 = p["box"]
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 200, 255), max(2, int(3 * s)))
        text = f"plant {p['id']} : {p['leaves']} leaves"
        cv2.putText(out, text, (x0 + 5, max(int(30 * s), y0 - 8)), font, 0.9 * s, (0, 200, 255), max(2, int(2 * s)))
    return out