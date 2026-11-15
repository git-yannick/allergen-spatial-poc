import hashlib
import cv2
import numpy as np
from .common import save_image, write_json


def color_for(label):
    values = hashlib.sha256(label.encode()).digest()
    return tuple(70+int(x)*170//255 for x in values[:3])


def overlay(image, masks):
    output = image.copy()
    for index, (label, mask) in enumerate(sorted(masks.items())):
        if not mask.any():
            continue
        color = color_for(label)
        output[mask] = (output[mask]*.55 + np.array(color)*.45).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, color, 1)
        ys, xs = np.nonzero(mask)
        scale = max(.48, image.shape[0]/700)
        size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        if size[0] > image.shape[1]-4:
            scale *= (image.shape[1]-4)/size[0]
            size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        point = (min(max(2, int(np.median(xs))-size[0]//2), image.shape[1]-size[0]-2),
                 min(max(size[1]+2, int(np.median(ys))), image.shape[0]-3))
        cv2.putText(output, label, point, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
        cv2.putText(output, label, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)
    return output


def save_comparison(directory, image, truth, predicted, metrics):
    gt, pred = overlay(image, truth), overlay(image, predicted)
    save_image(directory / "ground_truth_overlay.png", gt)
    save_image(directory / "prediction_overlay.png", pred)
    panels = []
    height = 440
    width = max(200, round(image.shape[1]*height/image.shape[0]))
    width = min(width, 650)
    for title, picture in [("SOURCE", image), ("GROUND TRUTH", gt), ("PREDICTED (raw model)", pred)]:
        resized = cv2.resize(picture, (width, height))
        panel = np.full((height+100, width, 3), 30, np.uint8)
        panel[40:height+40] = resized
        cv2.putText(panel, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1)
        labels = list(truth if "TRUTH" in title else predicted if "PREDICTED" in title else {})
        text = ", ".join(sorted(labels))
        # Keep labels readable even when direct labels overlap on a small component.
        from textwrap import wrap
        for i, line in enumerate(wrap(text, max(20, width//8))[:3]):
            cv2.putText(panel, line, (8, height+58+i*17), cv2.FONT_HERSHEY_SIMPLEX, .38, (200, 200, 200), 1)
        panels.append(panel)
    save_image(directory / "comparison.png", np.hstack(panels))


def save_predictions(directory, components, semantic):
    directory.mkdir(parents=True, exist_ok=True)
    # Remove stale PNGs from previous runs with a different prediction count.
    for path in directory.glob("*.png"):
        path.unlink()
    instances = []
    for i, component in enumerate(components):
        name = f"instance_{i:03d}.png"
        save_image(directory / name, component.mask.astype(np.uint8)*255)
        instances.append({"component_id": component.component_id, "label": component.label,
                          "mask": name, "confidence": component.confidence,
                          "uncertain": component.uncertain, "provenance": component.provenance})
    unions = []
    for i, (label, mask) in enumerate(sorted(semantic.items())):
        name = f"semantic_{i:03d}.png"
        save_image(directory / name, mask.astype(np.uint8)*255)
        unions.append({"label": label, "mask": name})
    write_json(directory / "index.json", {"instances": instances, "semantic_unions": unions})
