import cv2
import numpy as np


class ResearchUI:
    title = "Explicit food sampling | research prototype"
    width = 1260
    height = 780
    view_width = 870

    def __init__(self):
        self.image_rect = (0, 0, 1, 1)
        self.scale = 1.0
        self.source_shape = (1, 1)

    def image_position(self, x, y):
        left, top, width, height = self.image_rect
        if not left <= x < left + width or not top <= y < top + height:
            return None
        h, w = self.source_shape
        return int((x-left)*w/width), int((y-top)*h/height)

    def render(self, frame, lines=(), components=(), position=None, samples=(),
               change_mask=None, polygon=(), selected_id=None, overlays=True):
        canvas = np.full((self.height, self.width, 3), (24, 24, 24), np.uint8)
        image = frame.image.copy()
        palette = [(80, 196, 250), (217, 172, 99), (151, 208, 121), (215, 133, 200)]
        if overlays:
            for i, component in enumerate(components):
                color = palette[i % len(palette)]
                mask = component.mask
                image[mask] = (image[mask] * .72 + np.array(color) * .28).astype(np.uint8)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, color, 3 if component.component_id == selected_id else 1)
                ys, xs = np.nonzero(mask)
                if len(xs):
                    text = f"{component.component_id} {component.label}" + (" ?" if component.uncertain else "")
                    cv2.putText(image, text, (int(xs.min()), max(16, int(ys.min())-4)), cv2.FONT_HERSHEY_SIMPLEX, .43, (10, 10, 10), 3)
                    cv2.putText(image, text, (int(xs.min()), max(16, int(ys.min())-4)), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1)
            if change_mask is not None:
                image[change_mask] = (image[change_mask] * .35 + np.array([180, 70, 245]) * .65).astype(np.uint8)
        locations = {}
        for sample in samples:
            if sample.x is None or sample.y is None:
                continue
            if sample.meal_state_before and sample.frame_index != frame.index:
                continue  # Historical BEFORE coordinates are never copied to later pieces.
            locations.setdefault((sample.x, sample.y), []).append(sample)
        for (x, y), events in locations.items():
            color = (0, 200, 255) if any(event.status == "pending" for event in events) else (220, 220, 220)
            cv2.circle(image, (x, y), 5, color, 2)
            numbers = ",".join(str(event.sample_id) for event in events)
            cv2.putText(image, numbers, (x+7, y-7), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 3)
            cv2.putText(image, numbers, (x+7, y-7), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        if position:
            cv2.drawMarker(image, position, (255, 255, 255), cv2.MARKER_CROSS, 22, 1)
        if polygon:
            cv2.polylines(image, [np.array(polygon, np.int32)], False, (255, 220, 0), 2)
            for point in polygon:
                cv2.circle(image, point, 3, (255, 220, 0), -1)
        h, w = image.shape[:2]
        self.source_shape = (h, w)
        self.scale = min((self.view_width - 30) / w, (self.height - 105) / h)
        size = (max(1, round(w*self.scale)), max(1, round(h*self.scale)))
        left, top = 15, 70 + (self.height - 105 - size[1]) // 2
        self.image_rect = (left, top, *size)
        canvas[top:top+size[1], left:left+size[0]] = cv2.resize(image, size)
        cv2.putText(canvas, "FOOD / SPATIAL CONTEXT", (20, 31), cv2.FONT_HERSHEY_SIMPLEX, .7, (231, 231, 231), 1)
        cv2.putText(canvas, "Sensor results are SIMULATED. RGB cannot determine allergen safety.", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, .41, (180, 180, 180), 1)
        spacing = min(22, (self.height-50)/max(len(lines), 1))
        font_scale = min(.44, spacing*.022)
        for i, line in enumerate(lines):
            cv2.putText(canvas, str(line)[:51], (self.view_width+8, round(30+i*spacing)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (215, 215, 215), 1)
        return canvas
