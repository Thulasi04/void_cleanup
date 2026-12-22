import cv2, numpy as np


def save(path, mask):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(path), mask.astype("uint8") * 255):
        raise ValueError("Mask write failed")


def read(path, m):
    a = cv2.imread(str(path), 0) if path.exists() else None
    if a is None or a.shape != (m["height"], m["width"]):
        raise ValueError(
            f"Missing or invalid mask {path.parent.name}/{path.name}. Propagate first."
        )
    return a > 127


def combined(d, ids, i, m):
    a = np.zeros((m["height"], m["width"]), bool)
    for obj in ids:
        a |= read(d / "masks" / str(obj) / f"{i}.png", m)
    return a
