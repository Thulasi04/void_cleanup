from abc import ABC, abstractmethod
import cv2
from .mask_manager import combined


def read_frame(d, m, ids, i):
    image = cv2.imread(str(d / f"frames/{i:08}.jpg"))
    if image is None or image.shape[:2] != (m["height"], m["width"]):
        raise ValueError(f"Invalid source frame {i + 1}")
    return image, combined(d, ids, i, m).astype("uint8")


class Pipeline(ABC):
    def __init__(self, report):
        self.report = report
        self.message = "Waiting"

    def progress(self, message):
        self.message = message
        self.report(message)

    def get_progress(self):
        return self.message

    @staticmethod
    @abstractmethod
    def check_compatibility(hw): ...

    @abstractmethod
    def load_model(self): ...

    @abstractmethod
    def process_video(self, d, m, r, folder): ...

    @abstractmethod
    def unload_model(self): ...
