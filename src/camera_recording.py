"""Optional incremental raw tracking-view recording, isolated from capture/ML."""
import csv
from pathlib import Path
import threading

import cv2


class CameraRecorder:
    def __init__(self, source, directory, writer_factory=None):
        self.source, self.directory = source, Path(directory)
        self.writer_factory = writer_factory or cv2.VideoWriter
        self.stop_event = threading.Event()
        self.thread = None
        self.frames_written = self.dropped = 0
        self.error = ''

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.thread = threading.Thread(target=self._run, name='camera-recording', daemon=True)
        self.thread.start()
        return self

    def _run(self):
        writer = None
        last = -1
        try:
            with (self.directory/'camera_timestamps.csv').open('w', newline='') as stream:
                rows = csv.DictWriter(stream, fieldnames=['video_frame', 'frame_id', 'source_seconds', 'capture_monotonic', 'capture_wall_time'])
                rows.writeheader()
                while not self.stop_event.is_set():
                    packet = self.source.buffer.wait_after(last, .1)
                    if packet is None: continue
                    image = packet.frame.image
                    if writer is None:
                        writer = self.writer_factory(str(self.directory/'camera_raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                                     self.source.nominal_fps, image.shape[1::-1])
                        if not writer.isOpened(): raise OSError('Cannot open optional camera MP4 writer')
                    writer.write(image)
                    rows.writerow(dict(video_frame=self.frames_written, **packet.metadata()))
                    stream.flush()
                    if last >= 0: self.dropped += max(0, packet.frame.index-last-1)
                    last = packet.frame.index
                    self.frames_written += 1
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
        finally:
            if writer is not None: writer.release()

    def metadata(self):
        return dict(enabled=True, frames_written=self.frames_written, skipped_camera_frames=self.dropped,
                    error=self.error, stream='raw full tracking view (no overlays)', codec='mp4v',
                    timestamp_csv='live_camera/recording/camera_timestamps.csv',
                    video='live_camera/recording/camera_raw.mp4',
                    notice='MP4 uses nominal constant FPS. CSV preserves real capture times; slow disk may drop frames')

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(5.)
            if self.thread.is_alive(): raise OSError('Optional camera recorder is still blocked on disk I/O')
