import numpy as np
import cv2
from tqdm import tqdm
idx=0

def create_video(output_path: str, events: np.ndarray, height: int = 800, width: int = 1280, frame_rate: int = 10, val_ratio: int = 64):
    global idx
    t = np.floor(events[:, 0] * frame_rate)
    t -= np.min(t)
    time_steps = np.max(t)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, frame_rate, (width, height))

    for fr in tqdm(range(int(time_steps))):
        frame = np.full((height, width, 3), 128, dtype = np.uint8)
        event_slice = events[(t >= fr) & (t < fr + 1)]
        p = event_slice[:, 1]
        pos = event_slice[p > 0.5, 2:]
        neg = event_slice[p <= 0.5, 2:]
        idx_pos, val_pos = np.unique(pos, axis = 0, return_counts = True)
        idx_neg, val_neg = np.unique(neg, axis = 0, return_counts = True)
        idx_pos = idx_pos.astype(np.int64)
        idx_neg = idx_neg.astype(np.int64)
        val_pos = val_pos.astype(np.int64)
        val_neg = val_neg.astype(np.int64)

        pos_frame = np.zeros_like(frame[..., 0]).astype(np.int64)
        neg_frame = np.zeros_like(frame[..., -1]).astype(np.int64)
        pos_frame[idx_pos[:, 0], idx_pos[:, 1]] = val_pos * val_ratio
        neg_frame[idx_neg[:, 0], idx_neg[:, 1]] = val_neg * val_ratio
        for c in range(3):
            frame[..., c] = np.clip(frame[..., c].astype(np.int64) + pos_frame - neg_frame, 0, 255).astype(np.uint8)
        
        out.write(frame)
        # cv2.imwrite('logs/output_images/out/'+str(idx)+'.jpg',frame)
        # idx+=1

    out.release()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", type = str, help = "Input file path, end with .npy.")
    parser.add_argument("-o", type = str, help = "Output file path, end with .avi.")
    parser.add_argument("-height", type = int, default = 800, help = "Width.")
    parser.add_argument("-width", type = int, default = 1280, help = "Height.")
    parser.add_argument("-fr", type = int, default = 10, help = "Frame rate.")
    args = parser.parse_args()
    events = np.load(args.i)
    events[:, 0] /= 50000
    create_video(args.o, events, args.height, args.width, args.fr)