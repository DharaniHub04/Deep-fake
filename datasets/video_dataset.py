import os

import cv2
import pandas as pd
import torch
from torch.utils.data.dataset import Dataset
from torchvision import transforms

IM_SIZE = 112
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_transforms():
    """Return standard ImageNet-normalized frame transforms for 112x112 face crops."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IM_SIZE, IM_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def frame_extract(path):
    """Yield decoded BGR frames from a video file."""
    vidObj = cv2.VideoCapture(path)
    success = True
    while success:
        success, image = vidObj.read()
        if success:
            yield image


def validate_video(vid_path, train_transforms, count=20):
    """Check whether a video can be decoded into at least `count` valid frame tensors."""
    frames = []
    for frame in frame_extract(vid_path):
        frames.append(train_transforms(frame))
        if len(frames) == count:
            break
    frames = torch.stack(frames)
    return frames[:count]


def number_of_real_and_fake_videos(data_list, csv_path="all_data.csv"):
    """Count REAL and FAKE videos in `data_list` using `csv_path`."""
    lab = pd.read_csv(csv_path, names=["file", "label"])
    fake, real = 0, 0

    for i in data_list:
        temp_video = os.path.basename(i)
        if temp_video in lab["file"].values:
            label = lab.loc[lab["file"] == temp_video, "label"].values[0]
            if label == "FAKE":
                fake += 1
            elif label == "REAL":
                real += 1
        else:
            print(f"Warning: {temp_video} not found in metadata.")

    return real, fake


class video_dataset(Dataset):
    """PyTorch Dataset yielding `(frames_tensor, label)` sequences from face-cropped videos."""

    def __init__(self, video_names, labels, sequence_length=60, transform=None):
        self.video_names = video_names
        self.labels = labels
        self.transform = transform
        self.count = sequence_length

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        video_path = self.video_names[idx]
        frames = []
        temp_video = os.path.split(video_path)[-1]
        label = self.labels.iloc[(self.labels.loc[self.labels["file"] == temp_video].index.values[0]), 1]
        if label == "FAKE":
            label = 0
        if label == "REAL":
            label = 1

        for frame in frame_extract(video_path):
            frames.append(self.transform(frame))
            if len(frames) == self.count:
                break

        frames = torch.stack(frames)
        return frames[:self.count], label


def custom_collate_fn(batch):
    """Zero-pad variable-length frame sequences within a batch to the batch maximum length."""
    max_len = max(len(frames) for frames, _ in batch)
    padded_batch = []
    for frames, label in batch:
        if len(frames) < max_len:
            pad = max_len - len(frames)
            padding = torch.zeros(pad, *frames[0].shape)
            frames = torch.cat([frames, padding], dim=0)
        padded_batch.append((frames, label))
    frames_batch = torch.stack([item[0] for item in padded_batch])
    labels_batch = torch.tensor([item[1] for item in padded_batch])
    return frames_batch, labels_batch
