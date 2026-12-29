import argparse
import glob
import os

import cv2
import face_recognition
import torch
from torch import nn
from torch.cuda.amp import autocast
from tqdm.autonotebook import tqdm

from datasets.video_dataset import build_transforms, frame_extract
from models.deepfake_model import Model

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sm = nn.Softmax(dim=1)


def resolve_video_paths(input_arg):
    """Resolve a single video file, directory, or glob pattern into .mp4 paths."""
    if os.path.isfile(input_arg):
        return [input_arg]
    if os.path.isdir(input_arg):
        return sorted(glob.glob(os.path.join(input_arg, "*.mp4")))
    return sorted(glob.glob(input_arg))


def predict(model, img, device):
    img = img.to(device)
    with torch.no_grad():
        if device.type == "cuda":
            img = img.half()
            model = model.half()
            with autocast():
                _, logits = model(img)
        else:
            _, logits = model(img)

        logits = sm(logits)
        _, prediction = torch.max(logits, 1)
        confidence = logits[:, int(prediction.item())].item() * 100
        return [int(prediction.item()), confidence]


def create_face_videos_and_predict(path_list, out_dir, model, transform, device):
    os.makedirs(out_dir, exist_ok=True)
    results = []

    for path in tqdm(path_list, desc="Processing videos"):
        out_path = os.path.join(out_dir, os.path.basename(path))
        frames = []

        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (112, 112))
        for idx, frame in enumerate(frame_extract(path)):
            try:
                face_locations = face_recognition.face_locations(frame)
                for top, right, bottom, left in face_locations:
                    cropped_face = frame[top:bottom, left:right]
                    resized = cv2.resize(cropped_face, (112, 112))
                    frames.append(transform(resized))
                    out.write(resized)
            except Exception as e:
                print(f"Error during processing frame {idx + 1}: {e}")

        out.release()

        if frames:
            frame_tensor = torch.stack(frames).unsqueeze(0)
            prediction = predict(model, frame_tensor, device)
            results.append((path, prediction))
        else:
            print(f"No faces detected in {path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Deepfake Video Detection Inference")
    parser.add_argument(
        "--input",
        default="qwert/*.mp4",
        help="Input video file, directory, or glob pattern (default: qwert/*.mp4)",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="Directory for cropped face output videos (default: output)",
    )
    parser.add_argument(
        "--model",
        default="train_3_result/checkpoint3.pt",
        help="Path to trained checkpoint (default: train_3_result/checkpoint3.pt)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transforms = build_transforms()

    path_to_videos = resolve_video_paths(args.input)
    if not path_to_videos:
        print(f"No .mp4 videos found for input: {args.input}")
        return

    model = Model(2).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    results = create_face_videos_and_predict(path_to_videos, args.output, model, train_transforms, device)

    print("\nPrediction Results:")
    for path, (label, confidence) in results:
        print(f"{path} - {'REAL' if label == 1 else 'FAKE'} with {confidence:.2f}% confidence")


if __name__ == "__main__":
    main()
