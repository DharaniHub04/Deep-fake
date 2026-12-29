import glob
import random
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from datasets.video_dataset import (
    build_transforms,
    custom_collate_fn,
    number_of_real_and_fake_videos,
    validate_video,
    video_dataset,
)
from models.deepfake_model import Model
from utils.metrics import (
    AverageMeter,
    calculate_accuracy,
    plot_accuracy,
    plot_loss,
    print_confusion_matrix,
)


def train_epoch(epoch, num_epochs, data_loader, model, criterion, optimizer):
    model.train()
    losses = AverageMeter()
    accuracies = AverageMeter()
    for i, (inputs, targets) in enumerate(data_loader):
        if torch.cuda.is_available():
            targets = targets.type(torch.cuda.LongTensor)
            inputs = inputs.cuda()
        _, outputs = model(inputs)
        loss = criterion(outputs, targets.type(torch.cuda.LongTensor))
        acc = calculate_accuracy(outputs, targets.type(torch.cuda.LongTensor))
        losses.update(loss.item(), inputs.size(0))
        accuracies.update(acc, inputs.size(0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sys.stdout.write(
            "\r[Epoch %d/%d] [Batch %d / %d] [Loss: %f, Acc: %.2f%%]"
            % (epoch, num_epochs, i, len(data_loader), losses.avg, accuracies.avg)
        )
    torch.save(model.state_dict(), "checkpoint3.pt")
    return losses.avg, accuracies.avg


def test(epoch, model, data_loader, criterion):
    print("Testing")
    model.eval()
    losses = AverageMeter()
    accuracies = AverageMeter()
    pred = []
    true = []
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(data_loader):
            if torch.cuda.is_available():
                targets = targets.cuda().type(torch.cuda.FloatTensor)
                inputs = inputs.cuda()
            _, outputs = model(inputs)
            loss = torch.mean(criterion(outputs, targets.type(torch.cuda.LongTensor)))
            acc = calculate_accuracy(outputs, targets.type(torch.cuda.LongTensor))
            _, p = torch.max(outputs, 1)
            true += (targets.type(torch.cuda.LongTensor)).detach().cpu().numpy().reshape(len(targets)).tolist()
            pred += p.detach().cpu().numpy().reshape(len(p)).tolist()
            losses.update(loss.item(), inputs.size(0))
            accuracies.update(acc, inputs.size(0))
            sys.stdout.write(
                "\r[Batch %d / %d]  [Loss: %f, Acc: %.2f%%]"
                % (i, len(data_loader), losses.avg, accuracies.avg)
            )
        print("\nAccuracy {}".format(accuracies.avg))
    return true, pred, losses.avg, accuracies.avg


def main():
    train_transforms = build_transforms()
    video_fil = (
        glob.glob("FF_Face_only_data/*.mp4")
        + glob.glob("Face_only_data/*.mp4")
        + glob.glob("Real_Face_only_data/*.mp4")
    )

    count = 0
    for i in video_fil:
        try:
            count += 1
            validate_video(i, train_transforms)
        except Exception:
            print("Number of video processed: ", count, " Remaining : ", len(video_fil) - count)
            print("Corrupted video is : ", i)

    random.shuffle(video_fil)
    random.shuffle(video_fil)

    frame_count = []
    valid_video_files = []
    for video_file in video_fil:
        cap = cv2.VideoCapture(video_file)
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if cnt < 100:
            continue
        valid_video_files.append(video_file)
        frame_count.append(cnt)

    print("Total no of video: ", len(frame_count))
    print("Average frame per video:", np.mean(frame_count))

    labels = pd.read_csv("all_data.csv", names=["file", "label"])
    split_idx = int(0.8 * len(valid_video_files))
    train_videos = valid_video_files[:split_idx]
    valid_videos = valid_video_files[split_idx:]
    print("train : ", len(train_videos))
    print("test : ", len(valid_videos))
    print("TRAIN: ", "Real:", number_of_real_and_fake_videos(train_videos)[0], " Fake:", number_of_real_and_fake_videos(train_videos)[1])
    print("TEST: ", "Real:", number_of_real_and_fake_videos(valid_videos)[0], " Fake:", number_of_real_and_fake_videos(valid_videos)[1])

    train_data = video_dataset(train_videos, labels, sequence_length=10, transform=train_transforms)
    val_data = video_dataset(valid_videos, labels, sequence_length=10, transform=train_transforms)
    train_loader = DataLoader(train_data, batch_size=4, shuffle=True, num_workers=4, collate_fn=custom_collate_fn)
    valid_loader = DataLoader(val_data, batch_size=4, shuffle=True, num_workers=4, collate_fn=custom_collate_fn)

    model = Model(2).cuda()
    lr = 1e-5
    num_epochs = 20
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss().cuda()

    train_loss_avg, train_accuracy, test_loss_avg, test_accuracy = [], [], [], []
    true, pred = [], []

    for epoch in range(1, num_epochs + 1):
        l, acc = train_epoch(epoch, num_epochs, train_loader, model, criterion, optimizer)
        train_loss_avg.append(l)
        train_accuracy.append(acc)
        true, pred, tl, t_acc = test(epoch, model, valid_loader, criterion)
        test_loss_avg.append(tl)
        test_accuracy.append(t_acc)

    plot_loss(train_loss_avg, test_loss_avg, len(train_loss_avg))
    plot_accuracy(train_accuracy, test_accuracy, len(train_accuracy))
    print(confusion_matrix(true, pred))
    print_confusion_matrix(true, pred)


if __name__ == "__main__":
    main()
