import argparse
import time
import math
import random
import os
from os import path, makedirs
from copy import deepcopy

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets
from torch.backends import cudnn

from utils.utils import *

def intra_class_transform(x_1, x_2, y, args):
    size = x_1.shape[1:]
    x_1 = torch.stack([torch.rot90(x_1, k, (2, 3)) for k in [0, 2]], 1).view(-1, *size)
    x_2 = torch.stack([torch.rot90(x_2, k, (2, 3)) for k in [0, 2]], 1).view(-1, *size)
    y = torch.stack([y * 2 + ii for ii in range(2)], 1).view(-1)
    return x_1, x_2, y



def inter_class_fusion(x_1, x_2, y, args, alpha=20.0, mix_times=4):
    batch_size = x_1.size()[0]
    mix_data_1 = []
    mix_data_2 = []
    mix_target = []

    for _ in range(mix_times):
        index = torch.randperm(batch_size).cuda()
        for i in range(batch_size):
            if y[i] != y[index][i]:
                new_label = generate_label(y[i].item(), y[index][i].item(), args)
                lam = np.random.beta(alpha, alpha)
                if lam < 0.4 or lam > 0.6:
                    lam = 0.5
                mix_data_1.append(lam * x_1[i] + (1 - lam) * x_1[index, :][i])
                mix_data_2.append(lam * x_2[i] + (1 - lam) * x_2[index, :][i])
                mix_target.append(new_label)

    new_target = torch.Tensor(mix_target)
    y = torch.cat((y, new_target.cuda().long()), 0)
    for item in mix_data_1:
        x_1 = torch.cat((x_1, item.unsqueeze(0)), 0)
    for item in mix_data_2:
        x_2 = torch.cat((x_2, item.unsqueeze(0)), 0)

    return x_1, x_2, y



def generate_label(y_a, y_b, args):
    current_total_cls_num = args.base_class
    y_a, y_b = y_a, y_b
    assert y_a != y_b
    if y_a > y_b:  # make label y_a smaller than y_b
        tmp = y_a
        y_a = y_b
        y_b = tmp
    label_index = ((2 * current_total_cls_num - y_a - 1) * y_a) / 2 + (y_b - y_a) - 1
    return label_index + current_total_cls_num


def basetrain(session, train_loader, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    progress = ProgressMeter(len(train_loader), [batch_time, losses], prefix="Session: {0} | Epoch: [{1}]".format(session, epoch))
    model.train()
    end = time.time()
    for i, (images, target) in enumerate(train_loader):
        images[0] = images[0].cuda()
        images[1] = images[1].cuda()
        target = target.cuda()
        if args.inter_class_fusion:
            images[0], images[1], target = inter_class_fusion(images[0], images[1], target, args)
        images[0], images[1], target = intra_class_transform(images[0], images[1], target, args)

        loss = 0
        output_1 = model.get_output(images[0])
        output_2 = model.get_output(images[1])
        loss_1 = criterion(output_1, target)
        loss_2 = criterion(output_2, target)
        loss_t = 0.5 * loss_1 + 0.5 + loss_2
        loss = loss + loss_t

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), images[0].size(0))
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

    return losses.avg


