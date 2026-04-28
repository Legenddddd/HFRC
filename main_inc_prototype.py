#!/usr/bin/env python
import argparse
import builtins
import os
import random
import torch
import torch.nn.parallel
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data.distributed
import torchvision.models as models
from tqdm import tqdm
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from alice.dataloader.data_utils import *
import matplotlib.pyplot as plt
import warnings
from alice.model.model_factory import Model

warnings.filterwarnings("ignore")
model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

def get_command_line_parser():
    parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
    parser.add_argument('--data_root', type=str, help='path to dataset directory')
    parser.add_argument('--exp_dir', type=str, help='path to experiment directory')
    parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet50', choices=model_names,
                        help='model architecture: ' + ' | '.join(model_names) + ' (default: resnet50)')
    parser.add_argument('--num_cls', default=10, type=int, metavar='N',
                        help='number of classes in dataset (output dimention of models)')
    parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                        help='number of data loading workers (default: 32)')
    parser.add_argument('--epochs', default=100, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='manual epoch number (useful on restarts)')
    parser.add_argument('-b', '--batch_size', default=256, type=int, metavar='N',
                        help='mini-batch size (default: 256), this is the total '
                             'batch size of all GPUs on the current node when '
                             'using Data Parallel or Distributed Data Parallel')
    parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                        help='evaluate model on validation set')
    parser.add_argument('--world-size', default=-1, type=int,
                        help='number of nodes for distributed training')
    parser.add_argument('--rank', default=-1, type=int, help='node rank for distributed training')
    parser.add_argument('--dist_url', default='tcp://224.66.41.62:23456', type=str,
                        help='url used to set up distributed training')
    parser.add_argument('--seed', default=None, type=int,
                        help='seed for initializing training. ')
    parser.add_argument('--multiprocessing-distributed', action='store_true',
                        help='Use multi-processing distributed training to launch '
                             'N processes per node, which has N GPUs. This is the '
                             'fastest way to use PyTorch for either single node or'
                             'multi node data parallel training')
    parser.add_argument('--gpu', default=None, type=int,
                        help='GPU id to use.')
    parser.add_argument('--dir', default='', type=str, help='path to pretrained checkpoint')
    parser.add_argument('--trial', type=str, default='1', help='trial id')
    parser.add_argument('--dataset', type=str, default='cub200', choices=['mini_imagenet', 'cub200', 'cifar100'])
    parser.add_argument('--current_session', default=0, type=int)
    parser.add_argument('--feat_dim', default=2048, type=int, help='feature dimension')
    parser.add_argument('--inter_class_fusion', action='store_true', help='Fuse the input data to increase the categories.')
    parser.add_argument('--class_transform', default=2, type=int, help='')
    return parser


def get_backbone(dataset, backbone_name, num_cls=10):
    if dataset == 'cifar100' or dataset == 'mini_imagenet':
        from alice.model.resnet_CIFAR import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
    elif dataset == 'cub200':
        from alice.model.resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
    else:
        raise RuntimeError('Something is wrong.')

    models = {'resnet18': ResNet18(low_dim=num_cls),
              'resnet34': ResNet34(low_dim=num_cls),
              'resnet50': ResNet50(low_dim=num_cls),
              'resnet101': ResNet101(low_dim=num_cls),
              'resnet152': ResNet152(low_dim=num_cls)}
    return models[backbone_name]


best_acc1 = 0
def main():
    parser = get_command_line_parser()
    args = parser.parse_args()
    args = set_up_datasets(args)
    print(vars(args))

    if not os.path.exists(args.exp_dir):
        os.makedirs(args.exp_dir)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    global best_acc1
    args.gpu = gpu

    if args.multiprocessing_distributed and args.gpu != 0:
        def print_pass(*args):
            pass
        builtins.print = print_pass

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)
    print("=> creating model '{}'".format(args.arch))
    model = Model(args, pretrained=False)

    for name, param in model.named_parameters():
            param.requires_grad = False

    pretrained = os.path.join(args.dir, 'trial1_session0_best.pth')
    if os.path.isfile(pretrained):
        print("=> loading checkpoint '{}'".format(pretrained))
        checkpoint = torch.load(pretrained, map_location="cpu")
        state_dict = checkpoint['state_dict']

        new_state_dict = dict()
        for old_key, value in state_dict.items():
            if 'trainclassifier' not in old_key:
                new_key = old_key.replace('backbone.', '')
                new_state_dict[new_key] = value

        args.start_epoch = 0
        msg = model.load_state_dict(new_state_dict, strict=False)

        print("=> loaded pre-trained model '{}'".format(pretrained))
    else:
        print("=> no checkpoint found at '{}'".format(pretrained))


    if args.distributed:
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            args.batch_size = int(args.batch_size / ngpus_per_node)
            args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        else:
            model.cuda()
            model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        if args.arch.startswith('alexnet') or args.arch.startswith('vgg'):
            model.features = torch.nn.DataParallel(model.features)
            model.cuda()
        else:
            model = torch.nn.DataParallel(model).cuda()

    cudnn.benchmark = True

    # -------------------------------------------------------------------------------------------------------------------

    trainset, train_loader, testset, testloader = get_incremental_dataset_fs(args, session=args.current_session)

    save_path = os.path.join(args.dir, 'classifiers/old_classifiers.pth')
    direction_save_path = os.path.join(args.dir, 'classifiers/direction.pth')


    if args.current_session == 0:
        class_specific_prototype = []
        transferable_prototype = []
        cls_label = []
        transform = testloader.dataset.transform
        old_cls_avg_feature, cls_avg_feature, cls_avg_feature_index = generate_classifiers(trainset,transform,
                                                                                                         model, args)
        for i in range(len(cls_avg_feature)):
            class_specific_prototype.append(old_cls_avg_feature[i])
            transferable_prototype.append(cls_avg_feature[i])
            cls_label.append(cls_avg_feature_index[i])


        torch.save(dict(old_class_feature=class_specific_prototype, class_feature=transferable_prototype, class_id=cls_label), save_path)

    else:
        old_cls = torch.load(save_path, map_location=lambda storage, loc: storage.cuda(args.gpu))
        class_specific_prototype = old_cls['old_class_feature']
        transferable_prototype = old_cls['class_feature']
        cls_label = old_cls['class_id']
        transform = testloader.dataset.transform
        old_cls_avg_feature, cls_avg_feature, cls_avg_feature_index = generate_classifiers(trainset, transform, model, args)

        for i in range(len(cls_avg_feature)):
            class_specific_prototype.append(old_cls_avg_feature[i])
            transferable_prototype.append(cls_avg_feature[i])
            cls_label.append(cls_avg_feature_index[i])


        torch.save(dict(old_class_feature=class_specific_prototype, class_feature=transferable_prototype,
                        class_id=cls_label), save_path)

        if args.current_session == 1:
            direction_temp = []

            for j in range(0, args.base_class * args.class_transform, 2):
                temp = torch.tensor(0).cuda()
                sum = torch.tensor(0).cuda()

                for i in range(0, len(old_cls_avg_feature), 2):
                    similarity = cosine_similarity(np.asarray(old_cls_avg_feature[i].cpu()),
                                                   np.asarray(class_specific_prototype[j].cpu()))
                    similarity[similarity<0]=0
                    temp = temp + torch.tensor(similarity).cuda() * old_cls_avg_feature[i] / torch.norm(
                        old_cls_avg_feature[i], 2)

                if torch.norm(temp)==0:
                    to = torch.norm(temp)
                else:
                    to = temp/ torch.norm(temp)

                class_specific_prototype[j] = class_specific_prototype[j] - torch.tensor(7).cuda() * to

                direction_temp.append(temp)
                temp = torch.tensor(0).cuda()

                for i in range(1, len(old_cls_avg_feature), 2):

                    similarity = cosine_similarity(np.asarray(old_cls_avg_feature[i].cpu()),
                                                   np.asarray(class_specific_prototype[j+1].cpu()))

                    similarity[similarity<0]=0

                    temp = temp + torch.tensor(similarity).cuda() * old_cls_avg_feature[i] / torch.norm(
                            old_cls_avg_feature[i], 2)

                if torch.norm(temp) == 0:
                    to = torch.norm(temp)
                else:
                    to = temp / torch.norm(temp)

                class_specific_prototype[j+1] = class_specific_prototype[j+1] - torch.tensor(7).cuda() * to

                direction_temp.append(temp)

            torch.save(dict(direction_temp=direction_temp), direction_save_path)
        else:
            old_direction = torch.load(direction_save_path, map_location=lambda storage, loc: storage.cuda(args.gpu))
            direction_temp = old_direction['direction_temp']
            for j in range(0, args.base_class * args.class_transform, 2):
                temp = direction_temp[j]

                for i in range(0, len(old_cls_avg_feature), 2):

                    similarity = cosine_similarity(np.asarray(old_cls_avg_feature[i].cpu()),
                                                   np.asarray(class_specific_prototype[j].cpu()))

                    similarity[similarity<0]=0
                    temp = temp + torch.tensor(similarity).cuda() * old_cls_avg_feature[i] / torch.norm(
                        old_cls_avg_feature[i], 2)

                if torch.norm(temp) == 0:
                    to = torch.norm(temp)
                else:
                    to = temp / torch.norm(temp)

                class_specific_prototype[j] = class_specific_prototype[j] - torch.tensor(7).cuda() * to
                direction_temp[j] = temp

                temp = direction_temp[j+1]

                for i in range(1, len(cls_avg_feature), 2):
                    similarity = cosine_similarity(np.asarray(old_cls_avg_feature[i].cpu()),
                                                   np.asarray(class_specific_prototype[j+1].cpu()))

                    similarity[similarity<0]=0
                    temp = temp + torch.tensor(similarity).cuda() * old_cls_avg_feature[i] / torch.norm(
                            old_cls_avg_feature[i], 2)


                if torch.norm(temp) == 0:
                    to = torch.norm(temp)
                else:
                    to = temp / torch.norm(temp)
                class_specific_prototype[j + 1] = class_specific_prototype[j + 1] - torch.tensor(7).cuda() * to
                direction_temp[j+1] = temp

            torch.save(dict(direction_temp=direction_temp), direction_save_path)

    print('----------------------------- do interference -----------------------------')
    save_path = os.path.join(args.exp_dir, 'result.txt')
    prediction_result, label_list = test_NCM(model, testloader, args, class_specific_prototype, transferable_prototype, save_path)


def generate_classifiers(trainset, transform, model, args):
    model = model.eval()

    trainloader = torch.utils.data.DataLoader(dataset=trainset, batch_size=128, num_workers=8, pin_memory=True, shuffle=False)
    trainloader.dataset.transform = transform

    overall_avg_feature = []
    old_overall_avg_feature = []
    overall_avg_cls = []
    old_final_avg_feature = []
    final_avg_feature = []
    final_avg_cls = []
    embedding_list = []
    old_embedding_list = []
    all_label_list = []

    with torch.no_grad():
        tqdm_gen = tqdm(trainloader)
        for _, batch in enumerate(tqdm_gen, 1):
            data, label = [_.cuda() for _ in batch]
            size = data.shape[1:]
            if args.class_transform > 1:
                data = torch.stack([torch.rot90(data, k, (2, 3)) for k in [0, 2]], 1).view(-1, *size)
                label = torch.stack([label * args.class_transform + ii for ii in range(args.class_transform)], 1).view(-1)

            old_embedding = model.encode(data)
            embedding = model.backbone_encode(data)
            old_embedding_list.append(old_embedding.cpu())
            embedding_list.append(embedding.cpu())
            all_label_list.append(label.cpu())

    old_embedding_list = torch.cat(old_embedding_list, dim=0)
    embedding_list = torch.cat(embedding_list, dim=0)
    all_label_list = torch.cat(all_label_list, dim=0)

    if args.current_session == 0:
        for index in range(args.num_cls*args.class_transform):
            class_index = (all_label_list == index).nonzero()
            old_embedding_this = old_embedding_list[class_index.squeeze(-1)]
            old_embedding_this = old_embedding_this.mean(0, keepdims=True).cuda()
            old_overall_avg_feature.append(old_embedding_this)
            embedding_this = embedding_list[class_index.squeeze(-1)]
            embedding_this = embedding_this.mean(0, keepdims=True).cuda()
            overall_avg_feature.append(embedding_this)
            overall_avg_cls.append(index)

    else:
        for index in range(args.way*args.class_transform):
            class_index = (all_label_list == (args.num_cls*args.class_transform - args.way*args.class_transform + index)).nonzero()
            old_embedding_this = old_embedding_list[class_index.squeeze(-1)]
            old_embedding_this = old_embedding_this.mean(0, keepdims=True).cuda()
            old_overall_avg_feature.append(old_embedding_this)
            embedding_this = embedding_list[class_index.squeeze(-1)]
            embedding_this = embedding_this.mean(0, keepdims=True).cuda()
            overall_avg_feature.append(embedding_this)

            overall_avg_cls.append((args.num_cls*args.class_transform - args.way*args.class_transform + index))


    if args.current_session == 0:
        for index in range(args.num_cls*args.class_transform):
            final_avg_feature.append(overall_avg_feature[index])
            old_final_avg_feature.append(old_overall_avg_feature[index])
            final_avg_cls.append(overall_avg_cls[index])
    else:
        for index in range(args.way*args.class_transform):
            final_avg_feature.append(overall_avg_feature[index])
            old_final_avg_feature.append(old_overall_avg_feature[index])
            final_avg_cls.append(overall_avg_cls[index])


    return old_final_avg_feature, final_avg_feature, final_avg_cls

def test_NCM(model, testloader, args, class_specific_prototype, transferable_prototype, save_path):
    model = model.eval()

    embedding_list = []
    old_embedding_list = []
    label_list = []

    with torch.no_grad():
        tqdm_gen = tqdm(testloader)
        for _, batch in enumerate(tqdm_gen, 1):
            data, label = [_.cuda() for _ in batch]
            size = data.shape[1:]
            if args.class_transform > 1:
                data = torch.stack([torch.rot90(data, k, (2, 3)) for k in [0, 2]], 1).view(-1, *size)
            old_embedding = model.encode(data)
            embedding = model.backbone_encode(data)
            embedding_list.append(embedding.cpu())
            old_embedding_list.append(old_embedding.cpu())
            label_list.append(label.cpu())
    embedding_list = torch.cat(embedding_list, dim=0).cpu()
    old_embedding_list = torch.cat(old_embedding_list, dim=0).cpu()
    embedding_list = torch.nn.functional.normalize(embedding_list, p=2, dim=-1)
    label_list = torch.cat(label_list, dim=0).cpu()

    for i in range(len(transferable_prototype)):
        transferable_prototype[i] = transferable_prototype[i].view(-1)
    proto_list = torch.stack(transferable_prototype, dim=0).cpu()
    proto_list = torch.nn.functional.normalize(proto_list, p=2, dim=-1)

    for i in range(len(class_specific_prototype)):
        class_specific_prototype[i] = class_specific_prototype[i].view(-1)
    old_proto_list = torch.stack(class_specific_prototype, dim=0).cpu()
    old_proto_list = torch.nn.functional.normalize(old_proto_list, p=2, dim=-1)


    pairwise_distance = pairwise_distances(np.asarray(embedding_list), np.asarray(proto_list), metric='cosine')
    agg_preds = 0
    for j in range(args.class_transform):
        agg_preds = agg_preds + pairwise_distance[j::args.class_transform, j::args.class_transform] / args.class_transform

    agg_preds = np.argmin(agg_preds, axis=1)
    old_pairwise_distance = pairwise_distances(np.asarray(old_embedding_list), np.asarray(old_proto_list), metric='cosine')
    old_agg_preds = 0
    for j in range(args.class_transform):
        old_agg_preds = old_agg_preds + old_pairwise_distance[j::args.class_transform,
                                j::args.class_transform] / args.class_transform

    old_agg_preds = np.argmin(old_agg_preds, axis=1)
    agg_preds = np.where(agg_preds < args.base_class, old_agg_preds, agg_preds)
    label_list = np.asarray(label_list)
    total_acc = np.sum(agg_preds == label_list) / float(len(label_list))

    num_of_img_per_task = [0] * args.sessions
    correct_prediction_per_task = [0] * args.sessions
    acc_list = [0.0] * args.sessions

    avg_inc = 0
    for i in range(args.sessions):
        if i == 0:
            start_class = 0
            end_class = args.base_class
        else:
            start_class = args.base_class + (i - 1) * args.way
            end_class = args.base_class + i * args.way

        for k in range(len(label_list)):
            if start_class <= label_list[k] < end_class:
                num_of_img_per_task[i] = num_of_img_per_task[i] + 1
                if label_list[k] == agg_preds[k]:
                    correct_prediction_per_task[i] = correct_prediction_per_task[i] + 1

        if num_of_img_per_task[i] != 0:
            acc_list[i] = correct_prediction_per_task[i] / num_of_img_per_task[i]
            if i != 0:
                avg_inc = avg_inc + acc_list[i]

    avg_inc = avg_inc / args.current_session if args.current_session > 0 else 1


    print('TEST, total average accuracy={:.4f}'.format(total_acc))
    print('TEST, inc average accuracy={:.4f}'.format(avg_inc))
    print('TEST, task-wise correct prediction: {0}'.format(correct_prediction_per_task))
    print('TEST, task-wise number of images: {0}'.format(num_of_img_per_task))
    print('TEST, task-wise accuracy: {0}'.format(acc_list))

    if save_path != None:
        txt_file = open(save_path, mode='w')
        txt_file.write('TEST, total average accuracy={:.4f}\n'.format(total_acc))
        txt_file.write('TEST, inc average accuracy={:.4f}\n'.format(avg_inc))
        txt_file.write('TEST, task-wise correct prediction: {0}\n'.format(correct_prediction_per_task))
        txt_file.write('TEST, task-wise number of images: {0}\n'.format(num_of_img_per_task))
        txt_file.write('TEST, task-wise accuracy: {0}\n'.format(acc_list))

    return agg_preds, label_list



if __name__ == '__main__':
    main()
