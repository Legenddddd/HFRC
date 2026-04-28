import torch
from tqdm import tqdm
from sklearn.metrics.pairwise import pairwise_distances

from alice.dataloader.data_utils import *


class NCMValidation(object):
    def __init__(self, args, model):
        self.model = model
        self.device = torch.device('cuda' if next(model.parameters()).is_cuda else 'cpu')
        self.args = args
        self.train_set, self.train_dataloader, _, self.val_dataloader = get_validation_dataloader(args)

    def _retrieval(self):
        transferable_prototype = []
        avg_cls = []
        embedding_list = []
        all_label_list = []
        validation_embedding_list = []
        validation_label_list = []
        self.model.eval()
        if str(self.device) == 'cuda':
            torch.cuda.empty_cache()

        print('acquiring class-wise feature prototype from training data ...')
        with torch.no_grad():
            tqdm_gen = tqdm(self.train_dataloader)
            for _, batch in enumerate(tqdm_gen, 1):
                data, label = [_.cuda() for _ in batch]
                size = data.shape[1:]
                data = torch.stack([torch.rot90(data, k, (2, 3)) for k in [0, 2]], 1).view(-1, *size)
                label = torch.stack([label * 2 + ii for ii in range(2)], 1).view(-1)
                embedding = self.model(data)
                embedding_list.append(embedding.cpu())
                all_label_list.append(label.cpu())
        embedding_list = torch.cat(embedding_list, dim=0)

        all_label_list = torch.cat(all_label_list, dim=0)

        for index in range(self.args.base_class*2):
            class_index = (all_label_list == index).nonzero()
            embedding_this = embedding_list[class_index.squeeze(-1)]
            embedding_this = embedding_this.mean(0, keepdims=True).cuda()
            transferable_prototype.append(embedding_this)
            avg_cls.append(index)

        for i in range(len(transferable_prototype)):
            transferable_prototype[i] = transferable_prototype[i].view(-1)
        proto_list = torch.stack(transferable_prototype, dim=0).cpu()
        proto_list = torch.nn.functional.normalize(proto_list, p=2, dim=-1)

        print('acquiring feature prototype for testing data ...')
        with torch.no_grad():
            tqdm_gen = tqdm(self.val_dataloader)
            for _, batch in enumerate(tqdm_gen, 1):
                data, label = [_.cuda() for _ in batch]
                size = data.shape[1:]
                data = torch.stack([torch.rot90(data, k, (2, 3)) for k in [0, 2]], 1).view(-1, *size)
                embedding = self.model(data)
                validation_embedding_list.append(embedding.cpu())
                validation_label_list.append(label.cpu())

        validation_embedding_list = torch.cat(validation_embedding_list, dim=0).cpu()
        validation_embedding_list = torch.nn.functional.normalize(validation_embedding_list, p=2, dim=-1)
        validation_label_list = torch.cat(validation_label_list, dim=0).cpu()
        validation_label_list = np.asarray(validation_label_list)

        pairwise_distance = pairwise_distances(np.asarray(validation_embedding_list), np.asarray(proto_list), metric='cosine')
        agg_preds = 0
        for j in range(2):
            agg_preds = agg_preds + pairwise_distance[j::2, j::2] / 2
        agg_preds = np.argmin(agg_preds, axis=1)
        top1 = np.sum(agg_preds == validation_label_list) / float(len(validation_label_list))
        return top1

    def eval(self):
        return self._retrieval()
