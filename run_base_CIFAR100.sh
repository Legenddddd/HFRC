python main_base.py \
--dataset cifar100 \
--data_root Datasets \
--exp_dir exp/CIFAR100_base \
--arch resnet18 \
--learning_rate 0.01 \
--epochs_base 100 \
--weight_decay 5e-4 \
--momentum 0.9 \
--milestones 60 70 \
--gamma 0.1 \
--batch_size 64 \
--eval_freq 1 \
--save_freq 25 \
--seed 1 \
--gpu 0 \
--inter_class_fusion

