# --- session 0 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 60 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/all_data_session0 \
--gpu 0 \
--current_session 0 

# --- session 1 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 65 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session1 \
--gpu 0 \
--current_session 1 

# --- session 2 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 70 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session2 \
--gpu 0 \
--current_session 2 

# --- session 3 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 75 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session3 \
--gpu 0 \
--current_session 3 

# --- session 4 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 80 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session4 \
--gpu 0 \
--current_session 4 

# --- session 5 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 85 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session5 \
--gpu 0 \
--current_session 5 

# --- session 6 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 90 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session6 \
--gpu 0 \
--current_session 6 

# --- session 7 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 95 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session7 \
--gpu 0 \
--current_session 7 

# --- session 8 ---
python  main_inc_prototype.py \
--arch resnet18 \
--dataset mini_imagenet \
--num_cls 100 \
--batch_size 32 \
--data_root Datasets \
--dir exp/MINI-IMAGENET_base/1 \
--exp_dir exp/MINI-IMAGENET_base/1/classifiers/classifiers_session8 \
--gpu 0 \
--current_session 8 




