#!/bin/bash

# DP w. GelSight Emb. (Peeling)
#python eval_real_robot_flexiv.py \
#      --config-name train_diffusion_unet_real_image_workspace \
#      task=real_peel_image_gelsight_emb_absolute_12fps \
#      +task.env_runner.output_dir=/path/for/saving/videos \
#      +ckpt_path=/path/to/dp/checkpoint

# RDP w. Force (Peeling)
#!/bin/bash

# RDP w. Force (Folding)
python eval_real_robot_flexiv.py \
      --config-name train_latent_diffusion_unet_real_image_workspace \
      task=unt_fold \
      at=at_unt_fold \
      at_load_dir=/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.23/10.21.09_train_vae_at_unt_fold_0323102105/checkpoints \
      +task.env_runner.output_dir=/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/eval_videos \
      +ckpt_path=/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.23/11.26.01_train_latent_diffusion_unet_image_unt_fold/checkpoints/latest.ckpt

# Offline inference on dataset samples (no real robot / no ROS)
# python eval_offline_dataset.py \
#       --config-name train_latent_diffusion_unet_real_image_workspace \
#       task=unt_fold \
#       at=at_unt_fold \
#       at_load_dir=/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.20/10.07.21_train_vae_at_unt_fold_0320100712/checkpoints \
#       +ckpt_path=/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.21/00.03.10_train_latent_diffusion_unet_image_unt_fold/checkpoints/latest.ckpt \
#       +sample_idx=0 \
#       +num_samples=1 \
#       +eval_device=cuda:0