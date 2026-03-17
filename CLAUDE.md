# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# 注意事项
请使用第一性原理思考。你不能总是假设我非常清楚自己想要什么和该怎么得到。请保持审慎，从原始需求和问题出发，如果动机和目标不清晰，停下来和我讨论。如果目标清晰但是路径不是最短，告诉我，并且建议更好的办法


## Notes
环境：conda activate emg

数据集位置：/data/PR_Set_v1
- Update this file as the project evolves
- Document new commands and architectural decisions when they are added


 # 训练所有 20 个 fold
  python train.py --config config/train_config.json --gpu 0

  # 只训练某个 fold（例如 fold 3，即留 Subject 03 做测试）
  python train.py --config config/train_config.json --gpu 0 --fold 3

  # 断点续训
  python train.py --config config/train_config.json --gpu 0 --resume

  # 查看 tensorboard
  tensorboard --logdir /home/maxinyi/EMG_ssl/logs/tensorboard/resnet1d_loso/ --port 6006