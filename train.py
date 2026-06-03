"""train.py — alias for run.py.

The assignment text refers to the training script as both ``run.py`` and
``train.py`` in different places. ``run.py`` is the real implementation; this
thin wrapper exists so either name works identically:

    python train.py --model resnet18 --dataset cifar10 --epochs 20 --batch_size 64 --train
"""

from run import main

if __name__ == "__main__":
    main()
