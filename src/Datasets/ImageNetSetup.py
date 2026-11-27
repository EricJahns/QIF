from datasets import load_dataset

# export HF_HOME="~/../../scratch/mpaul/huggingface"

dataset = load_dataset("imagenet-1k", split='train')