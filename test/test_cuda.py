import torch

# test cuda version, also shows if cuda or cpu is used
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.current_device())