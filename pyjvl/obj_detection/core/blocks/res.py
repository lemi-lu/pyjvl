'''
Copyright (C) 2022 JABIL

'''

from torch import nn


class Residual(nn.Module):

    def __init__(self, fn, alpha=0.1):
        super().__init__()
        self.alpha = alpha
        self.fn = fn

    def forward(self, x):
        return x + self.alpha * self.fn(x)
