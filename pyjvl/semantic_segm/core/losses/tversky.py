"""
使用不平衡数据进行训练会导致严重偏向高精度但低召回率的预测
基于Tversky指数的广义损失函数解决了三维全卷积神经网络训练中数据不平衡的问题，在精度和召回之间取得了较好的折衷
通过修改loss函数可以解决不平衡的分类目标
"""


def tversky_loss(inputs, targets, beta=0.7):
    batch_size = targets.size(0)
    loss = 0.0

    for i in range(batch_size):
        prob = inputs[i]
        ref = targets[i]

        alpha = 1.0 - beta

        tp = (ref * prob).sum()
        fp = ((1 - ref) * prob).sum()
        fn = (ref * (1 - prob)).sum()
        tversky = tp / (tp + alpha * fp + beta * fn)
        loss = loss + (1 - tversky)
    return loss / batch_size
