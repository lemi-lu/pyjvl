'''
Copyright (C) 2022 JABIL

'''
import onnxruntime as rt
import numpy as np
import torch


class OrtBase:

    def __init__(self, model_path):
        self.onnx_info = np.load(str(model_path), allow_pickle=True)
        self.sess = rt.InferenceSession(self.onnx_info[1], providers=['CUDAExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

    def forward(self, img):
        '''
        img size : n, c, h, w  type: tensor
        '''
        img = img.cpu().numpy()
        pred_onnx = self.sess.run([self.output_name], {self.input_name: img})
        out = torch.from_numpy(pred_onnx[0])
        return out

    def get_data_info(self):
        return self.onnx_info[0]







