'''
Copyright (C) 2022 JABIL

'''


import onnx
import onnxruntime as rt
import numpy as np
import torch


class OnnxBaseInference():

    def __init__(self, model_path):
        self.onnx_info = np.load(str(model_path), allow_pickle=True)
        self.onnx_path = str(model_path).replace('.npy', '.onnx')
        onnx.save(self.onnx_info[1], self.onnx_path)
        self.sess = rt.InferenceSession(self.onnx_path,
                                   providers=['TensorrtExecutionProvider', 'CUDAExecutionProvider',
                                              'CPUExecutionProvider'])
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







