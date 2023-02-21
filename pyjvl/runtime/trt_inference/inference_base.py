'''
Copyright (C) 2023 JABIL

'''
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt

import numpy as np
import torch


class TrtBaseInference():
    def __init__(self, model_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.trt_info = np.load(str(model_path), allow_pickle=True)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.trt_info[1])
        self.context = self.engine.create_execution_context()
        self.h_input = cuda.pagelocked_empty(trt.volume(self.context.get_binding_shape(0)), dtype=np.float32)
        self.h_output = cuda.pagelocked_empty(trt.volume(self.context.get_binding_shape(1)), dtype=np.float32)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)
        self.stream = cuda.Stream()
        self.out_size = self.context.get_binding_shape(1)

    def forward(self, img):
        '''
        img  size : n, c, h, w  type: tensor
        '''
        img = img.cpu().numpy()
        np.copyto(self.h_input, img.ravel())
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
        self.context.execute_async_v2(bindings=[int(self.d_input), int(self.d_output)],
                                      stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()
        out = torch.from_numpy(self.h_output.reshape(self.out_size))
        return out

    def get_data_info(self):
        return self.trt_info[0]






