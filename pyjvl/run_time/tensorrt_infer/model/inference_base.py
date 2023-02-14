import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt

import numpy as np
import torch
class TrtBaseInference():
    def __init__(self, model_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(str(model_path), 'rb') as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.h_input = cuda.pagelocked_empty(trt.volume(self.context.get_binding_shape(0)), dtype=np.float32)
        self.h_output = cuda.pagelocked_empty(trt.volume(self.context.get_binding_shape(1)), dtype=np.float32)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)
        self.stream = cuda.Stream()

    def forward(self, img, out_size):

        imgdata = img.cpu().numpy()
        np.copyto(self.h_input, imgdata.ravel())
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
        self.context.execute_async_v2(bindings=[int(self.d_input), int(self.d_output)],
                                      stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()
        out = torch.from_numpy(self.h_output.reshape(out_size))
        return out





