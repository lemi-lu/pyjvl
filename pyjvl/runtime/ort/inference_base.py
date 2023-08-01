'''
Copyright (C) 2022 JABIL

'''
import os
import os.path as osp
import onnxruntime as ort
import numpy as np
import torch
from pyjvl.core.data.dataset import BaseDataset
from copy import deepcopy
from torch.utils.data import DataLoader
from typing import List, Dict
from pyjvl.core.utilities import tqdm, obj_from_pkl


PROVIDER_DICT = {
    'cpu':'CPUExecutionProvider',
    'cuda': 'CUDAExecutionProvider',
    'trt': 'TensorrtExecutionProvider',
    'openvino': 'OpenVINOExecutionProvider',
}


class OrtBase:
    def __init__(self, model_path, devices=['cuda', 'cpu'], **kwargs):
        """
        Args:
            model_path: onnx model path, one of ['.jdl', '.npy']
            devices: can be any combination of ['cpu', 'cuda', 'trt', 'openvino']
            sess_options: inference session options
            provider_options: provider options
            trt_cache_path: trt engine file cache path
            batch_size: onnxruntime inference batch_size
        """
        model_path = str(model_path)
        assert model_path[-4:] in ['.jdl', '.npy']
        if model_path[-4:] == '.jdl':
            self.model_data = obj_from_pkl(model_path)
            model_param = self.model_data["model"]
            self.data_info = self.model_data["data_info"]
            self.engine_type = self.model_data["engine_type"]
            # self.inf_class = self.model_data["inf_class"]
        else: # Compatible with old *.npy model file
            self.model_data = np.load(model_path, allow_pickle=True)
            model_param = self.model_data[1]
            self.data_info = self.model_data[0]
            self.engine_type = self.model_data[2]['model_type'] if len(self.model_data) >= 3 else None
        self.devices = devices
        self.sess = self._init_ort_session(model_param, devices, **kwargs)
        self.input_name = self.sess.get_inputs()[0].name
        # self.output_name = self.sess.get_outputs()[0].name

        # Warmup the model
        input_shape = self.sess.get_inputs()[0].shape
        input_shape = [1 if isinstance(item, str) else item for item in input_shape]
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        self.forward(dummy_input)

    def _init_ort_session(self, onnx_model_path, devices, **kwargs):
        available_prs = ort.get_available_providers()
        if devices is not None:
            providers = [PROVIDER_DICT[dev] for dev in devices
                            if PROVIDER_DICT[dev] in available_prs]
        else:
            providers=[ ("CUDAExecutionProvider", {"cudnn_conv_use_max_workspace": "1", "cudnn_conv_algo_search": "EXHAUSTIVE"}), "CPUExecutionProvider"]

        sess_options = kwargs.get('sess_options', None)
        provider_options = kwargs.get('provider_options', None)
        if self.engine_type == ".trt":
            trt_cache_path = kwargs.get('trt_cache_path', None)
            # TensorRT cache dir
            if trt_cache_path is None:
                trt_cache_path = osp.abspath(osp.dirname(onnx_model_path))
            os.environ['ORT_TENSORRT_ENGINE_CACHE_ENABLE'] = '1'
            os.environ['ORT_TENSORRT_CACHE_PATH'] = trt_cache_path

        if sess_options is None:
            sess_options = ort.SessionOptions()
            if 'openvino' in providers:
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            else:
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        return ort.InferenceSession(onnx_model_path,
                                    providers=providers,
                                    sess_options=sess_options,
                                    provider_options=provider_options)

    def forward(self, img):
        '''
        img size : n, c, h, w  type: tensor
        '''
        if not isinstance(img, np.ndarray):
            img = img.cpu().numpy()
        # outputs = self.sess.run([self.output_name], {self.input_name: img})
        outputs = self.sess.run(None, {self.input_name: img})
        return outputs[0] if len(outputs)==1 else outputs

    def get_data_info(self):
        return self.data_info

    def predict(self, imgs):
        out = self.forward(imgs)
        return out

    def predict_dataloader(self, dataloader: DataLoader, **kwargs) -> List[Dict]:
        outputs = []
        for images, infos in tqdm(dataloader, desc='ort predict'):
            images = images.cpu()
            outs = self.predict(images)
            outputs = outputs + outs
        return outputs

    def predict_dataset(self, dataset: BaseDataset,
                        bs=2, num_workers=2, **kwargs):
        '''
        post_process_fn:
            partical(Detection.post_process, **)
            partical(Classification.post_process, **)
            ...
        '''
        dataset.clean_predict_infos()
        tmp_dataset = deepcopy(dataset)
        for info in tmp_dataset.infos:
            info.split_type = "val"
        dm = tmp_dataset.to_data_module(bs, num_workers=num_workers)

        predict_outputs = self.predict_dataloader(dm.val_dataloader(), **kwargs)

        for i in range(len(dataset.infos)):
            info = dataset.infos[i]
            pred_info = predict_outputs[i]
            dataset.infos[i] = info + pred_info
        return dataset




