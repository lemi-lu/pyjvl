'''
Copyright (C) 2022 JABIL

'''
import sys
from copy import deepcopy
from typing import Any, Tuple, Optional, List, Union, Dict, Callable

import pytorch_lightning as pl
import torch.nn as nn
try:
    from pytorch_lightning.utilities.types import _LRScheduler
except:
    from pytorch_lightning.utilities.types import LRScheduler as _LRScheduler
from torch.optim import Optimizer

from pyjvl.core.optimizers.optimizers import _OPTIMIZERS_REGISTRY
from pyjvl.core.optimizers.schedulers import _SCHEDULERS_REGISTRY
from pyjvl.core.registry import Registry
from pyjvl.core.utilities.apply_func import get_callable_dict
from pyjvl.core.utilities.file import obj_from_pkl, obj_to_pkl


class GeneralModel(pl.LightningModule):
    """General model.

    """

    optimizers_registry: Registry = _OPTIMIZERS_REGISTRY
    lr_schedulers_registry: Registry = _SCHEDULERS_REGISTRY

    def __init__(self,
                 learning_rate: float = None,
                 optimizer: str = "Adam",
                 lr_scheduler: Union[str, Callable] = None,
                 metrics=None):
        from pyjvl._C.libjvl import verify_license
        _c = 0
        if verify_license(5, _c, _c) != 0:
            sys.exit(-1)
        super().__init__()
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        self.train_metrics = nn.ModuleDict({} if metrics is None else get_callable_dict(metrics))
        self.val_metrics = nn.ModuleDict({} if metrics is None else get_callable_dict(deepcopy(metrics)))
        self.test_metrics = nn.ModuleDict({} if metrics is None else get_callable_dict(deepcopy(metrics)))
        self.learning_rate = learning_rate

    def configure_optimizers(self) -> Union[Optimizer, Tuple[List[Optimizer], List[_LRScheduler]]]:
        """Implement how optimizer and optionally learning rate schedulers should be configured."""

        optimizers_kwargs: Dict[str, Any] = {}
        if isinstance(self.optimizer, str):
            optimizer_fn = self.get_optimizer_from_registry(self.optimizer.lower())
        else:
            raise TypeError(f"The optimizer must be a str. but get {type(self.optimizer)}")

        if self.learning_rate is not None:
            optimizers_kwargs["lr"] = self.learning_rate

        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        optimizer: Optimizer = optimizer_fn(model_parameters, **optimizers_kwargs)
        if self.lr_scheduler is not None:
            return self._instantiate_lr_scheduler(optimizer, self.learning_rate,
                                                  self.trainer.max_steps,
                                                  self.trainer.max_epochs)
        return optimizer

    @classmethod
    def available_optimizers(cls) -> List[str]:
        """Returns a list containing the keys of the available Optimizers."""
        registry: Optional[Registry] = getattr(cls, "optimizers_registry", None)
        if registry is None:
            return []
        return registry.available_keys()

    @classmethod
    def available_lr_schedulers(cls) -> List[str]:
        """Returns a list containing the keys of the available LR schedulers."""
        registry: Optional[Registry] = getattr(cls, "lr_schedulers_registry", None)
        if registry is None:
            return []
        return registry.available_keys()

    @classmethod
    def available_backbones(cls, ) -> List[str]:
        registry: Optional[Registry] = getattr(cls, "backbones", None)
        if registry is not None:
            return registry.available_keys()
        return []

    @classmethod
    def available_heads(cls) -> List[str]:
        registry: Optional[Registry] = getattr(cls, "heads", None)
        if registry is None:
            return []
        return registry.available_keys()

    @classmethod
    def get_backbone_from_registry(cls, backbone_key: str) -> nn.Module:
        if backbone_key not in cls.available_backbones():
            raise KeyError(
                f"Can not find backbone with key: {backbone_key}, "
                f"available backbones could be one of {cls.available_backbones()}, "
            )
        registry: Optional[Registry] = getattr(cls, "backbones", None)
        return registry.get(backbone_key)

    @classmethod
    def get_head_from_registry(cls, head_key: str) -> Any:
        if head_key not in cls.available_heads():
            raise KeyError(
                f"Can not find head with key: {head_key}, "
                f"available head could be one of {cls.available_heads()}"
            )
        registry: Optional[Registry] = getattr(cls, "heads", None)
        return registry.get(head_key)

    @classmethod
    def get_optimizer_from_registry(cls, optimizer_key: str) -> Optimizer:
        if optimizer_key.lower() not in cls.available_optimizers():
            raise KeyError(
                f"Can not find optimizer with key: {optimizer_key}, "
                f"available optimizers could be one of {cls.available_optimizers()}, "
            )
        optimizer_fn = cls.optimizers_registry.get(optimizer_key.lower())
        return optimizer_fn

    @classmethod
    def get_lr_scheduler_from_registry(cls, lr_scheduler_key: str) -> Dict[str, Any]:
        if lr_scheduler_key.lower() not in cls.available_lr_schedulers():
            raise KeyError(
                f"Can not find scheduler with key: {lr_scheduler_key}, "
                f"available schedulers could be one of {cls.available_lr_schedulers()}, "
            )
        lr_scheduler_fn = cls.lr_schedulers_registry.get(lr_scheduler_key.lower(),
                                                         with_arguments=True)
        return deepcopy(lr_scheduler_fn)

    def _instantiate_lr_scheduler(self, optimizer: Optimizer, learning_rate:float,
                                  max_steps: int, max_epochs: int) -> Dict[str, Any]:

        # set `interval` according to `max_steps` and `max_epochs` config.
        if max_steps == -1 or max_steps is None:
            interval = "epoch"
            if max_epochs is None or max_epochs == -1:
                rounds = 1000
            else:
                rounds = max_epochs
        else:
            interval = "step"
            rounds = max_steps


        default_scheduler_config = {
            "scheduler": None,
            "name": None,
            "interval": interval,
            "frequency": 1,
            "monitor": None,
            "strict": True,
        }
        if isinstance(self.lr_scheduler, str):
            lr_scheduler_data = self.get_lr_scheduler_from_registry(self.lr_scheduler)
            lr_scheduler_fn = lr_scheduler_data.module
            lr_scheduler_config = default_scheduler_config
            ls_scheduler_presets = deepcopy(lr_scheduler_data.kwargs)
            for key, value in lr_scheduler_config.items():
                lr_scheduler_config[key] = ls_scheduler_presets.pop(key, None) or value

        elif isinstance(self.lr_scheduler, Callable):
            lr_scheduler_fn = self.lr_scheduler
            lr_scheduler_config = default_scheduler_config
        else:
            raise TypeError(f"The scheduler must be a str or callable object. but get {type(self.lr_scheduler)}")

        # Return a scheduler config or callable
        lr_scheduler: Union[_LRScheduler, Dict[str, Any]] = lr_scheduler_fn(optimizer=optimizer,
                                                                            learning_rate=learning_rate,
                                                                            rounds = rounds)

        if isinstance(lr_scheduler, Dict):
            return lr_scheduler

        lr_scheduler_config["scheduler"] = lr_scheduler
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler_config
        }

    def export_onnx(self, onnx_path, input_shape, ret_onnx=True, **kwargs):
        '''
        onnx_path: (str) onnx model path
        input_shape: (tuple) model input shape
        '''
        import torch, onnx
        import onnxsim
        if onnxsim.__version__ > '0.4.17':
            print("WARNING: suggest to use onnxsim==0.4.17")
        _kwargs = dict()
        _kwargs['opset_version'] = kwargs.get('opset_version', 11)
        _kwargs['export_params'] = kwargs.get('export_params', True)
        _kwargs['input_names'] = kwargs.get('input_names', ['inputs'])
        _kwargs['output_names'] = kwargs.get('output_names', ['outputs'])
        _kwargs['dynamic_axes'] = kwargs.get('dynamic_axes', {'inputs': {0: 'batch_size'},
                                                             'outputs': {0: 'batch_size'}})
        _kwargs['do_constant_folding'] = kwargs.get('do_constant_folding', True)
        _kwargs['verbose'] = kwargs.get('verbose', True)

        input_sample = torch.randn(input_shape)
        self.cpu()
        self.to_onnx(onnx_path, input_sample, **_kwargs)
        if ret_onnx:
            onnx_model = onnx.load(onnx_path)
            onnx_simp, check = onnxsim.simplify(onnx_model)
            onnx_simp = onnx_simp.SerializeToString()
            return onnx_simp

    @classmethod
    def export_trt_engine(cls, onnx_file_path, input_shape, engine_file_path=None, max_batchsize=1, **kwargs):
        """Takes an ONNX file and creates a TensorRT engine file. just verify OK in TensorRT-8.5.3.x
        input_shape: [N, C, H, W]
        """
        import tensorrt as trt
        import os

        EXPLICIT_BATCH = 1 << (int)(
            trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        TRT_LOGGER = trt.Logger()
        with trt.Builder(TRT_LOGGER) as builder, builder.create_network(
                EXPLICIT_BATCH) as network, builder.create_builder_config() as config, trt.OnnxParser(
                network, TRT_LOGGER) as parser:
            config.max_workspace_size = 1 << 28  # 256MiB
            builder.max_batch_size = max_batchsize
            # Parse model file
            if not os.path.exists(onnx_file_path):
                print(f"ONNX file {onnx_file_path} not found, should run self.export_onnx() firstly")
                return None
            with open(onnx_file_path, "rb") as model:
                print("parsing ONNX file ...")
                if not parser.parse(model.read()):
                    print("ERROR: Failed to parse the ONNX file.")
                    for error in range(parser.num_errors):
                        print(parser.get_error(error))
                    return None

            # *.onnx is generated with different batch size.
            # but here to Reshape input to batch size 1
            network.get_input(0).shape = input_shape
            print(f"Build a TRT engine from file {onnx_file_path}...")
            engine_bytes = None
            try:
                engine_bytes = builder.build_serialized_network(network, config)
            except AttributeError:
                engine = builder.build_engine(network, config)
                engine_bytes = engine.serialize()
                del engine
            assert engine_bytes
            if engine_file_path is None:
                engine_file_path = onnx_file_path.replace(".onnx", ".trt")
            print(f"Converted. TRT engine file: {engine_file_path}")
            with open(engine_file_path, "wb") as f:
                f.write(engine_bytes)
            return engine_bytes

    def export_runtime_model(self, out_model_path, input_shape, engine_type=".onnx", **kwargs):
        """
        export_runtime_model() and OrtBase() shoube be consistent.
        Param:
            out_model_path: str, should be *.jdl file
            input_shape:[n,c,h,w]
            engine_type: one of ['.onnx', '.trt', '.ovn']
        Output:
            out_model_path: *.jdl file
            tmp_file: *.onnx, *.trt
        """
        out_model_path = str(out_model_path)
        assert out_model_path[-4:] == '.jdl'
        onnx_path = out_model_path[:-4] + ".onnx"
        onnx_simp = self.export_onnx(onnx_path, input_shape, ret_onnx=True, **kwargs)
        data_info = self.hparams.data_info
        print(">> [1] export_onnx() done.")
        datas = {
            "data_info": data_info,
            'inf_class': str(self.__class__)[8:-2],
            'engine_type': engine_type,
            'model': None,
        }
        if engine_type=='.onnx':
            datas['model'] = onnx_simp
        elif engine_type=='.trt':
            print(">> [2] Converting TRT engine...")
            trt_engine_path = out_model_path[:-4] + ".trt"
            max_bs = kwargs.get("max_batchsize", 16)
            engine_info = self.export_trt_engine(onnx_path, input_shape, trt_engine_path, max_batchsize=max_bs)
            with open(trt_engine_path, "rb") as f:
                engine_info = f.read()
                datas['model'] = engine_info
        else:
            datas['model'] = onnx_simp
        obj_to_pkl(datas, out_model_path)
        print(f'export model_file done: {out_model_path}. engine_type: {engine_type} ')
        return