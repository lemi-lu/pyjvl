from openvino.inference_engine import IECore

class OpenvinoBaseInference():
    def __init__(self, model_xml, model_bin):
        self.ie = IECore()
        self.net = self.ie.read_network(model=model_xml, weights=model_bin)
        self.exec_net = self.ie.load_network(network=self.net)
        self.input_layer = next(iter(self.net.input_info))

    def forward(self, img):
        imgdata = img.numpy()
        res = self.exec_net.infer(inputs={self.input_layer: imgdata})
        out = res['output']
        return out





