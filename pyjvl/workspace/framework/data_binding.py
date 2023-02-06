

class DataBinding:
    def __init__(self, src, dst):
        self.src = src
        self.dst = dst

    def refresh(self):
        self.dst.set_value(self.src.value())
