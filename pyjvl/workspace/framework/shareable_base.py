'''
Copyright (C) 2023 JABIL

'''
import os
import copy
'''
https://stackoverflow.com/questions/23644920/pickling-weakref-in-python
'''
import dill


class ShareableBase:
    def copy(self):
        return copy.deepcopy(self)

    def dump(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as fp:
            dill.dump(self, fp)

    def dumps(self):
        return dill.dumps(self.copy())

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as fp:
            return dill.load(fp)

    @classmethod
    def loads(cls, data):
        return dill.loads(data)
