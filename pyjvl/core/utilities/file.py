'''
Copyright (C) 2022 JABIL

'''
import os
import pickle
import json
import yaml
__all__ = ['obj_to_json', 'obj_from_json', 'obj_to_yaml', 'obj_from_yaml', 'obj_to_pkl', 'obj_from_pkl']


def obj_to_json(obj, json_path, ensure_ascii=True):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'wt', encoding='utf-8') as fp:
        json.dump(obj, fp, indent=2, ensure_ascii=ensure_ascii)


def obj_from_json(json_path):
    with open(json_path, 'rt', encoding='utf-8') as fp:
        return json.load(fp)


def obj_to_yaml(obj, yaml_path):
    os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
    with open(yaml_path, 'wt', encoding='utf-8') as fp:
        yaml.dump(obj, fp)


def obj_from_yaml(yaml_path):
    with open(yaml_path, 'rt', encoding='utf-8') as fp:
        return yaml.load(fp, Loader=yaml.FullLoader)


def obj_to_pkl(obj, pkl_path):
    os.makedirs(os.path.dirname(pkl_path), exist_ok=True)
    with open(pkl_path, 'wb') as fp:
        pickle.dump(obj, fp)


def obj_from_pkl(pkl_path):
    with open(pkl_path, 'rb') as fp:
        return pickle.load(fp)

