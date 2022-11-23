"""
Copyright (C) 2022 JABIL

"""
from pathlib import Path
import sqlite3
import os
import time

from .region_blob import gen_filter_blob


IMAGE2SPLITS_MAPPING_DICT = {0: 'train', 1: 'val', 2: 'test'}
SPLITS2IMAGE_MAPPING_DICT = {'train': 0, 'val': 1, 'test': 2}


def judge_method_type(label_type):
    if 'boxes' in label_type:
        method = "OBJECT_DETECTION"
    elif 'rot_boxes' in label_type:
        method = "OBJECT_DETECTION_RECT2"
    elif 'regions' in label_type:
        method = "SEMANTIC_SEGMENTATION"
    elif 'polygons' in label_type:
        method = "INSTANCE_SEGMENTATION_RECT1"
    else:
        method = "CLASSIFICATION"

    return method


class SqliteDltpParsing:
    def __init__(self, database_filename):
        """
        this class focus on parsing the specific sqlite database dltp, includes basic parsing function

        param database_filename: the database filename needing to read and parse
        """
        self.database_filename = Path(database_filename)
        self.conn = sqlite3.connect(self.database_filename)
        # print('opened database successfully')
        # create cursor
        self.cursor = self.conn.cursor()

    def print_all_tables_name(self):
        """
            function： Query the names of all tables under this database
        :return:
        """
        sql = 'SELECT name FROM sqlite_master where type="table";'
        tables_name_list = self.cursor.execute(sql).fetchall()
        print('========= all tables name as following: =============')
        for index, table_name in enumerate(tables_name_list):
            print(index+1, table_name[0])
        print('=====================================================')

    def parse_table_func(self, table_name):
        content_sql = 'SELECT * FROM %s' % table_name
        table_content = self.cursor.execute(content_sql).fetchall()
        # if you want to look up the header structure of a table, please use the following command
        header_sql = 'PRAGMA table_info(%s)' % table_name
        table_info = self.cursor.execute(header_sql).fetchall()
        return table_info, table_content

    def parse_project(self):
        # print('+++++++++++++  parse project  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='project')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        #  convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['name'].append(values[1])  # TEXT
            storage_info['description'].append(values[2])  # TEXT
            storage_info['method'].append(values[3])  # INTEGER
            storage_info['file_path'].append(values[4])  # TEXT
            storage_info['image_base_path'].append(values[5])  # TEXT
            storage_info['export_path'].append(values[6])  # TEXT
            storage_info['creation_time'].append(values[7])  # INTEGER
            storage_info['modification_time'].append(values[8])  # INTEGER
            storage_info['program_version'].append(values[9])  # TEXT
            storage_info['extra_data'].append(values[10])  # BLOB

        return storage_info

    def parse_labels(self):
        # print('+++++++++++++  parse labels  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='labels')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        #  convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['image_id'].append(values[1])  # INTEGER
            storage_info['labelclass_id'].append(values[2])  # INTEGER
            storage_info['regiontype'].append(values[3])  # INTEGER
            storage_info['region'].append(values[4])    # BLOB   decode('utf-8', 'ignore'))
            storage_info['ordinal_index'].append(values[5])  # INTEGER

        return storage_info

    def parse_labelclasses(self):
        # print('+++++++++++++  parse labelclasses +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='labelclasses')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['project_id'].append(values[1])  # INTEGER
            storage_info['name'].append(values[2])  # TEXT
            storage_info['color'].append(values[3])  # TEXT
            storage_info['shortcut'].append(values[4])  # TEXT
            storage_info['halcon_id'].append(values[5])  # INTEGER

        return storage_info

    def parse_images(self):
        # print('+++++++++++++  parse images  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='images')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['project_id'].append(values[1])  # INTEGER
            storage_info['url'].append(values[2])  # TEXT
            if values[3] is not None:
                storage_info['extra_data'].append(values[3])  # BLOB
            else:
                storage_info['extra_data'].append(values[3])  # BLOB

        return storage_info

    def parse_label_custom_data(self):
        # print('+++++++++++++  parse label custom data  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='label_custom_data')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['label_id'].append(values[1])  # INTEGER
            storage_info['key'].append(values[2])  # TEXT
            storage_info['value'].append(values[3])  # BLOB

        return storage_info

    def parse_label_class_custom_data(self):
        # print('+++++++++++++  parse label class custom data  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='label_class_custom_data')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['labelclass_id'].append(values[1])  # INTEGER
            storage_info['key'].append(values[2])  # TEXT
            storage_info['value'].append(values[3])  # BLOB

        return storage_info

    def parse_image_splits_mapping(self):
        # print('+++++++++++++  parse image splits mapping +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='image_splits_mapping')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            # print(values[1], values[2])
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['split_id'].append(values[0])  # INTEGER
            storage_info['image_id'].append(values[1])  # INTEGER
            storage_info['project_id'].append(values[2])  # INTEGER
            storage_info['type'].append(values[3])  # INTEGER

        return storage_info

    def parse_image_splits(self):
        # print('+++++++++++++  parse image splits  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='image_splits')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            # print(values[1], values[2])
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['project_id'].append(values[1])  # INTEGER
            storage_info['name'].append(values[2])  # TEXT
            storage_info['comment'].append(values[3])  # TEXT
            storage_info['seed_rand'].append(values[4])  # INTEGER
            storage_info['train_percentage'].append(values[5])  # DOUBLE
            storage_info['validation_percentage'].append(values[6])  # DOUBLE
            storage_info['is_generated'].append(values[7])  # BOOL
        return storage_info

    def parse_image_labels(self):
        # print('+++++++++++++  parse image labels  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='image_labels')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            # print(values[1], values[2])
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['image_id'].append(values[1])  # INTEGER
            storage_info['labelclass_id'].append(values[2])  # INTEGER

        return storage_info

    def parse_image_filters(self):
        # print('+++++++++++++  parse image filters  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='image_filters')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['project_id'].append(values[1])  # INTEGER
            storage_info['name'].append(values[2])  # TEXT
            storage_info['expression'].append(values[3])  # BLOB

        return storage_info

    def parse_image_custom_data(self):
        # print('+++++++++++++  parse image custom data  +++++++++++')
        table_info, table_content = self.parse_table_func(table_name='image_custom_data')
        # print the table header and store each header in the dictionary
        storage_info = {}
        for values in table_info:
            storage_info[values[1]] = []
        # Convert the table content information and store it by title
        for values in table_content:
            storage_info['id'].append(values[0])  # INTEGER
            storage_info['image_id'].append(values[1])  # INTEGER
            storage_info['key'].append(values[2])  # TEXT
            storage_info['value'].append(values[3])  # BLOB

        return storage_info

    def obj_from_dltp(self):
        parse_dltp = SqliteDltpParsing(self.database_filename)
        db_data = {}
        images = parse_dltp.parse_images()
        labelclasses = parse_dltp.parse_labelclasses()
        image_labels = parse_dltp.parse_image_labels()

        project = parse_dltp.parse_project()
        image_filters = parse_dltp.parse_image_filters()
        label_custom_data = parse_dltp.parse_label_custom_data()
        label_class_custom_data = parse_dltp.parse_label_class_custom_data()
        labels = parse_dltp.parse_labels()
        image_custom_data = parse_dltp.parse_image_custom_data()
        image_splits = parse_dltp.parse_image_splits()
        image_splits_mapping = parse_dltp.parse_image_splits_mapping()
        db_data['images'] = images
        db_data['labelclasses'] = labelclasses
        db_data['project'] = project
        db_data['image_filters'] = image_filters
        db_data['label_custom_data'] = label_custom_data
        db_data['label_class_custom_data'] = label_class_custom_data
        db_data['labels'] = labels
        db_data['image_custom_data'] = image_custom_data
        db_data['image_splits'] = image_splits
        db_data['image_splits_mapping'] = image_splits_mapping
        db_data['image_labels'] = image_labels

        return db_data

    def parse_base_obj(self, db_data):
        # Take the image_base_path and make a judgment
        image_base_path = db_data['project']['image_base_path'][0]
        if image_base_path is not None:
            if image_base_path.startswith('file:'):
                image_base_path = Path(image_base_path).relative_to('file:')
            else:
                image_base_path = Path(image_base_path)

        imgs = [(self.database_filename.parent / os.path.join(image_base_path, img_path.replace('\\', '/'))).resolve()
                if not img_path.startswith('file:') else Path(img_path.replace('\\', '/')).relative_to('file:')
                for img_path in db_data['images']['url']]
        imgs = [Path(str(img_path)) for img_path in imgs]

        labelclasses_name = db_data['labelclasses']['name']
        labelclasses_id = db_data['labelclasses']['id']
        labelclasses_id2name = {}
        for idx in range(len(labelclasses_id)):
            lcid = labelclasses_id[idx]
            labelclasses_id2name[lcid] = labelclasses_name[idx]

        return imgs, labelclasses_id2name
    def parse_cls_obj(self, db_data):
        from pyjvl.core.data.label_info import ClassificationLabelInfo

        imgs, labelclasses_id2name = self.parse_base_obj(db_data)
        images_labels_labelclass_id = db_data['image_labels']['labelclass_id']
        images_labels_image_id = db_data['image_labels']['image_id']
        imgs_id_list = db_data['images']['id']
        all_labels = []
        for img_id in imgs_id_list:
            if img_id in images_labels_image_id:
                label_id = images_labels_image_id.index(img_id)
                label_name = labelclasses_id2name[images_labels_labelclass_id[label_id]]
                all_labels.append(label_name)
            else:
                all_labels.append('no_label')
        image_splits_mapping_type = db_data['image_splits_mapping']['type']
        image_splits_mapping_iid = db_data['image_splits_mapping']['image_id']

        infos = []
        for idx in range(len(imgs_id_list)):
            single_img_info = {}
            single_img_info['labels'] = [all_labels[idx]]
            if len(image_splits_mapping_type) > 0 and imgs_id_list[idx] in image_splits_mapping_iid:
                single_img_info = ClassificationLabelInfo(single_img_info)
                iid_index = image_splits_mapping_iid.index(imgs_id_list[idx])
                single_img_info.split_type = IMAGE2SPLITS_MAPPING_DICT[image_splits_mapping_type[iid_index]]
            infos.append(single_img_info)
        return imgs, infos

    def parse_det_obj(self, db_data, rotate=False):
        from ..mvtec_dlp.region_blob import obj_from_region_blob
        from pyjvl.core.data.label_info import ObjDetectionLabelInfo, ObjDetectionOrientedLabelInfo

        imgs, labelclasses_id2name = self.parse_base_obj(db_data)

        labelclasses_name = db_data['labelclasses']['name']
        labelclasses_id = db_data['labelclasses']['id']
        labels_labelclass_id = db_data['labels']['labelclass_id']
        labelclass_id2name = {}
        for idx in range(len(labelclasses_id)):
            lcid = labelclasses_id[idx]
            labelclass_id2name[lcid] = labelclasses_name[idx]

        imgs_id_list = db_data['images']['id']
        all_labels = [labelclass_id2name[i] for i in labels_labelclass_id]
        all_bboxes = db_data['labels']['region']
        labels_img_id_list = db_data['labels']['image_id']
        image_splits_mapping_type = db_data['image_splits_mapping']['type']
        image_splits_mapping_iid = db_data['image_splits_mapping']['image_id']

        tmp_imgs_infos = {}
        for key in imgs_id_list:
            tmp_imgs_infos[key] = {}
            tmp_imgs_infos[key]['labels'] = []
            if not rotate:
                tmp_imgs_infos[key]['boxes'] = []
            else:
                tmp_imgs_infos[key]['rot_boxes'] = []

        for idx, img_id in enumerate(labels_img_id_list):
            # determine if the picture has a label
            if img_id in imgs_id_list:
                tmp_imgs_infos[img_id]['labels'].append(all_labels[idx])
                if not rotate:
                    # convert region bytes to float
                    convert_label = obj_from_region_blob(all_bboxes[idx])
                    tmp_imgs_infos[img_id]['boxes'].append(convert_label['box'])
                else:
                    convert_label = obj_from_region_blob(all_bboxes[idx])
                    tmp_imgs_infos[img_id]['rot_boxes'].append(convert_label['rot_box'])
            else:
                tmp_imgs_infos[img_id]['labels'].append('')
                if not rotate:
                    tmp_imgs_infos[img_id]['regions'].append('')
                else:
                    tmp_imgs_infos[img_id]['polygons'].append('')

        infos = []
        for key, value in tmp_imgs_infos.items():
            single_img_info = {}
            single_img_info['labels'] = tmp_imgs_infos[key]['labels']
            if not rotate:
                single_img_info['boxes'] = tmp_imgs_infos[key]['boxes']
                if len(image_splits_mapping_type) > 0 and key in image_splits_mapping_iid:
                    single_img_info = ObjDetectionLabelInfo(single_img_info)
                    iid_index = image_splits_mapping_iid.index(key)
                    single_img_info.split_type = IMAGE2SPLITS_MAPPING_DICT[image_splits_mapping_type[iid_index]]
            else:
                single_img_info['rot_boxes'] = tmp_imgs_infos[key]['rot_boxes']
                if len(image_splits_mapping_type) > 0 and key in image_splits_mapping_iid:
                    single_img_info = ObjDetectionOrientedLabelInfo(single_img_info)
                    iid_index = image_splits_mapping_iid.index(key)
                    single_img_info.split_type = IMAGE2SPLITS_MAPPING_DICT[image_splits_mapping_type[iid_index]]
            infos.append(single_img_info)

        return imgs, infos

    def parse_seg_obj(self, db_data, polygon=True):
        from ..mvtec_dlp.region_blob import obj_from_region_blob
        from pyjvl.core.data.label_info import SemanticSegmLabelInfo, InstanceSegmLabelInfo

        imgs, labelclasses_id2name = self.parse_base_obj(db_data)

        imgs_id_list = db_data['images']['id']
        labels_labelclass_id = db_data['labels']['labelclass_id']
        all_labels = [labelclasses_id2name[i] for i in labels_labelclass_id]
        all_region = db_data['labels']['region']
        labels_img_id_list = db_data['labels']['image_id']
        image_splits_mapping_type = db_data['image_splits_mapping']['type']
        image_splits_mapping_iid = db_data['image_splits_mapping']['image_id']

        tmp_imgs_infos = {}
        for key in imgs_id_list:
            tmp_imgs_infos[key] = {}
            tmp_imgs_infos[key]['labels'] = []
            if not polygon:
                tmp_imgs_infos[key]['regions'] = []
            else:
                tmp_imgs_infos[key]['polygons'] = []

        for idx, img_id in enumerate(labels_img_id_list):
            # Determine if the picture has a label
            if img_id in imgs_id_list:
                tmp_imgs_infos[img_id]['labels'].append(all_labels[idx])
                if not polygon:
                    # convert region bytes to float
                    convert_label = obj_from_region_blob(all_region[idx])['mask']
                    tmp_imgs_infos[img_id]['regions'].append(convert_label)
                else:
                    # convert region bytes to float
                    convert_label = obj_from_region_blob(all_region[idx])['poly']
                    tmp_imgs_infos[img_id]['polygons'].append(convert_label)
            else:
                tmp_imgs_infos[img_id]['labels'].append('')
                if not polygon:
                    tmp_imgs_infos[img_id]['regions'].append([])
                else:
                    tmp_imgs_infos[img_id]['polygons'].append([])

        infos = []
        for key, value in tmp_imgs_infos.items():
            single_img_info = {}
            single_img_info['labels'] = tmp_imgs_infos[key]['labels']
            if not polygon:
                single_img_info['regions'] = tmp_imgs_infos[key]['regions']
                if len(image_splits_mapping_type) > 0 and key in image_splits_mapping_iid:
                    single_img_info = SemanticSegmLabelInfo(single_img_info)
                    iid_index = image_splits_mapping_iid.index(key)
                    single_img_info.split_type = IMAGE2SPLITS_MAPPING_DICT[image_splits_mapping_type[iid_index]]
            else:
                single_img_info['polygons'] = tmp_imgs_infos[key]['polygons']
                if len(image_splits_mapping_type) > 0 and key in image_splits_mapping_iid:
                    single_img_info = InstanceSegmLabelInfo(single_img_info)
                    iid_index = image_splits_mapping_iid.index(key)
                    single_img_info.split_type = IMAGE2SPLITS_MAPPING_DICT[image_splits_mapping_type[iid_index]]
            infos.append(single_img_info)

        return imgs, infos

    def parse_anomaly_obj(self, db_data):
        from pyjvl.core.data.label_info import AnomalyLabelInfoList, ClassificationLabelInfo

        imgs, labelclasses_id2name = self.parse_base_obj(db_data)
        images_labels_labelclass_id = db_data['image_labels']['labelclass_id']
        images_labels_image_id = db_data['image_labels']['image_id']
        labels_region = db_data['labels']['region']
        imgs_id_list = db_data['images']['id']
        all_labels = []
        for img_id in imgs_id_list:
            if img_id in images_labels_image_id:
                label_id = images_labels_image_id.index(img_id)
                label_name = labelclasses_id2name[images_labels_labelclass_id[label_id]]
                all_labels.append(label_name)
            else:
                all_labels.append('no_label')
        image_splits_mapping_type = db_data['image_splits_mapping']['type']
        image_splits_mapping_iid = db_data['image_splits_mapping']['image_id']

        infos = []
        for idx in range(len(imgs_id_list)):
            single_img_info = {}
            single_img_info['labels'] = [all_labels[idx]]
            if len(image_splits_mapping_type) > 0 and imgs_id_list[idx] in image_splits_mapping_iid:
                if len(labels_region) == 0:
                    single_img_info = ClassificationLabelInfo(single_img_info)
                else:
                    single_img_info = AnomalyLabelInfoList(single_img_info)
                iid_index = image_splits_mapping_iid.index(imgs_id_list[idx])
                single_img_info.split_type = IMAGE2SPLITS_MAPPING_DICT[image_splits_mapping_type[iid_index]]
            infos.append(single_img_info)
        return imgs, infos

    def to_dataset(self):
        #  做判断，如果是检测，分割，分类，分别执行对应的文件
        db_data = self.obj_from_dltp()
        method = db_data['project']['method'][0]

        if 'CLASSIFICATION' == method:
            return self.parse_cls_obj(db_data)

        if 'OBJECT_DETECTION' == method:
            return self.parse_det_obj(db_data, rotate=False)

        if 'OBJECT_DETECTION_RECT2' == method:
            return self.parse_det_obj(db_data, rotate=True)

        if 'SEMANTIC_SEGMENTATION' == method:
            return self.parse_seg_obj(db_data, polygon=False)

        if 'INSTANCE_SEGMENTATION_RECT1' == method:
            return self.parse_seg_obj(db_data, polygon=True)

        if 'ANOMALY_DETECTION' == method:
            return self.parse_anomaly_obj(db_data)


class SqliteDltpGenerator:
    def __init__(self, database_filename, imgs=None, infos=None):
        if database_filename is None:
            self.database_filename = None
        else:
            self.database_filename = Path(database_filename)
            self.conn = sqlite3.connect(database=self.database_filename)
            self.cursor = self.conn.cursor()
            # print('connect database successful')
        self.imgs = imgs
        self.infos = infos

    def createtable_image_custom_data(self):
        create_sql = """
            CREATE TABLE image_custom_data (
                id       INTEGER NOT NULL
                                 PRIMARY KEY,
                image_id INTEGER NOT NULL
                                 REFERENCES images (id),
                [key]    TEXT,
                value    BLOB
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create image_custom_data table successful')

    def createtable_image_filters(self):
        create_sql = """
            CREATE TABLE image_filters (
                id         INTEGER NOT NULL
                                   PRIMARY KEY,
                project_id INTEGER NOT NULL
                                   REFERENCES project,
                name       TEXT,
                expression BLOB
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create images_filters table successful')

    def createtable_image_labels(self):
        create_sql = """
            CREATE TABLE image_labels (
                id            INTEGER NOT NULL
                                      PRIMARY KEY,
                image_id      INTEGER NOT NULL
                                      REFERENCES images (id),
                labelclass_id INTEGER NOT NULL
                                      REFERENCES labelclasses
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create image_labels table successful')

    def createtable_image_splits(self):
        create_sql = """
            CREATE TABLE image_splits (
                id                    INTEGER NOT NULL
                                              PRIMARY KEY,
                project_id            INTEGER NOT NULL
                                              REFERENCES project,
                name                  TEXT,
                comment               TEXT,
                seed_rand             INTEGER,
                train_percentage      DOUBLE,
                validation_percentage DOUBLE,
                is_generated          BOOL
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create image_splits table successful')

    def createtable_image_splits_mapping(self):
        create_sql = """
            CREATE TABLE image_splits_mapping (
                split_id   INTEGER NOT NULL
                                   REFERENCES image_splits (id),
                image_id   INTEGER NOT NULL
                                   REFERENCES images (id),
                project_id INTEGER NOT NULL
                                   REFERENCES project,
                type       INTEGER
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create image_splits_mappings table successful')

    def createtable_images(self):
        create_sql = """
            CREATE TABLE images (
                id         INTEGER NOT NULL
                                   PRIMARY KEY,
                project_id INTEGER NOT NULL
                                   REFERENCES project,
                url        TEXT,
                extra_data BLOB
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create images table successful')

    def createtable_label_class_custom_data(self):
        create_sql = """
            CREATE TABLE label_class_custom_data (
                id            INTEGER NOT NULL
                                      PRIMARY KEY,
                labelclass_id INTEGER NOT NULL
                                      REFERENCES labelclasses (id),
                [key]         TEXT,
                value         BLOB
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create label_class_custom_data table successful')

    def createtable_label_custom_data(self):
        create_sql = """
            CREATE TABLE label_custom_data (
                id       INTEGER NOT NULL
                                 PRIMARY KEY,
                label_id INTEGER NOT NULL
                                 REFERENCES labels (id),
                [key]    TEXT,
                value    BLOB
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create label_custom_data table successful')

    def createtable_labelclasses(self):
        create_sql = """
            CREATE TABLE labelclasses (
                id         INTEGER NOT NULL
                                   PRIMARY KEY,
                project_id INTEGER NOT NULL
                                   REFERENCES project,
                name       TEXT,
                color      TEXT,
                shortcut   TEXT,
                halcon_id  INTEGER DEFAULT -1
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create labelclasses table successful')

    def createtable_labels(self):
        create_sql = """
            CREATE TABLE labels (
                id            INTEGER NOT NULL
                                      PRIMARY KEY,
                image_id      INTEGER NOT NULL
                                      REFERENCES images (id),
                labelclass_id INTEGER NOT NULL
                                      REFERENCES labelclasses,
                regiontype    INTEGER NOT NULL,
                region        BLOB,
                ordinal_index INTEGER DEFAULT -1
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create labels table successful')

    def createtable_project(self):
        create_sql = """
            CREATE TABLE project (
                id                INTEGER NOT NULL
                                          PRIMARY KEY,
                name              TEXT,
                description       TEXT,
                method            INTEGER NOT NULL,
                file_path         TEXT,
                image_base_path   TEXT,
                export_path       TEXT,
                creation_time     INTEGER NOT NULL,
                modification_time INTEGER NOT NULL,
                program_version   TEXT,
                extra_data        BLOB
            );
        """
        self.cursor.execute(create_sql)
        self.conn.commit()
        # print('create project table successful')

    def close_database(self):
        self.cursor.close()
        self.conn.close()

    def deletetable_project(self):
        delete_sql = """
            delete from project
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table project data successful')

    def deletetable_images(self):
        delete_sql = """
            delete from images
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table images data successful')

    def deletetable_labelclasses(self):
        delete_sql = """
            delete from labelclasses
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table labelclasses data successful')

    def deletetable_image_labels(self):
        delete_sql = """
            delete from image_labels
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table image_labels data successful')

    def deletetable_labels(self):
        delete_sql = """
            delete from labels
        """
        self.cursor.execute(delete_sql)
        # print('delete table labels data successful')

    def deletetable_image_splits(self):
        delete_sql = """
            delete from image_splits
        """
        self.cursor.execute(delete_sql)
        # print('delete table image_splits data successful')

    def deletetable_image_splits_mapping(self):
        delete_sql = """
            delete from image_splits_mapping
        """
        self.cursor.execute(delete_sql)
        # print('insert table labels data successful')

    def deletetable_label_custom_data(self):
        delete_sql = """
            delete from label_custom_data
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table label custom data data successful')

    def deletetable_label_class_custom_data(self):
        delete_sql = """
            delete from label_class_custom_data
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table label class custom data data successful')

    def deletetable_image_filters(self):
        delete_sql = """
            delete from image_filters
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table image filters data successful')

    def deletetable_image_custom_data(self):
        delete_sql = """
            delete from image_custom_data
        """
        self.cursor.execute(delete_sql)
        self.conn.commit()
        # print('delete table image custom data data successful')

    def batch_create_dltp_tables(self):
        self.createtable_image_custom_data()
        self.createtable_image_filters()
        self.createtable_image_labels()
        self.createtable_image_splits()
        self.createtable_image_splits_mapping()
        self.createtable_images()
        self.createtable_label_class_custom_data()
        self.createtable_label_custom_data()
        self.createtable_labelclasses()
        self.createtable_labels()
        self.createtable_project()

    def batch_get_cleaned_dltp_tables(self):
        self.deletetable_image_custom_data()
        self.deletetable_image_filters()
        self.deletetable_image_labels()
        self.deletetable_image_splits()
        self.deletetable_image_splits_mapping()
        self.deletetable_images()
        self.deletetable_label_class_custom_data()
        self.deletetable_label_custom_data()
        self.deletetable_labelclasses()
        self.deletetable_labels()
        self.deletetable_project()

    def batch_inserttable_images(self, images_pid, images_url, images_extra_data, project_id=1):
        # for table images
        # table header format: id project_id(default=1) url extra_data(default='')
        data_list = []
        for idx in range(len(images_url)):
            pid, url, extra_data = images_pid[idx], images_url[idx], images_extra_data[idx]
            url = str(url).replace('\\', '/')
            data_list.append((pid, project_id, url, extra_data))

        insert_sql = """
            insert into images(id, project_id, url, extra_data)
            VALUES(?, ?, ?, ?)
        """
        self.cursor.executemany(insert_sql, data_list)
        self.conn.commit()
        # print('batch insert table images data successful')

    def batch_inserttable_image_labelss(self, images_pid, image_labels_labelclas_id):
        # for table image_labels
        # table header format: id image_id  labelclass_id
        data_list = []
        for idx in range(len(image_labels_labelclas_id)):
            image_id, labelclass_id = images_pid[idx], image_labels_labelclas_id[idx]
            data_list.append((image_id, labelclass_id))
        insert_sql = """
            insert into image_labels(image_id, labelclass_id)
            VALUES(?, ?)
        """
        self.cursor.executemany(insert_sql, data_list)
        self.conn.commit()
        # print('batch insert table image_labels data successful')

    def batch_inserttable_image_custom_data(self, parse_parent_dltp):
        # for table image custom data
        # table header format: id, image_id, key, value
        data_list = []
        image_custom_data_data = parse_parent_dltp.parse_image_custom_data()
        if len(image_custom_data_data['id']) > 0:
            for idx in range(len(image_custom_data_data['id'])):
                image_custom_data_id = image_custom_data_data['id'][idx]
                image_custom_data_image_id = image_custom_data_data['image_id'][idx]
                image_custom_data_key = image_custom_data_data['key'][idx]
                image_custom_data_value = image_custom_data_data['value'][idx]
                data_list.append((image_custom_data_id, image_custom_data_image_id, image_custom_data_key,
                                  image_custom_data_value))

        insert_sql = """
            insert into image_custom_data(id, image_id, key, value)
            VALUES(?, ?, ?, ?)
        """
        self.cursor.executemany(insert_sql, data_list)
        self.conn.commit()
        # print('batch insert table image custom data data successful')

    def batch_inserttable_image_filters(self, parse_parent_dltp=None, labelclasses_name=None):
        # for table image filters
        # table header format: id, project_id, name, expression
        if parse_parent_dltp is not None:
            data_list = []
            image_filters_data = parse_parent_dltp.parse_image_filters()
            if len(image_filters_data['id']) > 0:
                for idx in range(len(image_filters_data['id'])):
                    image_filters_id = image_filters_data['id'][idx]
                    image_filters_project_id = image_filters_data['project_id'][idx]
                    image_filters_name = image_filters_data['name'][idx]
                    image_filters_expression = image_filters_data['expression'][idx]
                    data_list.append((image_filters_id, image_filters_project_id, image_filters_name,
                                      image_filters_expression))

            insert_sql = """
                insert into image_filters(id, project_id, name, expression)
                VALUES(?, ?, ?, ?)
            """
            self.cursor.executemany(insert_sql, data_list)
            self.conn.commit()
            # print('batch insert table image filters data successful')
        else:
            if len(labelclasses_name) > 0:
                # got the list of all the labels and found the Miss, over error
                miss_list = []
                over_list = []
                error_list = []
                for name in labelclasses_name:
                    if name.endswith(':miss'):
                        miss_list.append(name.encode())
                    elif name.endswith(':over'):
                        over_list.append(name.encode())
                    elif name.endswith(':error'):
                        error_list.append(name.encode())

                expression_list = [gen_filter_blob(miss_list), gen_filter_blob(over_list), gen_filter_blob(error_list)]
                image_filters_name_list = ['Miss', 'Over', 'Error']
                data_list = []
                for idx in range(len(image_filters_name_list)):
                    image_filters_id = idx+1
                    image_filters_project_id = 1
                    image_filters_name = image_filters_name_list[idx]
                    image_filters_expression = expression_list[idx]
                    data_list.append((image_filters_id, image_filters_project_id, image_filters_name,
                                      image_filters_expression))

                insert_sql = """
                    insert into image_filters(id, project_id, name, expression)
                    VALUES(?, ?, ?, ?)
                """
                self.cursor.executemany(insert_sql, data_list)
                self.conn.commit()
                # print('batch insert table image filters data successful')

    def batch_inserttable_label_class_custom_data(self, parse_parent_dltp=None, labelclass_id_list=None):
        # for table label class custom data
        # table header format: id, labelclass_id, key, value
        if parse_parent_dltp is not None:
            label_class_custom_data_data = parse_parent_dltp.parse_label_class_custom_data()
            if len(label_class_custom_data_data['id']) > 0:
                data_list = []
                for idx in range(len(label_class_custom_data_data['id'])):
                    label_class_custom_data_id = label_class_custom_data_data['id'][idx]
                    label_class_custom_data_label_id = label_class_custom_data_data['labelclass_id'][idx]
                    label_class_custom_data_key = label_class_custom_data_data['key'][idx]
                    label_class_custom_data_value = label_class_custom_data_data['value'][idx]
                    data_list.append((label_class_custom_data_id, label_class_custom_data_label_id,
                                      label_class_custom_data_key, label_class_custom_data_value))
                insert_sql = """
                    insert into label_class_custom_data(id, labelclass_id, key, value)
                    VALUES(?, ?, ?, ?)
                """
                self.cursor.executemany(insert_sql, data_list)
                self.conn.commit()
                # print('batch insert table label class custom data data successful')
        else:
            # TODO  add the function about anmolay information
            key = "$dlt:is_anomaly_class"
            value = 1
            if len(labelclass_id_list) > 0:
                data_list = []
                for idx in range(len(labelclass_id_list)):
                    id = idx+1
                    labelclass_id = labelclass_id_list[idx]
                    data_list.append((id, labelclass_id, key, value))

                insert_sql = """
                    insert into label_class_custom_data(id, labelclass_id, key, value)
                    VALUES(?, ?, ?, ?)
                """
                self.cursor.executemany(insert_sql, data_list)
                self.conn.commit()
                # print('batch insert table label class custom  data successful')

    def batch_inserttable_label_custom_data(self, parse_parent_dltp):
        # for table label custom data
        # table header format: id, label_id, key, value
        data_list = []
        label_custom_data_data = parse_parent_dltp.parse_label_custom_data()
        if len(label_custom_data_data['id']) > 0:
            for idx in range(len(label_custom_data_data['id'])):
                label_custom_data_id = label_custom_data_data['id'][idx]
                label_custom_data_label_id = label_custom_data_data['label_id'][idx]
                label_custom_data_key = label_custom_data_data['key'][idx]
                label_custom_data_value = label_custom_data_data['value'][idx]
                data_list.append((label_custom_data_id, label_custom_data_label_id, label_custom_data_key,
                                  label_custom_data_value))
        insert_sql = """
            insert into label_custom_data(id, label_id, key, value)
            VALUES(?, ?, ?, ?)
        """
        self.cursor.executemany(insert_sql, data_list)
        self.conn.commit()
        # print('batch insert table label custom data data successful')

    def batch_inserttable_project(self, parse_parent_dltp=None, image_base_path=None, method=None, creation_time=None,
                                  modification_time=None, name=None):
        # for table project
        # # table header format:
        if parse_parent_dltp is not None:
            project_data = parse_parent_dltp.parse_project()
            if len(project_data['id']) > 0:
                data_list = []
                for idx in range(len(project_data['id'])):
                    project_id = project_data['id'][idx]
                    project_name = project_data['name'][idx]
                    project_description = project_data['description'][idx]
                    project_method = project_data['method'][idx]
                    project_file_path = project_data['file_path'][idx]
                    project_image_base_path = project_data['image_base_path'][idx]
                    project_export_path = project_data['export_path'][idx]
                    project_creation_time = project_data['creation_time'][idx]
                    project_modification_time = project_data['modification_time'][idx]
                    project_program_version = project_data['program_version'][idx]
                    project_extra_data = project_data['extra_data'][idx]
                    data_list.append((project_id, project_name, project_description, project_method, project_file_path,
                                      project_image_base_path, project_export_path, project_creation_time,
                                      project_modification_time, project_program_version, project_extra_data))
                insert_sql = """
                    insert into project(id, name, description, method, file_path, image_base_path,
                                        export_path, creation_time, modification_time, program_version, extra_data)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
                self.cursor.executemany(insert_sql, data_list)
                self.conn.commit()
                # print('batch insert table project data successful')

        else:
            project_id = 1
            project_name = name
            project_description = 'Example project'
            project_file_path = None
            project_export_path = None
            project_program_version = '0.6.3'
            project_extra_data = None
            insert_sql = """
                insert into project(id, name, description, method, file_path, image_base_path,
                                    export_path, creation_time, modification_time, program_version, extra_data)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            self.cursor.execute(insert_sql,
                                (project_id, str(project_name), str(project_description), method, str(project_file_path),
                                 str(image_base_path), str(project_export_path), creation_time, modification_time,
                                 str(project_program_version), project_extra_data))
            self.conn.commit()
            # print('insert table project data successful')

    def batch_inserttable_image_splits_mapping_type(self, images_pid, image_splits_mapping_type, parse_parent_dltp,
                                                    split_id=1, project_id=1):
        # for table image splits mapping type
        # table header format: split_id image_id project_id type
        if parse_parent_dltp is not None:
            if len(image_splits_mapping_type) > 0:
                image_splits_mapping_data = parse_parent_dltp.parse_image_splits_mapping()
                if len(image_splits_mapping_data['image_id']) > 0:
                    data_list = []
                    for idx in range(len(image_splits_mapping_data['image_id'])):
                        image_splits_mapping_split_id = image_splits_mapping_data['split_id'][idx]
                        image_splits_mapping_image_id = image_splits_mapping_data['image_id'][idx]
                        image_splits_mapping_project_id = image_splits_mapping_data['project_id'][idx]
                        image_splits_mapping_type = image_splits_mapping_data['type'][idx]
                        data_list.append((image_splits_mapping_split_id, image_splits_mapping_image_id,
                                          image_splits_mapping_project_id, image_splits_mapping_type))
                    insert_sql = """
                        insert into image_splits_mapping(split_id, image_id, project_id, type)
                        VALUES(?, ?, ?, ?)
                    """
                    self.cursor.executemany(insert_sql, data_list)
                    self.conn.commit()
                    # print('batch insert table labels data successful')
        else:
            if len(image_splits_mapping_type) > 0:
                data_list = []
                for idx in range(len(image_splits_mapping_type)):
                    mapping_type = image_splits_mapping_type[idx]
                    image_id = images_pid[idx]
                    data_list.append((split_id, image_id, project_id, mapping_type))
                insert_sql = """
                    insert into image_splits_mapping(split_id, image_id, project_id, type)
                    VALUES(?, ?, ?, ?)
                """
                self.cursor.executemany(insert_sql, data_list)
                self.conn.commit()
                # print('batch insert table labels data successful')

    def batch_inserttable_image_splits(self, image_splits_mapping_type, parse_parent_dltp, project_id=1):
        import time
        # for table image splits
        # table header format: pid, project_id, name, comment, seed_rand,  train_percentage,
        # validation_percentage,is_generated
        if parse_parent_dltp is not None:
            image_splits_data = parse_parent_dltp.parse_image_splits()
            image_splits_id_list = image_splits_data['id']
            if len(image_splits_id_list) > 0:
                data_list = []
                for idx in range(len(image_splits_id_list)):
                    image_splits_pid = image_splits_data['id'][idx]
                    image_splits_name = image_splits_data['name'][idx]
                    image_splits_comment = image_splits_data['comment'][idx]
                    image_splits_seed_rand = image_splits_data['seed_rand'][idx]
                    image_splits_train_percentage = image_splits_data['train_percentage'][idx]
                    image_splits_validation_percentage = image_splits_data['validation_percentage'][idx]
                    image_splits_is_generated = image_splits_data['is_generated'][idx]
                    data_list.append((image_splits_pid, project_id, image_splits_name, image_splits_comment,
                                      image_splits_seed_rand, image_splits_train_percentage,
                                      image_splits_validation_percentage, image_splits_is_generated))

                insert_sql = """
                    insert into image_splits(id, project_id, name, comment, seed_rand, train_percentage, validation_percentage, is_generated)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """
                self.cursor.executemany(insert_sql, data_list)
                self.conn.commit()
                # print('batch insert table image_splits data successful')
        else:
            if len(image_splits_mapping_type) > 0:
                timeinfo = time.strftime("%Y%m%d %H%M%S", time.localtime()).split(' ')
                image_splits_pid = 1
                image_splits_name = "Split" + "_" + timeinfo[0] + "_" + timeinfo[1]
                image_splits_comment = 'split data'
                image_splits_seed_rand = -1
                image_splits_train_percentage = image_splits_mapping_type.count(0)/len(image_splits_mapping_type)
                image_splits_validation_percentage = image_splits_mapping_type.count(1)/len(image_splits_mapping_type)
                image_splits_is_generated = 1
                insert_sql = """
                    insert into image_splits(id, project_id, name, comment, seed_rand, train_percentage, validation_percentage, is_generated)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """
                self.cursor.execute(insert_sql, (image_splits_pid, project_id, str(image_splits_name),
                                                 str(image_splits_comment), image_splits_seed_rand,
                                                 float(image_splits_train_percentage),
                                                 float(image_splits_validation_percentage), image_splits_is_generated))
                self.conn.commit()
                # print('insert table image_splits data successful')

    def batch_inserttable_labelclasses(self, final_labelclasses_id, final_labelclasses_name, final_labelclasses_color,
                                       project_id=1, shortcut='', halcon_id=-1):
        # for table labelclasses
        # table header format： id project_id(default=1), name, color shortcut(default=''), halcon_id(default=-1)
        data_list = []
        for idx in range(len(final_labelclasses_id)):
            pid = final_labelclasses_id[idx]
            color = final_labelclasses_color[idx]
            name = final_labelclasses_name[idx]
            data_list.append((pid, project_id, name, color, shortcut, halcon_id))

        insert_sql = """
            insert into labelclasses(id, project_id, name, color, shortcut, halcon_id)
            VALUES(?, ?, ?, ?, ?, ?)
        """
        self.cursor.executemany(insert_sql, data_list)
        self.conn.commit()
        # print('batch insert table labelclasses data successful')

    def batch_inserttable_labels(self, images_pid, labels_labelclass_id, labels_region, regiontype=1, ordinal_index=-1):
        # for table labels
        # table header format: id image_id  labelclass_id, regiontype reion ordinal_index
        data_list = []
        for idx in range(len(images_pid)):
            image_id, labelclass_id, region = images_pid[idx], labels_labelclass_id[idx], labels_region[idx]
            data_list.append((image_id, labelclass_id, regiontype, region, ordinal_index))

        insert_sql = """
            insert into labels(image_id, labelclass_id, regiontype, region, ordinal_index)
            VALUES(?, ?, ?, ?, ?)
        """
        self.cursor.executemany(insert_sql, data_list)
        self.conn.commit()
        # print('batch insert table labels data successful')

    @staticmethod
    def parse_cls_parent_dltp(imgs, infos, save_dltp_path, parse_parent_dltp, image_base_path_mode, anomaly):
        from pyjvl.core.utilities.color import get_color_list

        if parse_parent_dltp is not None:
            project_data = parse_parent_dltp.parse_project()
            image_base_path = project_data['image_base_path'][0]
            images_pid = [idx + 1 for idx in range(len(imgs))]
            images_extra_data = [b'\x00\x00\x00\x00' for _ in range(len(imgs))]
            if image_base_path_mode == 1:
                final_base_path = (parse_parent_dltp.database_filename.parent / image_base_path).resolve()
                images_url = [os.path.relpath(img_path.relative_to(final_base_path)).replace('\\', '/')
                              for img_path in imgs]
            elif image_base_path_mode == 2 or image_base_path_mode == 3:
                images_url = [os.path.join(image_base_path, img_path).replace('\\', '/') for img_path in imgs]
            else:
                raise ValueError('Please enter the specified value ')
            parent_labelclasses_data = parse_parent_dltp.parse_labelclasses()
            parent_labelclasses_id = parent_labelclasses_data['id']
            parent_labelclasses_name = parent_labelclasses_data['name']
            parent_labelclasses_color = parent_labelclasses_data['color']
            all_labelclasses_name = parent_labelclasses_name
            method = project_data['method'][0]
        else:
            images_pid = [idx + 1 for idx in range(len(imgs))]
            images_extra_data = [b'\x00\x00\x00\x00' for _ in range(len(imgs))]
            if image_base_path_mode == 1:
                imgs_common_path = os.path.commonpath(imgs)
                images_url = [Path(str(img_path).replace('\\', '/')).relative_to(imgs_common_path) for img_path in imgs]
                path_common_path = os.path.commonpath([save_dltp_path, imgs_common_path])
                image_base_path = Path(imgs_common_path).relative_to(path_common_path)
                delete_length = len(Path(save_dltp_path).parent.parts) - len(Path(path_common_path).parts)
                add_prefix = '..'
                for _ in range(delete_length):
                    image_base_path = add_prefix / image_base_path
                image_base_path = str(image_base_path).replace('\\', '/')
            elif image_base_path_mode == 2:
                images_url = [str(img_path).replace('\\', '/') for img_path in imgs]
                image_base_path = ''
            elif image_base_path_mode == 3:
                common_path = os.path.commonpath(imgs)
                images_url = [str(img_path.relative_to(common_path)).replace('\\', '/') for img_path in imgs]
                image_base_path = common_path
            else:
                raise ValueError('Please enter the specified value, Optional:[1,2,3] ')
            if anomaly:
                method = 'ANOMALY_DETECTION'
            else:
                method = judge_method_type(infos[0].keys())

            all_labelclasses_name = []
            parent_labelclasses_id = []
            parent_labelclasses_name = []
            parent_labelclasses_color = []

        # Check whether a label is added
        for info in infos:
            for label in info['labels']:
                if (label not in all_labelclasses_name) and (label != 'no_label'):
                    all_labelclasses_name.append(label)
        all_labelclasses_name = sorted(all_labelclasses_name)

        if len(all_labelclasses_name) > len(parent_labelclasses_name):
            final_labelclasses_name = all_labelclasses_name
            final_labelclasses_id = [idx+1 for idx, value in enumerate(final_labelclasses_name)]
            final_labelclasses_color = parent_labelclasses_color
            # Add the rest of the color
            need_num = len(all_labelclasses_name) - len(parent_labelclasses_name)
            final_labelclasses_color.extend(get_color_list(need_num))
        else:
            final_labelclasses_name = parent_labelclasses_name
            final_labelclasses_id = parent_labelclasses_id
            final_labelclasses_color = parent_labelclasses_color

        imageid_labelclassesid_map = {}
        for idx in range(len(final_labelclasses_id)):
            imageid_labelclassesid_map[final_labelclasses_name[idx]] = final_labelclasses_id[idx]

        image_splits_mapping_type = []
        image_labels_labelclass_id = []
        for info in infos:
            image_splits_mapping_type.append(SPLITS2IMAGE_MAPPING_DICT[info.split_type])
            for idx in range(len(info['labels'])):
                if info['labels'] != ['no_label']:
                    image_labels_labelclass_id.append(imageid_labelclassesid_map[info['labels'][idx]])

        creation_time = int(time.time())
        modification_time = int(time.time())
        name = "Classification_" + str(os.path.basename(image_base_path))

        return images_pid, images_url, images_extra_data, image_labels_labelclass_id, image_splits_mapping_type, \
            final_labelclasses_id, final_labelclasses_name, final_labelclasses_color, image_base_path, method, \
            creation_time, modification_time, name

    def save_cls_res(self, save_dltp_path, parse_parent_dltp=None, image_base_path_mode=1, anomaly=False):
        gen = SqliteDltpGenerator(save_dltp_path)
        # get classification essential information
        cls_res = gen.parse_cls_parent_dltp(self.imgs, self.infos, save_dltp_path, parse_parent_dltp,
                                            image_base_path_mode, anomaly=anomaly)
        images_pid, images_url, images_extra_data, image_labels_labelclass_id, image_splits_mapping_type, \
            final_labelclasses_id, final_labelclasses_name, final_labelclasses_color, image_base_path, method, \
            creation_time, modification_time, name = cls_res

        # batch create eleven specific table
        # gen.batch_create_dltp_tables()
        gen.batch_get_cleaned_dltp_tables()
        # for table images
        gen.batch_inserttable_images(images_pid, images_url, images_extra_data)
        # for table image_labels
        gen.batch_inserttable_image_labelss(images_pid, image_labels_labelclass_id)
        # for table labelclasses
        gen.batch_inserttable_labelclasses(final_labelclasses_id, final_labelclasses_name, final_labelclasses_color)
        # for table image splits mapping
        gen.batch_inserttable_image_splits_mapping_type(images_pid, image_splits_mapping_type, parse_parent_dltp)
        # for table image splits
        gen.batch_inserttable_image_splits(image_splits_mapping_type, parse_parent_dltp)

        if parse_parent_dltp is not None:
            # for table project
            gen.batch_inserttable_project(parse_parent_dltp)
            # for table label custom data
            gen.batch_inserttable_label_custom_data(parse_parent_dltp)
            # for table label class custom data
            gen.batch_inserttable_label_class_custom_data(parse_parent_dltp)
            # for table image filters
            gen.batch_inserttable_image_filters(parse_parent_dltp)
            # for table image custom data
            gen.batch_inserttable_image_custom_data(parse_parent_dltp)
        else:
            # for table project
            gen.batch_inserttable_project(parse_parent_dltp, image_base_path, method, creation_time, modification_time,
                                          name)
            # for table image filters
            gen.batch_inserttable_image_filters(parse_parent_dltp, final_labelclasses_name)

            if anomaly:
                labelclass_id_list = []
                for idx, name in enumerate(final_labelclasses_name):
                    if name.lower() != 'good':
                        labelclass_id_list.append(final_labelclasses_id[idx])
                # for table label class custom data
                gen.batch_inserttable_label_class_custom_data(parse_parent_dltp, labelclass_id_list)


        gen.close_database()

    @staticmethod
    def parse_det_parent_dltp(imgs, infos, save_dltp_path, parse_parent_dltp, image_base_path_mode, rotate=True):
        from ..mvtec_dlp.region_blob import obj_to_region_blob
        from pyjvl.core.utilities.color import get_color_list

        if parse_parent_dltp:
            project_data = parse_parent_dltp.parse_project()
            image_base_path = project_data['image_base_path'][0]
            images_pid = [idx + 1 for idx in range(len(imgs))]
            images_extra_data = [b'\x00\x00\x00\x00' for _ in range(len(imgs))]
            if image_base_path_mode == 1:
                final_base_path = (parse_parent_dltp.database_filename.parent / image_base_path).resolve()
                images_url = [os.path.relpath(img_path.relative_to(final_base_path)).replace('\\', '/')
                              for img_path in imgs]
            elif image_base_path_mode == 2 or image_base_path_mode == 3:
                images_url = [os.path.join(image_base_path, img_path).replace('\\', '/') for img_path in imgs]
            else:
                raise ValueError('Please enter the specified value ')
            parent_labelclasses_data = parse_parent_dltp.parse_labelclasses()
            parent_labelclasses_id = parent_labelclasses_data['id']
            parent_labelclasses_name = parent_labelclasses_data['name']
            parent_labelclasses_color = parent_labelclasses_data['color']
            # Check whether a label is added
            all_labelclasses_name = parent_labelclasses_name
            method = project_data['method'][0]
            name = project_data['name'][0]
        else:
            images_pid = [idx + 1 for idx in range(len(imgs))]
            images_extra_data = [b'\x00\x00\x00\x00' for _ in range(len(imgs))]
            if image_base_path_mode == 1:
                imgs_common_path = os.path.commonpath(imgs)
                images_url = [Path(str(img_path).replace('\\', '/')).relative_to(imgs_common_path) for img_path in imgs]
                path_common_path = os.path.commonpath([save_dltp_path, imgs_common_path])
                image_base_path = Path(imgs_common_path).relative_to(path_common_path)
                delete_length = len(Path(save_dltp_path).parent.parts) - len(Path(path_common_path).parts)
                add_prefix = '..'
                for _ in range(delete_length):
                    image_base_path = add_prefix / image_base_path
                image_base_path = str(image_base_path).replace('\\', '/')
            elif image_base_path_mode == 2:
                images_url = [str(img_path).replace('\\', '/') for img_path in imgs]
                image_base_path = ''
            elif image_base_path_mode == 3:
                common_path = os.path.commonpath(imgs)
                images_url = [str(img_path.relative_to(common_path)).replace('\\', '/') for img_path in imgs]
                image_base_path = common_path
            else:
                raise ValueError('Please enter the specified value, Optional:[1,2,3]')
            method = judge_method_type(infos[0].keys())

            all_labelclasses_name = []
            parent_labelclasses_id = []
            parent_labelclasses_name = []
            parent_labelclasses_color = []

        for info in infos:
            for label in info['labels']:
                if label not in all_labelclasses_name:
                    all_labelclasses_name.append(label)
        all_labelclasses_name = sorted(all_labelclasses_name)

        if len(all_labelclasses_name) > len(parent_labelclasses_name):
            final_labelclasses_name = all_labelclasses_name
            final_labelclasses_id = [idx+1 for idx, value in enumerate(final_labelclasses_name)]
            final_labelclasses_color = parent_labelclasses_color
            # Add the rest of the color
            need_num = len(all_labelclasses_name) - len(parent_labelclasses_name)
            final_labelclasses_color.extend(get_color_list(need_num))
        else:
            final_labelclasses_name = parent_labelclasses_name
            final_labelclasses_id = parent_labelclasses_id
            final_labelclasses_color = parent_labelclasses_color

        imageid_labelclassesid_map = {}
        for idx in range(len(final_labelclasses_id)):
            imageid_labelclassesid_map[final_labelclasses_name[idx]] = final_labelclasses_id[idx]

        image_splits_mapping_type = []
        labels_labelclass_id = []
        labels_region = []
        labels_img_id = []
        for pid_idx, info in enumerate(infos):
            image_splits_mapping_type.append(SPLITS2IMAGE_MAPPING_DICT[info.split_type])
            for idx, label in enumerate(info['labels']):
                if label != '':
                    labels_img_id.append(images_pid[pid_idx])
                    labels_labelclass_id.append(imageid_labelclassesid_map[label])
            if not rotate:
                for region in info['boxes']:
                    if region != '':
                        obj_region = {}
                        obj_region['box'] = region
                        blob_region = obj_to_region_blob(obj_region)
                        labels_region.append(blob_region)
            else:
                for region in info['rot_boxes']:
                    if region != '':
                        obj_region = {}
                        obj_region['rot_box'] = region
                        blob_region = obj_to_region_blob(obj_region)
                        labels_region.append(blob_region)

        creation_time = int(time.time())
        modification_time = int(time.time())
        name_desc = str(os.path.basename(image_base_path)) if image_base_path != '' else 'instance1'
        if parse_parent_dltp:
            name = name
        else:
            if not rotate:
                name = "Detection_" + name_desc
            else:
                name = "DetectionOriented_" + name_desc

        return images_pid, images_url, images_extra_data, labels_img_id, labels_labelclass_id, labels_region, \
            image_splits_mapping_type, final_labelclasses_id, final_labelclasses_name, final_labelclasses_color, \
            image_base_path, method, creation_time, modification_time, name

    def save_det_res(self, save_dltp_path, parse_parent_dltp, image_base_path_mode=1, rotate=True):
        gen = SqliteDltpGenerator(save_dltp_path)
        # get detection essential information
        det_res = gen.parse_det_parent_dltp(self.imgs, self.infos, save_dltp_path, parse_parent_dltp,
                                            image_base_path_mode, rotate=rotate)
        images_pid, images_url, images_extra_data, labels_img_id, labels_labelclas_id, labels_region, \
            image_splits_mapping_type, final_labelclasses_id, final_labelclasses_name, final_labelclasses_color, \
            image_base_path, method, creation_time, modification_time, name = det_res
        # batch create eleven specific table
        # gen.batch_create_dltp_tables()
        gen.batch_get_cleaned_dltp_tables()
        # for table images
        gen.batch_inserttable_images(images_pid, images_url, images_extra_data)
        # for table labels
        if rotate:
            gen.batch_inserttable_labels(labels_img_id, labels_labelclas_id, labels_region, regiontype=2)
        else:
            gen.batch_inserttable_labels(labels_img_id, labels_labelclas_id, labels_region)
        # for table labelclasses
        gen.batch_inserttable_labelclasses(final_labelclasses_id, final_labelclasses_name, final_labelclasses_color)
        # for table image splits mapping
        gen.batch_inserttable_image_splits_mapping_type(images_pid, image_splits_mapping_type, parse_parent_dltp)
        # for table image splits
        gen.batch_inserttable_image_splits(image_splits_mapping_type, parse_parent_dltp)

        if parse_parent_dltp is not None:
            # for table project
            gen.batch_inserttable_project(parse_parent_dltp)
            # for table label custom data
            gen.batch_inserttable_label_custom_data(parse_parent_dltp)
            # for table label class custom data
            gen.batch_inserttable_label_class_custom_data(parse_parent_dltp)
            # for table image filters
            gen.batch_inserttable_image_filters(parse_parent_dltp)
            # for table image custom data
            gen.batch_inserttable_image_custom_data(parse_parent_dltp)
        else:
            # for table project
            gen.batch_inserttable_project(parse_parent_dltp, image_base_path, method, creation_time, modification_time,
                                          name)
            # for table image filters
            gen.batch_inserttable_image_filters(parse_parent_dltp, final_labelclasses_name)
        gen.close_database()

    @staticmethod
    def parse_seg_parent_dltp(imgs, infos, save_dltp_path, parse_parent_dltp, image_base_path_mode=1, polygon=False):
        from ..mvtec_dlp.region_blob import obj_to_region_blob
        from pyjvl.core.utilities.color import get_color_list

        if parse_parent_dltp:
            project_data = parse_parent_dltp.parse_project()
            image_base_path = project_data['image_base_path'][0]
            images_pid = [idx + 1 for idx in range(len(imgs))]
            images_extra_data = [b'\x00\x00\x00\x00' for _ in range(len(imgs))]
            if image_base_path_mode == 1:
                final_base_path = (parse_parent_dltp.database_filename.parent / image_base_path).resolve()
                images_url = [os.path.relpath(img_path.relative_to(final_base_path)).replace('\\', '/')
                              for img_path in imgs]
            elif image_base_path_mode == 2 or image_base_path_mode == 3:
                images_url = [os.path.join(image_base_path, img_path).replace('\\', '/') for img_path in imgs]
            else:
                raise ValueError('Please enter the specified value ')

            parent_labelclasses_data = parse_parent_dltp.parse_labelclasses()
            parent_labelclasses_id = parent_labelclasses_data['id']
            parent_labelclasses_name = parent_labelclasses_data['name']
            parent_labelclasses_color = parent_labelclasses_data['color']
            # Check whether a label is added
            all_labelclasses_name = parent_labelclasses_name
            method = project_data['method'][0]
            name = project_data['name'][0]
        else:
            images_pid = [idx + 1 for idx in range(len(imgs))]
            images_extra_data = [b'\x00\x00\x00\x00' for _ in range(len(imgs))]
            if image_base_path_mode == 1:
                imgs_common_path = os.path.commonpath(imgs)
                images_url = [Path(str(img_path).replace('\\', '/')).relative_to(imgs_common_path) for img_path in imgs]
                path_common_path = os.path.commonpath([save_dltp_path, imgs_common_path])
                image_base_path = Path(imgs_common_path).relative_to(path_common_path)
                delete_length = len(Path(save_dltp_path).parent.parts) - len(Path(path_common_path).parts)
                add_prefix = '..'
                for _ in range(delete_length):
                    image_base_path = add_prefix / image_base_path
                image_base_path = str(image_base_path).replace('\\', '/')
            elif image_base_path_mode == 2:
                images_url = [str(img_path).replace('\\', '/') for img_path in imgs]
                image_base_path = ''
            elif image_base_path_mode == 3:
                common_path = os.path.commonpath(imgs)
                images_url = [str(img_path.relative_to(common_path)).replace('\\', '/') for img_path in imgs]
                image_base_path = common_path
            else:
                raise ValueError('Please enter the specified value, Optional:[1,2,3]')
            method = judge_method_type(infos[0].keys())

            all_labelclasses_name = []
            parent_labelclasses_id = []
            parent_labelclasses_name = []
            parent_labelclasses_color = []

        for info in infos:
            for label in info['labels']:
                if label not in all_labelclasses_name:
                    all_labelclasses_name.append(label)
        all_labelclasses_name = sorted(all_labelclasses_name)

        if len(all_labelclasses_name) > len(parent_labelclasses_name):
            final_labelclasses_name = all_labelclasses_name
            final_labelclasses_id = [idx+1 for idx, value in enumerate(final_labelclasses_name)]
            final_labelclasses_color = parent_labelclasses_color
            # Add the rest of the color
            need_num = len(all_labelclasses_name) - len(parent_labelclasses_name)
            final_labelclasses_color.extend(get_color_list(need_num))
        else:
            final_labelclasses_name = parent_labelclasses_name
            final_labelclasses_id = parent_labelclasses_id
            final_labelclasses_color = parent_labelclasses_color

        imageid_labelclassesid_map = {}
        for idx in range(len(final_labelclasses_id)):
            imageid_labelclassesid_map[final_labelclasses_name[idx]] = final_labelclasses_id[idx]

        image_splits_mapping_type = []
        labels_labelclass_id = []
        labels_region = []
        labels_img_id = []
        for pid_idx, info in enumerate(infos):
            image_splits_mapping_type.append(SPLITS2IMAGE_MAPPING_DICT[info.split_type])
            for idx, label in enumerate(info['labels']):
                if label != '':
                    labels_img_id.append(images_pid[pid_idx])
                    labels_labelclass_id.append(imageid_labelclassesid_map[label])
            if not polygon:
                for region in info['regions']:
                    if region != '':
                        seg_region = {}
                        seg_region['mask'] = region
                        blob_region = obj_to_region_blob(seg_region)
                        labels_region.append(blob_region)
            else:
                for region in info['polygons']:
                    if region != '':
                        seg_region = {}
                        seg_region['poly'] = region
                        blob_region = obj_to_region_blob(seg_region)
                        labels_region.append(blob_region)

        creation_time = int(time.time())
        modification_time = int(time.time())
        name_desc = str(os.path.basename(image_base_path)) if image_base_path != '' else 'instance1'
        if parse_parent_dltp:
            name = name
        else:
            if not polygon:
                name = "Semantic_Segmentation_" + name_desc
            else:
                name = "Instance_Segmentation_" + name_desc

        return images_pid, images_url, images_extra_data, labels_img_id, labels_labelclass_id, labels_region, \
            image_splits_mapping_type, final_labelclasses_id, final_labelclasses_name, final_labelclasses_color, \
            image_base_path, method, creation_time, modification_time, name

    def save_seg_res(self, save_dltp_path, parse_parent_dltp, image_base_path_mode=1, polygon=False):
        gen = SqliteDltpGenerator(save_dltp_path)
        # get segmentation essential information
        seg_res = gen.parse_seg_parent_dltp(self.imgs, self.infos, save_dltp_path, parse_parent_dltp,
                                            image_base_path_mode, polygon=polygon)
        images_pid, images_url, images_extra_data, labels_img_id, labels_labelclas_id, labels_region, \
            image_splits_mapping_type, final_labelclasses_id, final_labelclasses_name, final_labelclasses_color, \
            image_base_path, method, creation_time, modification_time, name = seg_res
        # batch create eleven specific table
        # gen.batch_create_dltp_tables()
        gen.batch_get_cleaned_dltp_tables()
        # for table images
        gen.batch_inserttable_images(images_pid, images_url, images_extra_data)
        # for table labels
        gen.batch_inserttable_labels(labels_img_id, labels_labelclas_id, labels_region)
        # for table labelclasses
        gen.batch_inserttable_labelclasses(final_labelclasses_id, final_labelclasses_name, final_labelclasses_color)
        # for table image splits mapping
        gen.batch_inserttable_image_splits_mapping_type(images_pid, image_splits_mapping_type, parse_parent_dltp)
        # for table image splits
        gen.batch_inserttable_image_splits(image_splits_mapping_type, parse_parent_dltp)

        if parse_parent_dltp is not None:
            # for table project
            gen.batch_inserttable_project(parse_parent_dltp)
            # for table label custom data
            gen.batch_inserttable_label_custom_data(parse_parent_dltp)
            # for table label class custom data
            gen.batch_inserttable_label_class_custom_data(parse_parent_dltp)
            # for table image filters
            gen.batch_inserttable_image_filters(parse_parent_dltp)
            # for table image custom data
            gen.batch_inserttable_image_custom_data(parse_parent_dltp)
        else:
            # for table project
            gen.batch_inserttable_project(parse_parent_dltp, image_base_path, method, creation_time, modification_time,
                                          name)
            # for table image filters
            gen.batch_inserttable_image_filters(parse_parent_dltp, final_labelclasses_name)

        gen.close_database()

    def save(self, save_dltp_path, image_base_path_mode=1, anomaly=False):
        import shutil
        import os.path as osp

        ref_dltp_module = osp.abspath(osp.join(osp.abspath(osp.dirname(osp.realpath(__file__))),
                                               "reference_template.dltp"))
        shutil.copy(ref_dltp_module, save_dltp_path)
        # get parse dltp sqlite function
        if self.database_filename is not None:
            parse_parent_dltp = SqliteDltpParsing(self.database_filename)
        else:
            parse_parent_dltp = None
        # get generate dltp sqlite function
        label_type = self.infos[0].keys()

        if 'boxes' in label_type:
            self.save_det_res(save_dltp_path, parse_parent_dltp, image_base_path_mode, rotate=False)
        elif 'rot_boxes' in label_type:
            self.save_det_res(save_dltp_path, parse_parent_dltp, image_base_path_mode, rotate=True)
        elif 'regions' in label_type:
            self.save_seg_res(save_dltp_path, parse_parent_dltp, image_base_path_mode, polygon=False)
        elif 'polygons' in label_type:
            self.save_seg_res(save_dltp_path, parse_parent_dltp, image_base_path_mode, polygon=True)
        else:
            self.save_cls_res(save_dltp_path, parse_parent_dltp, image_base_path_mode, anomaly=anomaly)
