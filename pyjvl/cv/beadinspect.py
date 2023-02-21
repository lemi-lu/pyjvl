"""
Copyright (C) 2022 JABIL

"""
import pickle
import math
from pyjvl import *

__all__ = ["BeadInspect"]


def _insert_points(coords, max_width=5):
    new_coords = []

    start_num = 0
    while start_num < len(coords) - 1:
        x1, y1 = coords[start_num]
        x2, y2 = coords[start_num + 1]

        temp_distance = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
        if temp_distance > max_width:
            new_coords.append(coords[start_num])
            insert_num = int(temp_distance // max_width) - 1

            if insert_num > 0:
                x_distance = np.abs(x2 - x1) / (insert_num + 1)
                y_distance = np.abs(y2 - y1) / (insert_num + 1)
                for idx in range(insert_num):
                    if x1 > x2:
                        add_coord_x = x1 - x_distance * (idx + 1)
                    else:
                        add_coord_x = x1 + x_distance * (idx + 1)
                    if y1 > y2:
                        add_coord_y = y1 - y_distance * (idx + 1)
                    else:
                        add_coord_y = y1 + y_distance * (idx + 1)
                    new_coords.append([round(add_coord_x, 2), round(add_coord_y, 2)])

        else:
            new_coords.append([x1, y1])
        start_num += 1

    new_coords.append(coords[-1])
    return new_coords


def _delete_points(coords, max_width=5):
    new_coords = []
    i = 0
    j = i + 1
    while j <= len(coords) - 1:
        x1, y1 = coords[i]
        x2, y2 = coords[j]

        temp_distance = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
        if temp_distance >= max_width:
            new_coords.append([x1, y1])
            i = j
            j = j + 1
        else:
            i = i
            j = j + 1

    new_coords.append(coords[-1])
    return new_coords


def _calc_angle(coords):
    """
        when y/x > 0， value range of atan(y/x) is 0~pi/2
        when y/x < 0， value range of atan(y/x) is -pi/2~0
    """
    radian = 0

    radians = []
    for idx in range(len(coords) - 1):
        x1, y1 = coords[idx]
        x2, y2 = coords[idx + 1]
        dx = x2 - x1
        dy = y2 - y1
        if x2 == x1:
            if y2 == y1:
                radian = 0
            elif y2 < y1:
                radian = 3.0 * math.pi / 2.0
            else:
                radian = math.pi / 2.0
        # first quadrant
        elif x2 > x1 and y2 > y1:
            radian = math.atan(dy / dx)
        # second quadrant
        elif x2 < x1 and y2 > y1:
            radian = math.pi / 2.0 + math.atan(-dx / dy)
        # third quadrant
        elif x2 < x1 and y2 < y1:
            radian = math.pi + math.atan(dy / dx)
        # fourth quadrant
        elif x2 > x1 and y2 < y1:
            radian = 3.0 * math.pi / 2 + math.atan(dx / -dy)

        degree = math.degrees(radian)
        radians.append(round(360 - degree, 2))
    # The angle direction of the first coordinate is consistent with that of the second coordinate
    radians.insert(0, radians[0])
    return radians


class BeadInspect:
    class BeadInspectParam:
        def __init__(self, train_img=None, coords=None, max_dist_coord_with_coord=5, caliper_shape_length1=10,
                     caliper_shape_length2=10, caliper_edge_transition='positive', caliper_edge_mode="single",
                     single_coverage_max=2, couple_width_max=2):
            """
            Parameters
            ----------
                caliper_edge_mode: indicates single mode or double mode when using caliper tool
                                    single : only detect single edge
                                    couple: detect two edges if exist
            """
            self.train_img = train_img
            self.coords = coords
            self.max_dist_coord_with_coord = max_dist_coord_with_coord
            self.caliper_shape_length1 = caliper_shape_length1
            self.caliper_shape_length2 = caliper_shape_length2
            self.caliper_edge_transition = caliper_edge_transition
            self.caliper_edge_mode = caliper_edge_mode
            self.single_coverage_max = single_coverage_max
            self.couple_width_max = couple_width_max

        def __repr__(self):
            return f'Train param: train_img: {self.train_img}, coords:{self.coords} , max_dist:' \
                   f'{self.max_dist_coord_with_coord}, caliper_shape_length1: {self.caliper_shape_length1}, ' \
                   f'caliper_shape_length2: {self.caliper_shape_length2}, caliper_edge_transition: ' \
                   f'{self.caliper_edge_transition}, caliper_edge_mode: {self.caliper_edge_mode}, ' \
                   f'single_coverage_max: {self.single_coverage_max}, couple_width_max: {self.couple_width_max}'

    def __init__(self, ):
        self.param = BeadInspect.BeadInspectParam()

    def set_param(self, param):
        self.param.train_img = param.train_img
        self.param.coords = param.coords
        self.param.max_dist_coord_with_coord = param.max_dist_coord_with_coord
        self.param.caliper_shape_length1 = param.caliper_shape_length1
        self.param.caliper_shape_length2 = param.caliper_shape_length2
        self.param.caliper_edge_transition = param.caliper_edge_transition
        self.param.caliper_edge_mode = param.caliper_edge_mode
        self.param.single_coverage_max = param.single_coverage_max
        self.param.couple_width_max = param.couple_width_max

    def _param_init(self):
        x_first, y_first = self.param.coords[0]
        x_last, y_last = self.param.coords[-1]
        coords_max_dist = np.sqrt((x_first - x_last) ** 2 + (y_first - y_last) ** 2)
        if self.param.max_dist_coord_with_coord:
            if (self.param.max_dist_coord_with_coord < 0) or (self.param.max_dist_coord_with_coord > coords_max_dist):
                raise Exception(
                    "Please enter the appropriate parameters!!! \nIf you input the correct parameters, \nyou will "
                    "be able to guarantee the model will get the proper ROI.")
        else:
            self.param.x0 = 5

    def train(self, train_img):
        self._param_init()
        # step1, If the distance between two points is too close, delete the next point
        new_coords = _delete_points(self.param.coords, self.param.max_dist_coord_with_coord)

        # step2, If the distance between two points is too far, insert an appropriate number of points
        final_coords = _insert_points(new_coords, self.param.max_dist_coord_with_coord)

        # step3, Calculate the angle of each point relative to the next point.
        final_angles = _calc_angle(final_coords)

        # step4 Set calipers for each point
        caliper_res = []
        if self.param.caliper_edge_mode == "single":
            tool = FindPointTool()
            for coord, angle in zip(final_coords, final_angles):
                tool.param.shape.angle = angle - 90
                tool.param.shape.x = coord[0]
                tool.param.shape.y = coord[-1]
                tool.param.edge.transition = self.param.caliper_edge_transition
                find_point = tool.run(train_img)
                caliper_res.append(find_point)
        elif self.param.caliper_edge_mode == "couple":
            tool = FindPointTool()
            couple_positive_res = []
            couple_negative_res = []
            for coord, angle in zip(final_coords, final_angles):
                tool.param.shape.angle = angle - 90
                tool.param.shape.x = coord[0]
                tool.param.shape.y = coord[-1]
                tool.param.edge.transition = 'positive'
                find_point = tool.run(train_img)
                couple_positive_res.append(find_point)

            for coord, angle in zip(final_coords, final_angles):
                tool.param.shape.angle = angle - 90
                tool.param.shape.x = coord[0]
                tool.param.shape.y = coord[-1]
                tool.param.edge.transition = 'negative'
                find_point = tool.run(train_img)
                couple_negative_res.append(find_point)

            for pos, neg in zip(couple_positive_res, couple_negative_res):
                if (pos.find and neg.find) is True:
                    temp_dis = np.sqrt((pos.x - neg.x) ** 2 + (pos.y - neg.y) ** 2)
                    caliper_res.append(round(temp_dis, 2))
                else:
                    caliper_res.append(None)

        else:
            raise Exception("The current algorithm only supports unilateral detection and bilateral detection\n"
                            "So, please select threshhold in params_list: ['single', 'couple']")

        return final_coords, final_angles, caliper_res

    @staticmethod
    def load_template(load_path):
        with open(load_path, 'rb') as f:
            data = pickle.load(f)

        return data

    def save_template(self, save_path):
        data = self.train(self.param.train_img)
        with open(save_path, 'wb') as f:
            pickle.dump(data, f)

    def run(self, test_img, temp_caliper_res):
        defects_info = []
        final_coords, final_angles, test_caliper_res = self.train(test_img)
        if self.param.caliper_edge_mode == "single":
            for idx, (temp_res, test_res) in enumerate(zip(temp_caliper_res, test_caliper_res)):
                caliper_calc_res = {}
                if (temp_res.find and test_res.find) is True:
                    temp_dis = np.sqrt((temp_res.x - test_res.x) ** 2 + (temp_res.y - test_res.y) ** 2)
                    if temp_dis < self.param.single_coverage_max:
                        pass
                    else:
                        caliper_calc_res["coords"] = final_coords[idx]
                        caliper_calc_res["angle"] = final_angles[idx] - 90
                        caliper_calc_res["width"] = self.param.caliper_shape_length1
                        caliper_calc_res["height"] = self.param.caliper_shape_length2
                        caliper_calc_res["index"] = idx

                elif (temp_res.find and test_res.find) is False:
                    pass
                else:
                    caliper_calc_res["coords"] = final_coords[idx]
                    caliper_calc_res["angle"] = final_angles[idx] - 90
                    caliper_calc_res["width"] = self.param.caliper_shape_length1
                    caliper_calc_res["height"] = self.param.caliper_shape_length2
                    caliper_calc_res["index"] = idx

                if len(caliper_calc_res) != 0:
                    defects_info.append(caliper_calc_res)

        elif self.param.caliper_edge_mode == "couple":
            for idx, (temp_res, test_res) in enumerate(zip(temp_caliper_res, test_caliper_res)):
                caliper_calc_res = {}
                if (temp_res is None) and (temp_res == test_res):
                    pass
                elif (test_res is None) or (temp_res is None):
                    caliper_calc_res["coords"] = final_coords[idx]
                    caliper_calc_res["angle"] = final_angles[idx] - 90
                    caliper_calc_res["width"] = self.param.caliper_shape_length1
                    caliper_calc_res["height"] = self.param.caliper_shape_length2
                    caliper_calc_res["index"] = idx

                elif np.abs(temp_res - test_res) < self.param.couple_width_max:
                    pass
                else:
                    caliper_calc_res["coords"] = final_coords[idx]
                    caliper_calc_res["angle"] = final_angles[idx] - 90
                    caliper_calc_res["width"] = self.param.caliper_shape_length1
                    caliper_calc_res["height"] = self.param.caliper_shape_length2
                    caliper_calc_res["index"] = idx

                if len(caliper_calc_res) != 0:
                    defects_info.append(caliper_calc_res)

        else:
            raise Exception("The current algorithm only supports unilateral detection and bilateral detection\n"
                            "So, please select threshhold in params_list: ['single', 'couple']")

        return defects_info
