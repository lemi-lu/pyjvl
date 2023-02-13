"""
Copyright (C) 2022 JABIL

"""
import cv2
import numpy as np

__all__ = ["PatInspect"]


class PatInspect:
    class PatInspectParam:
        def __init__(self, x0=0, y0=0, width=0, height=0, scale=1, offset=0, normalization_mode=0):
            """
            Return the trained template image

            Parameters
            ----------
                x0: this is the original point x which is based on the top left corner of the image
                y0: this is the original point y which is based on the top left corner of the image
                width: this is the width of image
                height: this is the height of image
                scale: default=1, Increasing Threshold Scale increases the contrast of edge information
                offset: default=0, increasing Threshold Offset increases overall brightnes
                normalization_mode: select range:["identity", "HistorgramEqualization"]a
                    0 ==> "identity"
                            The identity method actually does not perform runtime image normalization at all
                    1 ==> "HistorgramEqualization"
                            The histogram equalization method compares the histogram of the training pattern with the
                            histogram of the runtime image and adjusts the pixel values of the runtime image so that
                            the histograms match
                    2 ==> "MeanAndStuDev"
                            The mean value and standard deviation method compares the line plots of the training graph
                            and the running time graph, and adjusts the values in the entire running time graph to be flat
                            and flat for convenience.  Not Implemented
                    3 ==> "MatchTails"  Not Implemented
                    4 ==> "RobustLineFit"  Not Implemented
                    5 ==> "LocalCorrection"  Not Implemented
                    6 ==> "LocalCorrectionEnhanced"  Not Implemented
            """
            self.x0 = x0
            self.y0 = y0
            self.width = width
            self.height = height
            self.scale = scale
            self.offset = offset
            self.normalization_mode = normalization_mode

        def __repr__(self):
            return f'Train Param: x0:{self.x0} , y0:{self.y0}, width: {self.width}, height:{self.height}, scale: ' \
                   f'{self.scale}, offset: {self.offset}, normalization_mode: {self.normalization_mode}'

    def __init__(self):
        self.train_image_list = []
        self.param = PatInspect.PatInspectParam()

    def set_param(self, param):
        self.param.x0 = param.x0
        self.param.y0 = param.y0
        self.param.width = param.width
        self.param.height = param.height
        self.param.scale = param.scale
        self.param.offset = param.offset
        self.param.normalization_mode = param.normalization_mode

    @staticmethod
    def _single_pat_mode(pat_img):
        # step1 standard deviation formula
        sobelx = cv2.Sobel(pat_img, ddepth=cv2.CV_64F, dx=1, dy=0, ksize=3, scale=0.25)
        sobely = cv2.Sobel(pat_img, ddepth=cv2.CV_64F, dx=0, dy=1, ksize=3, scale=0.25)
        sobel_img = cv2.magnitude(sobelx, sobely)
        return sobel_img

    def _multi_pat_mode(self):
        roi_pat = self.train_image_list[0][self.param.y0:self.param.y0 + self.param.height,
                  self.param.x0:self.param.x0 + self.param.width]
        multi_img = np.zeros_like(roi_pat, dtype=np.int32)
        for img in self.train_image_list:
            roi_img = img[self.param.y0:self.param.y0 + self.param.height,
                      self.param.x0:self.param.x0 + self.param.width]
            multi_img += np.int32(roi_img)
        multi_img = multi_img / len(self.train_image_list)
        return multi_img.astype("uint8")

    def _param_init(self, pat_img):
        img_height, img_width = pat_img.shape[:2]
        if self.param.x0:
            if (self.param.x0 < 0) or (self.param.x0 > self.param.width):
                raise Exception(
                    "Please enter the appropriate parameters!!! \nIf you input the correct parameters, \nyou will "
                    "be able to guarantee the model will get the proper ROI.")
        else:
            self.param.x0 = 0

        if self.param.y0:
            if (self.param.y0 < 0) or (self.param.y0 > self.param.height):
                raise Exception(
                    "Please enter the appropriate parameters!!! \nIf you input the correct parameters, \nyou will "
                    "be able to guarantee the model will get the proper ROI.")
        else:
            self.param.y0 = 0

        if self.param.width:
            if (self.param.width < 0) or (self.param.width > img_width):
                raise Exception(
                    "Please enter the appropriate parameters!!! \nIf you input the correct parameters, \nyou will "
                    "be able to guarantee the model will get the proper ROI.")
        else:
            self.param.width = img_width

        if self.param.height:
            if (self.param.height < 0) or (self.param.height > img_height):
                raise Exception(
                    "Please enter the appropriate parameters!!! \nIf you input the correct parameters, \nyou will "
                    "be able to guarantee the model will get the proper ROI.")
        else:
            self.param.height = img_height

    def train(self):
        self._param_init(self.train_image_list[0])
        if len(self.train_image_list) == 1:
            pat_img = self.train_image_list[0][self.param.y0:self.param.y0 + self.param.height,
                      self.param.x0:self.param.x0 + self.param.width]
            train_img = self._single_pat_mode(pat_img)
        else:
            pat_img = self._multi_pat_mode()
            train_img = self._single_pat_mode(pat_img)

        # step2 calculate threshold
        threshold_pat_img = self.param.scale * train_img + self.param.offset

        return pat_img, threshold_pat_img

    @staticmethod
    def load_template(load_path):
        return cv2.imread(load_path, 0)

    def save_template(self, save_path):
        _, temp_img = self.train()
        cv2.imwrite(save_path, temp_img)

    def run(self, test_img):
        """
        Returns the matching result of the test image and the template image

        """
        assert test_img.shape == self.train_image_list[0].shape, "The size of input img is " \
                                                           "inconsistent with that of template"

        self._param_init(test_img)
        test_img = test_img[self.param.y0:self.param.y0 + self.param.height,
                   self.param.x0:self.param.x0 + self.param.width]

        pat_img, threshold_pat_img = self.train()

        # image normalization
        if self.param.normalization_mode == 0:
            test_img = test_img
            pat_img = pat_img
        elif self.param.normalization_mode == 1:
            test_img = cv2.equalizeHist(test_img)
            pat_img = cv2.equalizeHist(pat_img)
        else:
            raise Exception("Please enter the correct number, the range is (0, 1)")

        raw_difference_image = np.where(pat_img > test_img, pat_img - test_img, 0)

        assert raw_difference_image.shape == threshold_pat_img.shape, "The size of input img is inconsistent" \
                                                                      " with that of template"
        threshold_difference_image = np.where(raw_difference_image > threshold_pat_img,
                                              raw_difference_image - threshold_pat_img, 0)

        return threshold_difference_image
