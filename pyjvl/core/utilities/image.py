'''
Copyright (C) 2022 JABIL

'''
__all__ = ['open_img', 'save_img', 'get_img_shape',
           'draw_bboxes_on_img', 'draw_bboxes_on_img_pro', 'draw_polygons_on_img_pro']


def open_img(path, mode=None):
    '''
    In:
        path: img path
        mode: one of [None, 'L', 'RGB']
    Out:
        img (np.ndarray)
    '''
    from PIL import Image
    import warnings
    import numpy as np

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # EXIF warning from TiffPlugin
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        img = Image.open(path)
        if mode and img.mode != mode:
            img = img.convert(mode)
    return np.asarray(img)


def save_img(img, path, mode=None, img_quality=95):
    '''
    in:
        img (np.ndarray)
        path: img_path
    '''
    from PIL import Image
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img, mode).save(path, quality=img_quality)


def get_img_shape(img_path):
    '''
    in:
        img_path (str or Path):
    Out:
        img_shape (tuple): (H, W) or (H, W, C)
    '''
    from PIL import Image
    try:
        img = Image.open(img_path)
    except FileNotFoundError:
        print(f'FileNotFound: {img_path}')
        return (0, 0)

    if img.mode == 'L':
        img_shape = (img.height, img.width)
    elif img.mode == 'RGB':
        img_shape = (img.height, img.width, 3)
    else:
        img_shape = (img.height, img.width, img.mode)
    return img_shape


def draw_bboxes_on_img(img, bboxes, labels=None, color=(255, 0, 0),
                       font_scale=1, thickness=3, font_offset=(0, 0)):
    '''
    In:
        img: numpy image
        bboxes: [(l,t,r,b), ...]
        labels: ['a', 'b', ..]
        min_box_shape: (w,h)
    Out:
        img: numpy image
    '''
    import cv2

    if not bboxes:
        return img

    img = img.copy() # fix sametimes cv2 return cv2.UMat
    for i, bbox in enumerate(bboxes):
        l, t, r, b = [int(item) for item in bbox[:4]]
        img = cv2.rectangle(img, (l, t), (r, b), color=color, thickness=thickness)
        if labels:
            cv2.putText(img, labels[i], (l+font_offset[0], b+font_offset[1]),
                        cv2.FONT_ITALIC, font_scale, color, thickness)
    return img


def draw_polygons_on_img_pro(img, polygons, labels=None, colors=None, alpha=0.5, is_rect=False):
    '''
    In:
        img: numpy image
        polygons: [(x1, y1, x2, y2, x3, y3, ...), ...]
        labels: ['a', 'b', ..]
        colors: ['red', 'blue', ...]
        alpha (float): 0.5
    Out:
        img: numpy image
    '''
    import numpy as np
    import matplotlib as mpl
    import matplotlib.colors as mplc
    import matplotlib.figure as mplfigure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from pyjvl.core.utilities.region import polygon_to_bbox
    _SMALL_OBJECT_AREA_THRESH = 1000

    height, width = img.shape[:2]
    fig = mplfigure.Figure(frameon=False)
    dpi = fig.get_dpi()
    fig.set_size_inches(
            (width + 1e-2) / dpi,
            (height + 1e-2) / dpi,
        )
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.axis("off")
    ax.set_xlim(0.0, width)
    ax.set_ylim(height)

    default_font_size = max(np.sqrt(height * width) // 90, 10)


    def _change_color_brightness(color, brightness_factor):
        assert brightness_factor >= -1.0 and brightness_factor <= 1.0
        import colorsys
        color = mplc.to_rgb(color)
        polygon_color = colorsys.rgb_to_hls(*mplc.to_rgb(color))
        modified_lightness = polygon_color[1] + (brightness_factor * polygon_color[1])
        modified_lightness = 0.0 if modified_lightness < 0.0 else modified_lightness
        modified_lightness = 1.0 if modified_lightness > 1.0 else modified_lightness
        modified_color = colorsys.hls_to_rgb(polygon_color[0], modified_lightness, polygon_color[2])
        return modified_color

    for i, polygon in enumerate(polygons):
        color = 'gold'
        if colors:
            color = colors[i]
        if is_rect:
            box = polygon
            x0, y0, x1, y1 = box[:4]
            box_w = x1 - x0
            box_h = y1 - y0
            linewidth = max(default_font_size / 4, 1)
            patch = mpl.patches.Rectangle(
                (x0, y0),
                box_w,
                box_h,
                fill=False,
                edgecolor=color,
                linewidth=linewidth,
                alpha=alpha,
                linestyle='-',
            )
        else:
            if len(polygon)%2 == 1:
                polygon = polygon[:-1]

            box = polygon_to_bbox(polygon)
            x0, y0, x1, y1 = box[:4]
            # make edge color darker than the polygon color
            if alpha > 0.8:
                edge_color = _change_color_brightness(color, brightness_factor=-0.7)
            else:
                edge_color = color
                edge_color = mplc.to_rgb(edge_color) + (1,)

            polygon = np.array(polygon).reshape(-1, 2)
            patch = mpl.patches.Polygon(
                polygon,
                fill=True,
                facecolor=mplc.to_rgb(color) + (alpha,),
                edgecolor=edge_color,
                linewidth=max(default_font_size // 15, 1),
            )
        ax.add_patch(patch)

        if labels:
            text = labels[i]

            horizontal_alignment = "left"
            instance_area = (y1 - y0) * (x1 - x0)
            text_pos = (x0, y0)
            if (instance_area < _SMALL_OBJECT_AREA_THRESH or y1 - y0 < 40):
                if y1 >= height - 5:
                    text_pos = (x1, y0)
                else:
                    text_pos = (x0, y1)

            height_ratio = (y1 - y0) / np.sqrt(height * width)
            lighter_color = _change_color_brightness(color, brightness_factor=0.7)
            font_size = (
                np.clip((height_ratio - 0.02) / 0.08 + 1, 1.2, 2)
                * 0.5
                * default_font_size
            )

            lighter_color = np.maximum(list(mplc.to_rgb(lighter_color)), 0.2)
            lighter_color[np.argmax(lighter_color)] = max(0.8, np.max(lighter_color))

            ax.text(
                text_pos[0],
                text_pos[1],
                text,
                size=font_size,
                family="sans-serif",
                bbox={"facecolor": "black", "alpha": 0.8, "pad": 0.7, "edgecolor": "none"},
                verticalalignment="top",
                horizontalalignment=horizontal_alignment,
                color=lighter_color,
                zorder=10,
                rotation=0,
            )

    s, (width, height) = canvas.print_to_buffer()
    buffer = np.frombuffer(s, dtype="uint8")
    img_rgba = buffer.reshape(height, width, 4)
    rgb, alpha = np.split(img_rgba, [3], axis=2)

    alpha = alpha.astype("float32") / 255.0
    if len(img.shape) == 2:
        img = img[:,:,None]
    visualized_image = img * (1 - alpha) + rgb * alpha

    visualized_image = visualized_image.astype("uint8")
    return visualized_image


def draw_bboxes_on_img_pro(img, bboxes, labels=None, colors=None, alpha=0.5):
    '''
    In:
        img: numpy image
        bboxes: [(l,t,r,b), ...]
        labels: ['a', 'b', ..]
        colors: ['red', 'blue', ...]
        alpha (float): 0.5
    Out:
        img: numpy image
    '''
    return draw_polygons_on_img_pro(img, bboxes, labels=labels,
                                   colors=colors, alpha=alpha, is_rect=True)