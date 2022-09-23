'''
Copyright (C) 2022 JABIL

'''
from pyjvl.core.data.dataset import ObjDetectionDataset

imgs = ["./a/b.jpg", "./c/d/c.jpg", "./a/d.jpg"]
infos = [{"labels": ["d", "e", "b"],
          "boxes": [[1, 2], [2, 3], [3, 4]]},
         {"labels": ["e", "d", "g"],
          "boxes": [[2, 4], [3, 6], [4, 8]]},
         {"labels": ["e", "f", "o"],
          "boxes": [[4, 4], [5, 5], [7, 7]]}]
other_imgs = ["./a/d.jpg", "./b/c.jpg"]
other_infos = [{"labels": ["d"],
                "boxes": [[2, 5]]},
               {"labels": ["a"],
                "boxes": [[6, 6]]}]


def test_merge():
    dataset = ObjDetectionDataset(imgs, infos)
    other_dataset = ObjDetectionDataset(other_imgs, other_infos)

    dataset = dataset | other_dataset
    assert len(dataset.imgs) == len(dataset.infos) == 4
    assert dataset.infos[1]["labels"] == ['e', 'f', 'o', 'd']
    assert dataset.infos[1]["boxes"] == [[4, 4], [5, 5], [7, 7], [2, 5]]


def test_merge_with_replace():
    dataset = ObjDetectionDataset(imgs, infos)
    other_dataset = ObjDetectionDataset(other_imgs, other_infos)

    dataset = dataset.merge(other_dataset, replace=True)
    assert len(dataset.imgs) == len(dataset.infos) == 4
    assert dataset.infos[1]["labels"] == ['d']
    assert dataset.infos[1]["boxes"] == [[2, 5]]


def test_add():
    dataset = ObjDetectionDataset(imgs, infos)
    other_dataset = ObjDetectionDataset(other_imgs, other_infos)
    dataset = dataset + other_dataset
    assert len(dataset.imgs) == 5
