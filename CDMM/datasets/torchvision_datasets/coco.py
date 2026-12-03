"""
Copy-Paste from torchvision, but add utility of caching images on memory
"""
from torchvision.datasets.vision import VisionDataset
from PIL import Image
import os
import os.path
from io import BytesIO


def normalize_coco_ids(coco):
    """Normalize non-integer image/annotation IDs for tensor/evaluator use."""
    images = coco.dataset.get('images', [])
    annotations = coco.dataset.get('annotations', [])
    if all(isinstance(image.get('id'), int) for image in images) and all(
            isinstance(annotation.get('id'), int) for annotation in annotations):
        return coco

    image_id_map = {
        image['id']: index
        for index, image in enumerate(sorted(images, key=lambda item: str(item['id'])), 1)
    }
    for image in images:
        image['id'] = image_id_map[image['id']]
    for annotation_id, annotation in enumerate(annotations, 1):
        annotation['id'] = annotation_id
        annotation['image_id'] = image_id_map[annotation['image_id']]
    coco.createIndex()
    return coco


class CocoDetection(VisionDataset):
    """`MS Coco Detection <http://mscoco.org/dataset/#detections-challenge2016>`_ Dataset.
    Args:
        root (string): Root directory where images are downloaded to.
        annFile (string): Path to json annotation file.
        transform (callable, optional): A function/transform that  takes in an PIL image
            and returns a transformed version. E.g, ``transforms.ToTensor``
        target_transform (callable, optional): A function/transform that takes in the
            target and transforms it.
        transforms (callable, optional): A function/transform that takes input sample and its target as entry
            and returns a transformed version.
    """

    def __init__(self, root, annFile, transform=None, target_transform=None, transforms=None,
                 cache_mode=False, local_rank=0, local_size=1):
        super(CocoDetection, self).__init__(root, transforms, transform, target_transform)
        from pycocotools.coco import COCO
        self.coco = normalize_coco_ids(COCO(annFile))
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.cache_mode = cache_mode
        self.local_rank = local_rank
        self.local_size = local_size
        if cache_mode:
            self.cache = {}
            self.cache_images()

    def cache_images(self):
        self.cache = {}
        for index, img_id in zip(range(len(self.ids)), self.ids):
            if index % self.local_size != self.local_rank:
                continue
            path = self.coco.loadImgs(img_id)[0]['file_name']
            with open(os.path.join(self.root, path), 'rb') as f:
                self.cache[path] = f.read()

    def get_image(self, path):
        if self.cache_mode:
            if path not in self.cache.keys():
                with open(os.path.join(self.root, path), 'rb') as f:
                    self.cache[path] = f.read()
            return Image.open(BytesIO(self.cache[path])).convert('RGB')
        return Image.open(os.path.join(self.root, path)).convert('RGB')

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: Tuple (image, target). target is the object returned by ``coco.loadAnns``.
        """
        coco = self.coco
        img_id = self.ids[index]
        # Direct index access supports both standard integer IDs and datasets
        # such as ArTaxOr that use string IDs. pycocotools otherwise treats a
        # bare string as an iterable of individual characters.
        target = [dict(annotation) for annotation in coco.imgToAnns.get(img_id, [])]

        path = coco.imgs[img_id]['file_name']

        img = self.get_image(path)
        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.ids)
