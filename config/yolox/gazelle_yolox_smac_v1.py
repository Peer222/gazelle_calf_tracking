import torch
import torch.distributed as dist
import json

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.act = "lrelu"
        self.basic_lr_per_img = 0.0013607354585
        self.batch_size = 19
        self.depth = 0.1143826021438
        self.ema = False
        self.hsv_prob = 0.1298337862392
        self.input_size = (32 * 32, 32 * 32)
        self.test_size = self.input_size
        self.min_lr_ratio = 0.5447385365143
        self.mixup_prob = 0.9288653439166
        self.mosaic_prob = 0.5505457330593
        self.nmsthre = 0.1599231896194
        self.no_aug_epochs = 1
        self.scheduler = "warmcos"
        self.test_conf = 0.0257414142176
        self.warmup_epochs = 2
        self.width = 2 / 8

        self.exp_name = "yolox_gazelle_smac_v1"

        self.train_ann = "train_batch_400_absent_42.json"
        self.val_ann = "val_batch_400_absent_42.json"
        self.test_ann = "test_batch_400_absent_42.json"

        self.seed = 42
        self.num_classes = 4
        self.data_dir = "data/gazelle_calf_coco"
        self.print_interval = 500
        self.eval_interval = 3
        self.save_history_ckpt = False
        self.output_dir = "./results/yolox"

        self.max_epoch = 30

        with open(f"{self.data_dir}/annotations/{self.test_ann}") as f:
            categories = json.load(f)["categories"]
            self.classes = []
            for cat in categories:
                self.classes.append(cat["name"])

    def get_data_loader(
        self, batch_size, is_distributed, no_aug=False, cache_img=False
    ):
        from yolox.data import (
            COCODataset,
            TrainTransform,
            YoloBatchSampler,
            DataLoader,
            InfiniteSampler,
            MosaicDetection,
            worker_init_reset_seed,
        )
        from yolox.utils import wait_for_the_master

        with wait_for_the_master():
            dataset = COCODataset(
                data_dir=self.data_dir,
                json_file=self.train_ann,
                name="frames",
                img_size=self.input_size,
                preproc=TrainTransform(
                    max_labels=50, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob
                ),
                cache=cache_img,
            )

        dataset = MosaicDetection(
            dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=120, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob
            ),
            degrees=self.degrees,
            translate=self.translate,
            mosaic_scale=self.mosaic_scale,
            mixup_scale=self.mixup_scale,
            shear=self.shear,
            enable_mixup=self.enable_mixup,
            mosaic_prob=self.mosaic_prob,
            mixup_prob=self.mixup_prob,
        )

        self.dataset = dataset

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()

        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)

        batch_sampler = YoloBatchSampler(
            sampler=sampler,
            batch_size=batch_size,
            drop_last=False,
            mosaic=not no_aug,
        )

        dataloader_kwargs = {"num_workers": self.data_num_workers, "pin_memory": True}
        dataloader_kwargs["batch_sampler"] = batch_sampler

        # Make sure each process has different random seed, especially for 'fork' method.
        # Check https://github.com/pytorch/pytorch/issues/63311 for more details.
        dataloader_kwargs["worker_init_fn"] = worker_init_reset_seed

        train_loader = DataLoader(self.dataset, **dataloader_kwargs)

        return train_loader

    def get_eval_loader(self, batch_size, is_distributed, testdev=False, legacy=False):
        from yolox.data import COCODataset, ValTransform

        valdataset = COCODataset(
            data_dir=self.data_dir,
            json_file=self.val_ann if not testdev else self.test_ann,
            name="frames" if not testdev else "frames",
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy),
        )

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(
                valdataset, shuffle=False
            )
        else:
            sampler = torch.utils.data.SequentialSampler(valdataset)

        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "sampler": sampler,
        }
        dataloader_kwargs["batch_size"] = batch_size
        val_loader = torch.utils.data.DataLoader(valdataset, **dataloader_kwargs)

        return val_loader
