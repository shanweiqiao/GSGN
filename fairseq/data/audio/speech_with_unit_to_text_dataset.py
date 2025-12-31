# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import csv
import io
import logging
import os.path as op
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from itertools import groupby
from fairseq.data import (
    ConcatDataset,
    Dictionary,
    FairseqDataset,
    ResamplingDataset,
    data_utils as fairseq_data_utils,
)
from fairseq.data.audio.audio_utils import get_fbank, get_waveform
from fairseq.data.audio.feature_transforms import CompositeAudioFeatureTransform
from fairseq.data.audio.speech_to_text_dataset import S2TDataConfig, get_features_or_waveform


logger = logging.getLogger(__name__)

def _collate_frames(
    frames: List[torch.Tensor], is_audio_input: bool = False
) -> torch.Tensor:
    """
    Convert a list of 2D frames into a padded 3D tensor
    Args:
        frames (list): list of 2D frames of size L[i]*f_dim. Where L[i] is
            length of i-th frame and f_dim is static dimension of features
    Returns:
        3D tensor of size len(frames)*len_max*f_dim where len_max is max of L[i]
    """
    max_len = max(frame.size(0) for frame in frames)
    if is_audio_input:
        out = frames[0].new_zeros((len(frames), max_len))
    else:
        out = frames[0].new_zeros((len(frames), max_len, frames[0].size(1)))
    for i, v in enumerate(frames):
        out[i, : v.size(0)] = v
    return out

class SU2TDataConfig(S2TDataConfig):
    def __init__(self, yaml_path):
        super().__init__(yaml_path)

    ### hyc
    @property
    def use_unit_shrink(self):
        """fairseq vocabulary file under data root"""
        return self.config.get("use_unit_shrink", False)
    ###

class SpeechWithUnitToTextDataset(FairseqDataset):
    LANG_TAG_TEMPLATE = "<lang:{}>"

    def __init__(
        self,
        split: str,
        is_train_split: bool,
        data_cfg: SU2TDataConfig,
        audio_paths: List[str],
        n_frames: List[int],
        units: List[str], ### hyc
        src_texts: Optional[List[str]] = None,
        tgt_texts: Optional[List[str]] = None,
        speakers: Optional[List[str]] = None,
        src_langs: Optional[List[str]] = None,
        tgt_langs: Optional[List[str]] = None,
        ids: Optional[List[str]] = None,
        src_dict: Optional[Dictionary] = None,
        tgt_dict: Optional[Dictionary] = None,
        pre_tokenizer=None,
        bpe_tokenizer=None,
        src_bpe_tokenizer=None
    ):
        self.split, self.is_train_split = split, is_train_split
        self.data_cfg = data_cfg
        self.audio_paths, self.n_frames = audio_paths, n_frames
        self.n_samples = len(audio_paths)
        if data_cfg.share_src_and_tgt:
            src_texts = tgt_texts
        assert len(n_frames) == self.n_samples > 0
        ### hyc
        self.with_unit = bool(units)
        self.use_unit_shrink = self.data_cfg.use_unit_shrink
        self.units = units
        ###
        assert src_texts is None or len(src_texts) == self.n_samples
        assert tgt_texts is None or len(tgt_texts) == self.n_samples
        assert speakers is None or len(speakers) == self.n_samples
        assert src_langs is None or len(src_langs) == self.n_samples
        assert tgt_langs is None or len(tgt_langs) == self.n_samples
        assert ids is None or len(ids) == self.n_samples
        assert (tgt_dict is None and tgt_texts is None) or (
            tgt_dict is not None and tgt_texts is not None
        )
        self.src_texts, self.tgt_texts = src_texts, tgt_texts
        self.src_langs, self.tgt_langs = src_langs, tgt_langs
        self.src_dict = src_dict
        self.tgt_dict = tgt_dict
        self.check_tgt_lang_tag()
        self.ids = ids
        self.shuffle = data_cfg.shuffle if is_train_split else False

        self.feature_transforms = CompositeAudioFeatureTransform.from_config_dict(
            self.data_cfg.get_feature_transforms(split, is_train_split)
        )

        self.pre_tokenizer = pre_tokenizer
        self.bpe_tokenizer = bpe_tokenizer
        self.src_bpe_tokenizer = src_bpe_tokenizer

        logger.info(self.__repr__())

    def __repr__(self):
        return (
            self.__class__.__name__
            + f'(split="{self.split}", n_samples={self.n_samples}, '
            f"prepend_tgt_lang_tag={self.data_cfg.prepend_tgt_lang_tag}, "
            f"shuffle={self.shuffle}, transforms={self.feature_transforms}, "
            ### hyc
            f"with_unit={self.with_unit}, "
            f"use_unit_shrink={self.use_unit_shrink}), "
            ###
        )

    @classmethod
    def is_lang_tag(cls, token):
        pattern = cls.LANG_TAG_TEMPLATE.replace("{}", "(.*)")
        return re.match(pattern, token)

    def check_tgt_lang_tag(self):
        if self.data_cfg.prepend_tgt_lang_tag:
            assert self.tgt_langs is not None and self.tgt_dict is not None
            tgt_lang_tags = [
                self.LANG_TAG_TEMPLATE.format(t) for t in set(self.tgt_langs)
            ]
            assert all(t in self.tgt_dict for t in tgt_lang_tags)

    def tokenize_text(self, text: str, is_src=False):
        if self.pre_tokenizer is not None:
            text = self.pre_tokenizer.encode(text)
        if self.bpe_tokenizer is not None:
            text = self.bpe_tokenizer.encode(text) if not is_src else self.src_bpe_tokenizer.encode(text)
        return text

    ### hyc
    def preprocess_unit(self, unit: str):
        unit_list = list(map(int, unit.split()))
        if self.use_unit_shrink:
            unit_list = [key for key, _ in groupby(unit_list)]
        unit_tensor = torch.tensor(unit_list, dtype=torch.int) + 4
        return unit_tensor
    ###

    def __getitem__(
        self, index: int
    ) -> Tuple[int, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.with_unit:
            mel_feature = get_features_or_waveform(
                self.audio_paths[index], need_waveform=False
            )
            if self.feature_transforms is not None:
                mel_feature = self.feature_transforms(mel_feature)
            mel_feature = torch.from_numpy(mel_feature).float()
            unit_feature = self.preprocess_unit(self.units[index])
            source = (mel_feature, unit_feature)
        else:
            ###
            source = get_features_or_waveform(
                self.audio_paths[index],
                need_waveform=self.data_cfg.use_audio_input or self.is_train_split
            )

            if self.feature_transforms is not None:
                assert not self.data_cfg.use_audio_input
                source = self.feature_transforms(source)
            source = torch.from_numpy(source).float()

        target = None
        if self.tgt_texts is not None:
            tokenized = self.tokenize_text(self.tgt_texts[index])
            target = self.tgt_dict.encode_line(
                tokenized, add_if_not_exist=False, append_eos=True
            ).long()
            if self.data_cfg.prepend_tgt_lang_tag:
                lang_tag = self.LANG_TAG_TEMPLATE.format(self.tgt_langs[index])
                lang_tag_idx = self.tgt_dict.index(lang_tag)
                target = torch.cat((torch.LongTensor([lang_tag_idx]), target), 0)

        transcript = None

        if self.src_dict is not None and self.src_texts is not None and self.src_bpe_tokenizer is not None:
            tokenized = self.tokenize_text(self.src_texts[index], True)
            transcript = self.src_dict.encode_line(
                tokenized, add_if_not_exist=False, append_eos=True
            ).long()
        return index, source, target, transcript

    def __len__(self):
        return self.n_samples

    def collater(self, samples: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]) -> Dict:
        if len(samples) == 0:
            return {}
        indices = torch.tensor([i for i, _, _, _ in samples], dtype=torch.long)
        
        ### hyc
        if self.with_unit:
            frames = _collate_frames(
                [s[0] for _, s, _, _ in samples], False
            )
            n_frames = torch.tensor([s[0].size(0) for _, s, _, _ in samples], dtype=torch.long)
            units = fairseq_data_utils.collate_tokens(
                [s[1] for _, s, _, _ in samples],
                pad_idx=1,
                left_pad=False,
                move_eos_to_beginning=False
            )
            # print(f"samples is : {len(samples)}")
            # print(samples)
            # print(f"frames is : {frames}")
            # print(f"units is : {units}")
            # print(f"frames is : {frames.size()}")
            # print(f"units is : {units.size()}")
            # exit(0)
            n_units = torch.tensor([s[1].size(0) for _, s, _, _ in samples], dtype=torch.int)
            # sort samples by descending number of frames
            n_frames, order = n_frames.sort(descending=True)
            indices = indices.index_select(0, order)
            frames = frames.index_select(0, order)
            units = units.index_select(0, order)
            n_units = n_units.index_select(0, order)

        else:
        ###
            frames = _collate_frames(
                [s for _, s, _, _ in samples], self.data_cfg.use_audio_input
            )
            # sort samples by descending number of frames
            n_frames = torch.tensor([s.size(0) for _, s, _, _ in samples], dtype=torch.long)
            n_frames, order = n_frames.sort(descending=True)
            indices = indices.index_select(0, order)
            frames = frames.index_select(0, order)

        target, target_lengths = None, None
        prev_output_tokens = None
        ntokens = None
        if self.tgt_texts is not None:
            target = fairseq_data_utils.collate_tokens(
                [t for _, _, t, _ in samples],
                self.tgt_dict.pad(),
                self.tgt_dict.eos(),
                left_pad=False,
                move_eos_to_beginning=False,
            )
            target = target.index_select(0, order)
            target_lengths = torch.tensor(
                [t.size(0) for _, _, t, _ in samples], dtype=torch.long
            ).index_select(0, order)
            prev_output_tokens = fairseq_data_utils.collate_tokens(
                [t for _, _, t, _ in samples],
                self.tgt_dict.pad(),
                self.tgt_dict.eos(),
                left_pad=False,
                move_eos_to_beginning=True,
            )
            prev_output_tokens = prev_output_tokens.index_select(0, order)
            ntokens = sum(t.size(0) for _, _, t, _ in samples)

        if self.src_dict is not None and self.src_texts is not None:
            transcript = fairseq_data_utils.collate_tokens(
                [t for _, _, _, t in samples],
                self.src_dict.pad(),
                self.src_dict.eos(),
                left_pad=False,
                move_eos_to_beginning=False,
            )
            transcript = transcript.index_select(0, order)
            transcript_lengths = torch.tensor(
                [t.size(0) for _, _, _, t in samples], dtype=torch.long
            ).index_select(0, order)
            transcript_ntokens = sum(t.size(0) for _, _, _, t in samples)
        else:
            transcript = None
            transcript_lengths = None
            transcript_ntokens = None

        out = {
            "id": indices,
            "net_input": {
                "src_tokens": frames,
                "src_lengths": n_frames,
                "prev_output_tokens": prev_output_tokens,
            },
            "transcript": {
                "tokens": transcript,
                "lengths": transcript_lengths,
                "ntokens": transcript_ntokens,
            },
            "target": target,
            "target_lengths": target_lengths,
            "ntokens": ntokens,
            "nsentences": len(samples),
        }
        ### hyc
        if self.with_unit:
            out["net_input"]["unit"] = units
            out["net_input"]["unit_lengths"] = n_units
        ###
        return out

    def num_tokens(self, index):
        return self.n_frames[index]

    def size(self, index):
        t_len = 0
        if self.tgt_texts is not None:
            tokenized = self.tokenize_text(self.tgt_texts[index])
            t_len = len(tokenized.split(" "))
        return self.n_frames[index], t_len

    @property
    def sizes(self):
        return np.array(self.n_frames)

    @property
    def can_reuse_epoch_itr_across_epochs(self):
        return True

    def ordered_indices(self):
        if self.shuffle:
            order = [np.random.permutation(len(self))]
        else:
            order = [np.arange(len(self))]
        # first by descending order of # of frames then by original/random order
        order.append([-n for n in self.n_frames])
        return np.lexsort(order)

    def prefetch(self, indices):
        raise False


class SpeechWithUnitToTextDatasetCreator(object):
    # mandatory columns
    KEY_ID, KEY_AUDIO, KEY_N_FRAMES = "id", "audio", "n_frames"
    KEY_TGT_TEXT = "tgt_text"
    # optional columns
    KEY_SPEAKER, KEY_SRC_TEXT = "speaker", "src_text"
    KEY_SRC_LANG, KEY_TGT_LANG = "src_lang", "tgt_lang"
    # default values
    #DEFAULT_SPEAKER = DEFAULT_SRC_TEXT = DEFAULT_LANG = ""
    ### hyc
    DEFAULT_ID = DEFAULT_AUDIO = DEFAULT_N_FRAMES = DEFAULT_SPEAKER = DEFAULT_SRC_TEXT = DEFAULT_LANG = ""
    KEY_UNIT = "unit"
    ###

    @classmethod
    def _from_list(
        cls,
        split_name: str,
        is_train_split,
        samples: List[List[Dict]],
        data_cfg: SU2TDataConfig,
        tgt_dict,
        pre_tokenizer,
        bpe_tokenizer,
        src_dict=None,
        src_bpe_tokenizer=None
    ) -> SpeechWithUnitToTextDataset:
        audio_paths, n_frames, src_texts, tgt_texts, ids = [], [], [], [], []
        speakers, src_langs, tgt_langs = [], [], []
        ### hyc
        units = []
        ###
        for s in samples:
            ids.extend([ss[cls.KEY_ID] for ss in s])
            audio_paths.extend(
                [op.join(data_cfg.audio_root, ss[cls.KEY_AUDIO]) for ss in s]
            )
            n_frames.extend([int(ss[cls.KEY_N_FRAMES]) for ss in s])
            ### hyc
            units.extend([ss[cls.KEY_UNIT] for ss in s])
            ###
            tgt_texts.extend([ss[cls.KEY_TGT_TEXT] for ss in s])
            src_texts.extend(
                [ss.get(cls.KEY_SRC_TEXT, cls.DEFAULT_SRC_TEXT) for ss in s]
            )
            speakers.extend([ss.get(cls.KEY_SPEAKER, cls.DEFAULT_SPEAKER) for ss in s])
            src_langs.extend([ss.get(cls.KEY_SRC_LANG, cls.DEFAULT_LANG) for ss in s])
            tgt_langs.extend([ss.get(cls.KEY_TGT_LANG, cls.DEFAULT_LANG) for ss in s])
        return SpeechWithUnitToTextDataset(
            split_name,
            is_train_split,
            data_cfg,
            audio_paths,
            n_frames,
            units, ### hyc
            src_texts,
            tgt_texts,
            speakers,
            src_langs,
            tgt_langs,
            ids,
            src_dict,
            tgt_dict,
            pre_tokenizer,
            bpe_tokenizer,
            src_bpe_tokenizer
        )

    @classmethod
    def _get_size_ratios(cls, ids: List[str], sizes: List[int], alpha: float = 1.0):
        """Size ratios for temperature-based sampling
        (https://arxiv.org/abs/1907.05019)"""
        _sizes = np.array(sizes)
        prob = _sizes / _sizes.sum()
        smoothed_prob = prob ** alpha
        smoothed_prob = smoothed_prob / smoothed_prob.sum()
        size_ratio = (smoothed_prob * _sizes.sum()) / _sizes

        o_str = str({_i: f"{prob[i]:.3f}" for i, _i in enumerate(ids)})
        logger.info(f"original sampling probability: {o_str}")
        p_str = str({_i: f"{smoothed_prob[i]:.3f}" for i, _i in enumerate(ids)})
        logger.info(f"balanced sampling probability: {p_str}")
        sr_str = str({_id: f"{size_ratio[i]:.3f}" for i, _id in enumerate(ids)})
        logger.info(f"balanced sampling size ratio: {sr_str}")
        return size_ratio.tolist()

    @classmethod
    def from_tsv(
        cls,
        root: str,
        data_cfg: SU2TDataConfig,
        splits: str,
        tgt_dict,
        pre_tokenizer,
        bpe_tokenizer,
        is_train_split: bool,
        epoch: int,
        seed: int,
        src_dict=None,
        src_bpe_tokenizer=None
    ) -> SpeechWithUnitToTextDataset:
        samples = []
        _splits = splits.split(",")
        for split in _splits:
            tsv_path = op.join(root, f"{split}.tsv")
            if not op.isfile(tsv_path):
                raise FileNotFoundError(f"Dataset(tsv) not found: {tsv_path}")
            # with open(tsv_path) as f:
            #     reader = csv.DictReader(
            #         f,
            #         delimiter="\t",
            #         quotechar=None,
            #         doublequote=False,
            #         lineterminator="\n",
            #         quoting=csv.QUOTE_NONE,
            #     )
            #     samples.append([dict(e) for e in reader])
            #     assert len(samples) > 0
            ### hyc
            def add_unit_to_samples(unit_path):
                if not op.isfile(unit_path):
                    raise FileNotFoundError(f"Dataset(unit) not found: {unit_path}")
                with open(tsv_path) as tsv_file:
                    with open(unit_path) as unit_file:
                        reader = csv.DictReader(
                            tsv_file,
                            delimiter="\t",
                            quotechar=None,
                            doublequote=False,
                            lineterminator="\n",
                            quoting=csv.QUOTE_NONE,
                        )
                        split_samples = []
                        for e, u in zip(reader, unit_file):
                            sample = dict(e)
                            sample[cls.KEY_UNIT] = u.strip()
                            split_samples.append(sample)
                        samples.append(split_samples)
                        assert len(samples) > 0
                      
                      
            unit_path = op.join(root, f"{split}.km")
            add_unit_to_samples(unit_path)
            # unit_path = op.join(root, f"{split}.km")
            # add_unit_to_samples(unit_path)
            # unit_path = op.join(root, f"{split}.km")
            # add_unit_to_samples(unit_path)
            # unit_path = op.join(root, f"{split}.km")
            # add_unit_to_samples(unit_path)
            # unit_path = op.join(root, f"{split}.km")
            # add_unit_to_samples(unit_path)
            ###
            

        datasets = [
            cls._from_list(
                name,
                is_train_split,
                [s],
                data_cfg,
                tgt_dict,
                pre_tokenizer,
                bpe_tokenizer,
                src_dict=src_dict,
                src_bpe_tokenizer=src_bpe_tokenizer
            )
            for name, s in zip(_splits, samples)
        ]
        # print(f"samples is : {samples}")
        # exit(0)
        if is_train_split and len(_splits) > 1 and data_cfg.sampling_alpha != 1.0:
            # temperature-based sampling
            size_ratios = cls._get_size_ratios(
                _splits, [len(s) for s in samples], alpha=data_cfg.sampling_alpha
            )
            datasets = [
                ResamplingDataset(
                    d, size_ratio=r, seed=seed, epoch=epoch, replace=(r >= 1.0)
                )
                for d, r in zip(datasets, size_ratios)
            ]
        return ConcatDataset(datasets)
