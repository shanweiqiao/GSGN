# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import torch.nn.functional as F

from fairseq import metrics, utils
from fairseq.criterions import register_criterion
from fairseq.data.data_utils import post_process
from fairseq.logging.meters import safe_round

from .label_smoothed_cross_entropy import LabelSmoothedCrossEntropyCriterion


@register_criterion("label_smoothed_cross_entropy_with_multi_ctc")
class LabelSmoothedCrossEntropyCriterionWithMultiCTC(
    LabelSmoothedCrossEntropyCriterion
):
    # 这里应该是把cfg传进来了，但是没有接收整个cfg，所以在这里加参数，直接加参数名，应该就会接收cfg中对应的参数
    def __init__(self, task, label_smoothing,
                 sentence_avg,
                 ctc_weight_fbank=0.0,
                 ctc_weight_unit=0.0,
                 use_mi_value=False,
                 encoder_arch=None,
                 after_ctc_loss=None,
                 ):
        super().__init__(task, sentence_avg, label_smoothing)

        self.report_accuracy = True
        self.ctc_weight_fbank = float(ctc_weight_fbank)
        self.ctc_weight_unit = float(ctc_weight_unit)
        self.blank_idx = task.source_dictionary.index(task.blank_symbol) if hasattr(task, 'blank_symbol') else 0
        self.pad_idx = task.source_dictionary.pad()
        self.eos_idx = task.source_dictionary.eos()
        self.ctc_loss = torch.nn.CTCLoss(blank=self.blank_idx, reduction="sum", zero_infinity=True)

        #######
        self.use_mi_value = False
        self.encoder_arch = encoder_arch
        self.after_ctc_loss = after_ctc_loss
        #######
        
    @staticmethod
    def add_args(parser):
        """Add criterion-specific arguments to the parser."""
        LabelSmoothedCrossEntropyCriterion.add_args(parser)
    
    def get_ctc_loss(self, model, ctc_logit, targets, input_lengths, target_lengths):
        lprobs = model.get_normalized_probs(
            [ctc_logit], log_probs=True
        ).contiguous()  # (T, B, C) from the encoder
        lprobs.batch_first = False

        loss = 0
        with torch.backends.cudnn.flags(enabled=False):
            loss = self.ctc_loss(
                lprobs,
                targets,
                input_lengths,
                target_lengths,
            )
        return loss, lprobs

    def forward(self, model, sample, mi_dict=None, my_training_kwargs=None, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        src_tokens, src_lengths, prev_output_tokens, unit, unit_lengths = sample["net_input"].values()

        ######
        encoder_out, fusion_param = model.encoder(
            src_tokens=src_tokens, src_lengths=src_lengths, unit=unit, unit_lengths=unit_lengths, my_training_kwargs=my_training_kwargs)
        if self.use_mi_value:
            mse_loss = torch.nn.MSELoss()
            mi_tensor = torch.zeros((unit.size(0)), dtype=torch.double, device=unit.device)
            for i in range(unit.size(0)):
                line_num = 0
                for j in range(unit.size(1)):
                    if unit[i, j] - 4 > 3:
                        line_num += 1
                        mi_tensor[i] += float(mi_dict[int(unit[i, j].item()) - 4])
                mi_tensor[i] = mi_tensor[i] / line_num

            beta_tensor = torch.ones((unit.size(0))).to(unit) * fusion_param["fusion_func_weight2"]

            mse_loss = mse_loss(beta_tensor, mi_tensor)

        # fusion_func_weight = fusion_param["fusion_func_weight"]
        # # attn_weight = fusion_param["attn_weight"]
        # audio_out_fbank = fusion_param["audio_out_fbank"]
        # audio_out_self_supervised = fusion_param["audio_out_self_supervised"]
        # print(f"audio_out_fbank.size() is : {audio_out_fbank.size()}")
        # print(f"audio_out_self_supervised.size() is : {audio_out_self_supervised.size()}")
        # js_score = self.js_divergence(audio_out_fbank, audio_out_self_supervised)
        ######

        # encoder_out = model.encoder(
        #     src_tokens=src_tokens, src_lengths=src_lengths, unit=unit, unit_lengths=unit_lengths)
        net_output = model.decoder(
            prev_output_tokens=prev_output_tokens, encoder_out=encoder_out
        )

        loss, nll_loss = self.compute_loss(model, net_output, sample, reduce=reduce)
        sample_size = (
            sample["target"].size(0) if self.sentence_avg else sample["ntokens"]
        )
        n_tokens = sample["ntokens"]
        n_sentences = sample["target"].size(0)
        logging_output = {
            "trans_loss": utils.item(loss.data) if reduce else loss.data,
            "nll_loss": utils.item(nll_loss.data) if reduce else nll_loss.data,
            "mse_loss": mse_loss if self.use_mi_value else 0,
            "ntokens": n_tokens,
            "nsentences": n_sentences,
            "sample_size": sample_size,
        }

        if self.report_accuracy:
            n_correct, total = self.compute_accuracy(model, net_output, sample)
            logging_output["n_correct"] = utils.item(n_correct.data)
            logging_output["total"] = utils.item(total.data)

        # 获取转录
        tokens = sample["transcript"]["tokens"]
        pad_mask = (tokens != self.pad_idx) & (tokens != self.eos_idx)
        transcripts = tokens.masked_select(pad_mask)
        transcript_lengths = pad_mask.sum(-1)

        if len(encoder_out['ctc_logit_fbank']) != 0:
            ctc_logit_fbank = encoder_out['ctc_logit_fbank'][0]
        else:
            ctc_logit_fbank = None
        if len(encoder_out['ctc_logit_unit']) != 0:
            ctc_logit_unit = encoder_out['ctc_logit_unit'][0]
        else:
            ctc_logit_unit = None
        # if len(encoder_out['ctc_logit_mid']) != 0:
        #     ctc_logit_mid = encoder_out['ctc_logit_mid'][0]
        # else:
        #     ctc_logit_mid = None
        # if len(encoder_out['ctc_logit_last']) != 0:
        #     ctc_logit_last = encoder_out['ctc_logit_last'][0]
        # else:
        #     ctc_logit_last = None
        if len(encoder_out['ctc_logit_final']) != 0:
            ctc_logit_final = encoder_out['ctc_logit_final'][0]
        else:
            ctc_logit_final = None
            

        ctc_loss_fbank, ctc_loss_unit = 0, 0
        # if self.ctc_weight_fbank > 0:
        #     non_padding_mask = ~encoder_out["encoder_padding_mask"][0]
        #     input_lengths_fbank = non_padding_mask.long().sum(-1)
        #     ctc_loss_fbank, _ = self.get_ctc_loss(model, ctc_logit_fbank, transcripts, input_lengths_fbank, transcript_lengths)
        #     logging_output["ctc_loss_fbank"] = utils.item(ctc_loss_fbank.data)

        # # if self.encoder_arch == "middel_fusion_clean" or "middel_fusion_clean_drop":
        # #     temp_value = self.ctc_weight_unit
        # #     self.ctc_weight_unit = 0
        # if self.ctc_weight_unit > 0:
        #     non_padding_mask_unit = ~encoder_out["encoder_padding_mask_unit"][0]
        #     input_lengths_unit = non_padding_mask_unit.long().sum(-1)
        #     ctc_loss_unit, _ = self.get_ctc_loss(model, ctc_logit_unit, transcripts, input_lengths_unit, transcript_lengths)
        #     logging_output["ctc_loss_unit"] = utils.item(ctc_loss_unit.data)

        use_final_logit = ["after_fusion", "after_two_ctc", "both"]
        if self.ctc_weight_fbank > 0:
            if self.after_ctc_loss == "before_fusion":
                non_padding_mask = ~encoder_out["encoder_padding_mask"][0]
                input_lengths_fbank = non_padding_mask.long().sum(-1)
                ctc_loss_fbank, _ = self.get_ctc_loss(model, ctc_logit_fbank, transcripts, input_lengths_fbank, transcript_lengths)
                logging_output["ctc_loss_fbank"] = utils.item(ctc_loss_fbank.data)
        if self.ctc_weight_unit > 0:
            if self.after_ctc_loss == "before_fusion":
                non_padding_mask_unit = ~encoder_out["encoder_padding_mask_unit"][0]
                input_lengths_unit = non_padding_mask_unit.long().sum(-1)
                ctc_loss_unit, _ = self.get_ctc_loss(model, ctc_logit_unit, transcripts, input_lengths_unit, transcript_lengths)
                logging_output["ctc_loss_unit"] = utils.item(ctc_loss_unit.data)
        if self.ctc_weight_fbank > 0:
            if self.after_ctc_loss in use_final_logit:
                non_padding_mask = ~encoder_out["encoder_padding_mask"][0]
                input_lengths_fbank = non_padding_mask.long().sum(-1)
                ctc_loss_final, _ = self.get_ctc_loss(model, ctc_logit_final, transcripts, input_lengths_fbank, transcript_lengths)
                logging_output["ctc_loss_final"] = utils.item(ctc_loss_final.data)

        if self.ctc_weight_fbank > 0 and self.ctc_weight_unit > 0:
            if self.after_ctc_loss == "before_fusion":
                loss = loss + self.ctc_weight_fbank * ctc_loss_fbank + self.ctc_weight_unit * ctc_loss_unit
            else:
                loss = loss + self.ctc_weight_fbank * ctc_loss_final
        else:
                loss = loss + self.ctc_weight_fbank * ctc_loss_fbank + self.ctc_weight_unit * ctc_loss_unit
            
        if self.use_mi_value:
            loss += mse_loss
        # if self.encoder_arch == "middel_fusion_clean" or "middel_fusion_clean_drop":
        #     self.ctc_weight_unit = temp_value

        logging_output["loss"] = utils.item(loss.data) if reduce else loss.data

        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = utils.item(sum(log.get("loss", 0) for log in logging_outputs))
        ctc_loss_fbank_sum = utils.item(sum(log.get("ctc_loss_fbank", 0) for log in logging_outputs))
        ctc_loss_unit_sum = utils.item(sum(log.get("ctc_loss_unit", 0) for log in logging_outputs))
        # ctc_loss_mid_sum = utils.item(sum(log.get("ctc_loss_mid", 0) for log in logging_outputs))
        # ctc_loss_last_sum = utils.item(sum(log.get("ctc_loss_last", 0) for log in logging_outputs))
        ctc_loss_final_sum = utils.item(sum(log.get("ctc_loss_final", 0) for log in logging_outputs))
        trans_loss_sum = utils.item(
            sum(log.get("trans_loss", 0) for log in logging_outputs)
        )
        nll_loss_sum = utils.item(
            sum(log.get("nll_loss", 0) for log in logging_outputs)
        )
        enc_loss_sum = utils.item(
            sum(log.get("encoder_loss", 0) for log in logging_outputs)
        )
        ntokens = utils.item(sum(log.get("ntokens", 0) for log in logging_outputs))
        sample_size = utils.item(
            sum(log.get("sample_size", 0) for log in logging_outputs)
        )

        metrics.log_scalar(
            "loss", loss_sum / sample_size / math.log(2), sample_size, round=3
        )
        metrics.log_scalar(
            "ctc_loss_fbank", ctc_loss_fbank_sum / sample_size / math.log(2), sample_size, round=3
        )
        metrics.log_scalar(
            "ctc_loss_unit", ctc_loss_unit_sum / sample_size / math.log(2), sample_size, round=3
        )
        # metrics.log_scalar(
        #     "ctc_loss_mid", ctc_loss_mid_sum / sample_size / math.log(2), sample_size, round=3
        # )
        # metrics.log_scalar(
        #     "ctc_loss_last", ctc_loss_last_sum / sample_size / math.log(2), sample_size, round=3
        # )
        metrics.log_scalar(
            "ctc_loss_final", ctc_loss_final_sum / sample_size / math.log(2), sample_size, round=3
        )
        if trans_loss_sum != loss_sum:
            metrics.log_scalar(
                "trans_loss", trans_loss_sum / ntokens / math.log(2), ntokens, round=3
            )
        metrics.log_scalar(
            "nll_loss", nll_loss_sum / ntokens / math.log(2), ntokens, round=3
        )
        metrics.log_derived(
            "ppl", lambda meters: utils.get_perplexity(meters["nll_loss"].avg)
        )
        if enc_loss_sum != 0:
            metrics.log_scalar("enc_loss", enc_loss_sum, sample_size, round=3)

        total = utils.item(sum(log.get("total", 0) for log in logging_outputs))
        if total > 0:
            metrics.log_scalar("total", total)
            n_correct = utils.item(
                sum(log.get("n_correct", 0) for log in logging_outputs)
            )
            metrics.log_scalar("n_correct", n_correct)
            metrics.log_derived(
                "accuracy",
                lambda meters: round(
                    meters["n_correct"].sum * 100.0 / meters["total"].sum, 3
                )
                if meters["total"].sum > 0
                else float("nan"),
            )

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True
