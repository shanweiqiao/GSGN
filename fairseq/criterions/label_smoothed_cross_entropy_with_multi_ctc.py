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

#######
import json
import random
#######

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
                 gating_grad_loss=None,
                 save_dir=None,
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
        self.use_mi_value = use_mi_value
        self.encoder_arch = encoder_arch
        self.after_ctc_loss = after_ctc_loss
        self.gating_grad_loss = gating_grad_loss
        self.now_epoch = 1
        
        self.distributed_rank = random.randint(1,1000)
        self.fbank_w_output_file = open(save_dir + "/fbank_weight_during_training.txt." + str(self.distributed_rank), "w", encoding="utf-8")
        self.unit_w_output_file = open(save_dir + "/unit_weight_during_training.txt." + str(self.distributed_rank), "w", encoding="utf-8")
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

    def forward(self, model, sample, mi_dict, my_training_kwargs=None, reduce=True):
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
        
        mse_loss_value = torch.zeros(1)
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

            mse_loss_value = mse_loss(beta_tensor, mi_tensor)

        final_gate_for_fbank = None
        final_gate_for_unit = None

        # if self.gating_grad_loss == 'fbank_direction':
        #     final_gate_for_unit = fusion_param["final_gate_for_unit"].to(torch.double)
            
        #     fbank_unit_cos = torch.nn.functional.cosine_similarity(src_tokens.view(-1).to(torch.double), unit.view(-1).to(torch.double), 0)
            
        #     if fbank_unit_cos < 0:
        #         mse_loss = torch.nn.MSELoss()
        #         fbank_unit_sin = - torch.sqrt(1 - torch.pow(fbank_unit_cos, 2))
        #         mse_loss_value = mse_loss(final_gate_for_unit, fbank_unit_sin)
        if my_training_kwargs is not None:
            self.now_epoch = my_training_kwargs["now_epoch"]
            
        if self.gating_grad_loss == 'fbank_direction':
            final_gate_for_unit = fusion_param["final_gate_for_unit"]
            audio_out_fbank = fusion_param["audio_out_fbank"]
            audio_out_unit = fusion_param["audio_out_unit"]
            
            fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.view(-1).to(torch.double), audio_out_unit.view(-1).to(torch.double), 0)
            
            mse_loss = torch.nn.MSELoss()
            if fbank_unit_cos.item() < 0:
                # fbank_unit_sin = - torch.sqrt(1 - torch.pow(fbank_unit_cos, 2))
                # fbank_unit_sin = torch.full_like(final_gate_for_unit, fbank_unit_sin.item(), requires_grad=False)
                # mse_loss_value = mse_loss(final_gate_for_unit, fbank_unit_sin)
                
                fbank_unit_target = audio_out_unit - fbank_unit_cos.to(audio_out_fbank.dtype) * audio_out_fbank
                mse_loss_value = mse_loss(final_gate_for_unit, fbank_unit_target)
            else:
                one_target = torch.full_like(final_gate_for_unit, 1, requires_grad=False)
                mse_loss_value = mse_loss(final_gate_for_unit, one_target)

        if self.gating_grad_loss == 'fbank_direction_new_fix_target_fix_with_orth':
            final_gate_for_fbank = fusion_param["final_gate_for_fbank"]
            audio_out_fbank = fusion_param["audio_out_fbank"]
            audio_out_unit = fusion_param["audio_out_unit"]

            # fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.view(-1).to(torch.double), audio_out_unit.view(-1).to(torch.double), 0)
            fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.to(torch.double), audio_out_unit.to(torch.double), dim=-1)
            fbank_unit_cos = fbank_unit_cos.unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            fbank_norm = torch.norm(audio_out_fbank, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            unit_norm = torch.norm(audio_out_unit, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            
            mse_loss = torch.nn.MSELoss()
            one_target = torch.full_like(final_gate_for_fbank, 1, requires_grad=False)
            pos_fbank_unit_cos_mask = fbank_unit_cos >= 0
            neg_fbank_unit_cos_mask = ~pos_fbank_unit_cos_mask

            fbank_fbank_target_pos = one_target
            fbank_fbank_target_neg = one_target - fbank_unit_cos.to(audio_out_fbank.dtype) * unit_norm / fbank_norm

            mse_loss_value_pos = mse_loss(final_gate_for_fbank[pos_fbank_unit_cos_mask], fbank_fbank_target_pos[pos_fbank_unit_cos_mask])
            mse_loss_value_neg = mse_loss(final_gate_for_fbank[neg_fbank_unit_cos_mask], fbank_fbank_target_neg[neg_fbank_unit_cos_mask])
            mse_loss_value = mse_loss_value_pos + mse_loss_value_neg
            
            final_gate_for_fbank_view = final_gate_for_fbank.view(-1, final_gate_for_fbank.size(-1))
            unit_gate_imit = torch.full_like(final_gate_for_fbank_view, 1, requires_grad=False)
            dot_products = torch.sum(final_gate_for_fbank_view * unit_gate_imit.clone().detach(), dim=1)
            dot_products_target = torch.full_like(dot_products, 0, requires_grad=False)
            
            l1_loss = torch.nn.SmoothL1Loss()
            l1_loss_value_gate = l1_loss(dot_products, dot_products_target)
            # print(f"mse_loss_value is : {mse_loss_value}")
            mse_loss_value.add_(l1_loss_value_gate / final_gate_for_fbank.size(-1))
            # mse_loss_value.add_(l1_loss_value_gate)
            # print(f"mse_loss_value after is : {mse_loss_value}")

        if self.gating_grad_loss == 'fbank_direction_new_fix_target_fix_with_tensororth':
            final_gate_for_fbank = fusion_param["final_gate_for_fbank"]
            audio_out_fbank = fusion_param["audio_out_fbank"]
            audio_out_unit = fusion_param["audio_out_unit"]

            # fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.view(-1).to(torch.double), audio_out_unit.view(-1).to(torch.double), 0)
            fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.to(torch.double), audio_out_unit.to(torch.double), dim=-1)
            fbank_unit_cos = fbank_unit_cos.unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            fbank_norm = torch.norm(audio_out_fbank, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            unit_norm = torch.norm(audio_out_unit, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            
            mse_loss = torch.nn.MSELoss()
            one_target = torch.full_like(final_gate_for_fbank, 1, requires_grad=False)
            pos_fbank_unit_cos_mask = fbank_unit_cos >= 0
            neg_fbank_unit_cos_mask = ~pos_fbank_unit_cos_mask

            fbank_fbank_target_pos = one_target
            fbank_fbank_target_neg = one_target - fbank_unit_cos.to(audio_out_fbank.dtype) * unit_norm / fbank_norm

            mse_loss_value_pos = mse_loss(final_gate_for_fbank[pos_fbank_unit_cos_mask], fbank_fbank_target_pos[pos_fbank_unit_cos_mask])
            mse_loss_value_neg = mse_loss(final_gate_for_fbank[neg_fbank_unit_cos_mask], fbank_fbank_target_neg[neg_fbank_unit_cos_mask])
            mse_loss_value = mse_loss_value_pos + mse_loss_value_neg
            
            final_gate_for_fbank_view = final_gate_for_fbank.view(-1, final_gate_for_fbank.size(-1))
            unit_gate_imit = torch.full_like(final_gate_for_fbank_view, 1, requires_grad=False)
            unit_gate_imit = unit_gate_imit.clone().detach()
            orth_value = torch.matmul(final_gate_for_fbank_view, unit_gate_imit.t())
            orth_value_reverse = torch.matmul(final_gate_for_fbank_view.t(), unit_gate_imit)
            orth_value_target = torch.eye(orth_value.size(0), orth_value.size(1)).to(orth_value.dtype).to(orth_value.device)
            orth_value_reverse_target = torch.eye(orth_value_reverse.size(0), orth_value_reverse.size(1)).to(orth_value_reverse.dtype).to(orth_value_reverse.device)

            l1_loss = torch.nn.SmoothL1Loss()
            l1_loss_value_gate = l1_loss(orth_value.view(-1), orth_value_target.view(-1))
            l1_loss_value_gate_reverse = l1_loss(orth_value_reverse.view(-1), orth_value_reverse_target.view(-1))
            final_orth_loss = l1_loss_value_gate + l1_loss_value_gate_reverse
            # print(f"mse_loss_value is : {mse_loss_value}")
            mse_loss_value.add_(final_orth_loss / final_gate_for_fbank.size(-1))
            # mse_loss_value.add_(l1_loss_value_gate)
            # print(f"mse_loss_value after is : {mse_loss_value}")

        if self.gating_grad_loss == 'fbank_direction_new_fix':
            final_gate_for_fbank = fusion_param["final_gate_for_fbank"]
            audio_out_fbank = fusion_param["audio_out_fbank"]
            audio_out_unit = fusion_param["audio_out_unit"]

            fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.view(-1).to(torch.double), audio_out_unit.view(-1).to(torch.double), 0)
            fbank_norm = torch.norm(audio_out_fbank)
            unit_norm = torch.norm(audio_out_unit)
            
            mse_loss = torch.nn.MSELoss()
            if fbank_unit_cos.item() < 0:
                fbank_fbank_target_num = 1 - fbank_unit_cos.to(audio_out_fbank.dtype) * unit_norm / fbank_norm
                fbank_fbank_target = torch.full_like(final_gate_for_fbank, fbank_fbank_target_num.item(), requires_grad=False)
                mse_loss_value = mse_loss(final_gate_for_fbank, fbank_fbank_target)
            else:
                one_target = torch.full_like(final_gate_for_fbank, 1, requires_grad=False)
                mse_loss_value = mse_loss(final_gate_for_fbank, one_target)
                
        if self.gating_grad_loss == 'fbank_direction_new_fix_target_fix':
            final_gate_for_fbank = fusion_param["final_gate_for_fbank"]
            audio_out_fbank = fusion_param["audio_out_fbank"]
            audio_out_unit = fusion_param["audio_out_unit"]

            # fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.view(-1).to(torch.double), audio_out_unit.view(-1).to(torch.double), 0)
            fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.to(torch.double), audio_out_unit.to(torch.double), dim=-1)
            fbank_unit_cos = fbank_unit_cos.unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            fbank_norm = torch.norm(audio_out_fbank, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            unit_norm = torch.norm(audio_out_unit, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            
            mse_loss = torch.nn.MSELoss()
            one_target = torch.full_like(final_gate_for_fbank, 1, requires_grad=False)
            pos_fbank_unit_cos_mask = fbank_unit_cos >= 0
            neg_fbank_unit_cos_mask = ~pos_fbank_unit_cos_mask

            fbank_fbank_target_pos = one_target
            fbank_fbank_target_neg = one_target - fbank_unit_cos.to(audio_out_fbank.dtype) * unit_norm / fbank_norm

            mse_loss_value_pos = mse_loss(final_gate_for_fbank[pos_fbank_unit_cos_mask], fbank_fbank_target_pos[pos_fbank_unit_cos_mask])
            mse_loss_value_neg = mse_loss(final_gate_for_fbank[neg_fbank_unit_cos_mask], fbank_fbank_target_neg[neg_fbank_unit_cos_mask])
            mse_loss_value = mse_loss_value_pos + mse_loss_value_neg

        if self.gating_grad_loss == 'fbank_direction_new_fix_orth':
            final_gate_for_fbank = fusion_param["final_gate_for_fbank"]
            audio_out_fbank = fusion_param["audio_out_fbank"]
            audio_out_unit = fusion_param["audio_out_unit"]
            
            fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.view(-1).to(torch.double), audio_out_unit.view(-1).to(torch.double), 0)
            fbank_norm = torch.norm(audio_out_fbank)
            unit_norm = torch.norm(audio_out_unit)
            
            mse_loss = torch.nn.MSELoss()
            if fbank_unit_cos.item() < 0:
                fbank_fbank_target_num = 1 - fbank_unit_cos.to(audio_out_fbank.dtype) * unit_norm / fbank_norm
                fbank_fbank_target_num = fbank_fbank_target_num.item()
            else:
                fbank_fbank_target_num = 1
            fbank_fbank_target = torch.full_like(final_gate_for_fbank, fbank_fbank_target_num, requires_grad=False)
            mse_loss_value = mse_loss(final_gate_for_fbank, fbank_fbank_target)

            unit_gate_imit = torch.full_like(final_gate_for_fbank.view(-1, final_gate_for_fbank.size(-1)), 1, requires_grad=False)
            orth_condition = torch.mm(final_gate_for_fbank.view(-1, final_gate_for_fbank.size(-1)), unit_gate_imit.t())  # g1^T * g2
            orth_condition = torch.mean(orth_condition, dim=-1)
            orth_target = torch.full_like(orth_condition, 0, requires_grad=False)
            
            l1_loss = torch.nn.SmoothL1Loss()
            l1_loss_value_gate = l1_loss(orth_condition, orth_target)
            mse_loss_value.add_(l1_loss_value_gate * abs(mse_loss_value).item() / abs(l1_loss_value_gate).item())

        if self.gating_grad_loss == 'unit_linear_to_fbank_direction_fix':
            self.drop_epoch1 = 25
            final_gate_for_fbank = fusion_param["final_gate_for_fbank"]
            final_gate_for_unit = fusion_param["final_gate_for_unit"]
            audio_out_fbank = fusion_param["audio_out_fbank"]
            audio_out_unit = fusion_param["audio_out_unit"]
            
            fbank_unit_cos = torch.nn.functional.cosine_similarity(audio_out_fbank.to(torch.double), audio_out_unit.to(torch.double), dim=-1)
            fbank_unit_cos = fbank_unit_cos.unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            fbank_norm = torch.norm(audio_out_fbank, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            unit_norm = torch.norm(audio_out_unit, dim=-1).unsqueeze(-1).repeat(1, 1, audio_out_fbank.size(-1))
            
            k_main_fbank = - fbank_unit_cos.to(audio_out_fbank.dtype) * unit_norm / (fbank_norm * self.drop_epoch1)
            b_main_fbank = torch.full_like(fbank_unit_cos, 1, requires_grad=False)
            k_main_unit = fbank_unit_cos.to(audio_out_fbank.dtype) * fbank_norm / unit_norm
            b_main_unit = 1 - fbank_unit_cos.to(audio_out_fbank.dtype) * fbank_norm / unit_norm
            
            mse_loss = torch.nn.MSELoss()
            one_target = torch.full_like(final_gate_for_fbank, 1, requires_grad=False)
            pos_fbank_unit_cos_mask = fbank_unit_cos >= 0
            neg_fbank_unit_cos_mask = ~pos_fbank_unit_cos_mask

            target_pos = one_target
            fbank_target_neg = self.now_epoch * k_main_fbank + b_main_fbank
            unit_target_neg = self.now_epoch * k_main_unit + b_main_unit

            mse_loss_value_pos_fbank = mse_loss(final_gate_for_fbank[pos_fbank_unit_cos_mask], target_pos[pos_fbank_unit_cos_mask])
            mse_loss_value_pos_unit = mse_loss(final_gate_for_unit[pos_fbank_unit_cos_mask], target_pos[pos_fbank_unit_cos_mask])
            mse_loss_value_neg_fbank = mse_loss(final_gate_for_fbank[neg_fbank_unit_cos_mask], fbank_target_neg[neg_fbank_unit_cos_mask])
            mse_loss_value_neg_unit = mse_loss(final_gate_for_unit[neg_fbank_unit_cos_mask], unit_target_neg[neg_fbank_unit_cos_mask])
            
            mse_loss_value = mse_loss_value_pos_fbank + mse_loss_value_neg_fbank + mse_loss_value_pos_unit + mse_loss_value_neg_unit

        if final_gate_for_fbank is not None:
            # self.fbank_w_output_file.write(str(torch.mean(final_gate_for_fbank).item()) + "\n")
            final_gate_for_fbank_mean = torch.mean(final_gate_for_fbank, dim=-1)
            self.fbank_w_output_file.write(json.dumps(final_gate_for_fbank_mean.tolist()) + "\n")
            self.fbank_w_output_file.flush()
        if final_gate_for_unit is not None:
            # self.unit_w_output_file.write(str(torch.mean(final_gate_for_unit).item()) + "\n")
            final_gate_for_unit_mean = torch.mean(final_gate_for_unit, dim=-1)
            self.unit_w_output_file.write(json.dumps(final_gate_for_unit_mean.tolist()) + "\n")
            self.unit_w_output_file.flush()

        if "mycp_return" in fusion_param.keys():
            mycp_return = fusion_param["mycp_return"]
        else:
            mycp_return = None
        ce_loss_value = torch.zeros(1)
        if mycp_return is not None:
            
            softmax_output = mycp_return["softmax_output"]
            rand_target = mycp_return["rand_target"]
            
            if rand_target is not None:
            
                ce_loss = torch.nn.CrossEntropyLoss()
                ce_loss_value = ce_loss(softmax_output.view(-1, softmax_output.size(-1)), rand_target.view(-1).long())
            else:
                
                mse_loss = torch.nn.MSELoss()
                _, max_indices = torch.max(softmax_output, dim=-1)
                # mse_loss_value = torch.mean(max_indices.sum() - torch.tensor(max_indices.numel() / 2)) ** 2
                mse_loss_value = mse_loss(max_indices.sum(), torch.tensor(max_indices.numel() / 2).to(max_indices.device)) * 0.2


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
            "mse_loss_value": mse_loss_value,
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
            
        mse_loss_value = mse_loss_value.to(loss.dtype)
        loss += mse_loss_value.item()
        ce_loss_value = ce_loss_value.to(loss.dtype)
        loss += ce_loss_value.item()
        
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
