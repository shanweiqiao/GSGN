import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from fairseq.data.data_utils import lengths_to_padding_mask
from fairseq import checkpoint_utils, utils
from fairseq.models.speech_to_text.utils import save_to_dict
from fairseq.models.transformer import Embedding
from fairseq.models import FairseqEncoder, register_model, register_model_architecture
from fairseq.models.speech_to_text import S2TTransformerModel, S2TTransformerEncoder
from fairseq.modules import FairseqDropout, LayerNorm, PositionalEmbedding, TransformerEncoderLayer
from fairseq.modules.speech_to_text import Conv1dSubsampling

from fairseq.models.hubert import HubertModel
from fairseq.tasks.hubert_pretraining import (
    HubertPretrainingConfig,
    HubertPretrainingTask,
)
logger = logging.getLogger(__name__)

@register_model("s2t_multi_feature")
class S2TMultiFeatureModel(S2TTransformerModel):
    def __init__(self, encoder, decoder):
        super().__init__(encoder, decoder)

    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        S2TTransformerModel.add_args(parser)
        S2TMultiFeatureModel.add_specific_args(parser)

    @staticmethod
    def add_specific_args(parser):
        # MultiFeature setting
        parser.add_argument(
            "--textual-encoder-no-scale-embedding",
            action="store_true",
            help="if True, dont scale textual encoder embeddings",
        )
        parser.add_argument(
            "--textual-encoder-embed-norm",
            action="store_true",
            help="if True, dont scale embeddings in textual encoder",
        )
        parser.add_argument(
            "--use-audio-encoder-fbank",
            action="store_true",
            help="if True, use the fbank encoder",
        )
        parser.add_argument(
            "--use-audio-encoder-self-supervised",
            action="store_true",
            help="if True, use the self supervised encoder",
        )
        parser.add_argument(
            "--freeze-audio-encoder-fbank",
            action="store_true",
            help="if True, dont update the fbank encoder",
        )
        parser.add_argument(
            "--freeze-audio-encoder-self-supervised",
            action="store_true",
            help="if True, dont update the self supervised encoder",
        )
        parser.add_argument(
            "--text-encoder-layers",
            default=6,
            type=int,
            help="layers of the text encoder",
        )
        parser.add_argument(
            "--text-attention-type",
            default="selfattn",
            type=str,
            help="attention type of the textual encoder",
        )
        parser.add_argument(
            "--audio-encoder-fbank",
            default="transformer",
            type=str,
            help="the architecture of the acoustic encoder",
        )
        parser.add_argument(
            "--load-pretrained-audio-encoder-fbank-from",
            type=str,
            metavar="STR",
            help="model to take acoustic encoder weights from (for initialization)",
        )
        parser.add_argument(
            "--load-pretrained-audio-encoder-self-supervised-from",
            type=str,
            metavar="STR",
            help="model to take self-supervised encoder weights from (for initialization)",
        )
        parser.add_argument(
            "--load-pretrained-text-encoder-from",
            type=str,
            metavar="STR",
            help="model to take text encoder weights from (for initialization)",
        )

        #########
        parser.add_argument(
            "--dim-alignment",
            default=1,
            type=int,
            help="wheather to alignment two feature embeding dim",
        )
        parser.add_argument(
            "--len-alignment",
            default="None",
            type=str,
            choices=[
                "attn",
                "padding_neighbor",
                "padding_special",
                "None"
            ],
            help="whether to alignment two feature len",
        )
        parser.add_argument(
            "--fusion-func",
            default="same_emb_cat",
            type=str,
            choices=[
                "weighted_linear",
                "weighted_sum",
                "diff_emb_cat",
                "same_emb_cat",
                "same_emb_sum",
                "two_linear_sum_with_act",
                "same_emb_mul",
                "linear_sum_gating",
                "twice_attn_sum",
            ],
            help="function to fusion two feature",
        )
        parser.add_argument(
            "--pass-param",
            default=0,
            type=int,
            help="whether to pass fusion param to loss function",
        )
        parser.add_argument(
            "--hubert-down-sampling",
            default=1,
            type=int,
            help="whether to do down sampling for feature output from hubert",
        )
        #########

    @classmethod
    def build_encoder(cls, args, task=None, decoder_embed_tokens=None):
        encoder = S2TMultiFeatureEncoder(args, task, decoder_embed_tokens)

        if getattr(args, "load_pretrained_encoder_from", None):
            logger.info(
                f"loaded pretrained acoustic encoder from: "
                f"{args.load_pretrained_encoder_from}"
            )
            encoder = checkpoint_utils.load_pretrained_component_from_model(
                component=encoder,
                checkpoint=args.load_pretrained_encoder_from,
                strict=False
            )
        if hasattr(encoder, "audio_encoder_fbank"):
            if getattr(args, "load_pretrained_audio_encoder_fbank_from", None):
                logger.info(
                    f"loaded pretrained audio encoder(fbank features) from: "
                    f"{args.load_pretrained_audio_encoder_fbank_from}"
                )
                encoder.audio_encoder_fbank = checkpoint_utils.load_pretrained_component_from_model(
                    component=encoder.audio_encoder_fbank,
                    checkpoint=args.load_pretrained_audio_encoder_fbank_from,
                    strict=False
                )
        
        if getattr(args, "load_pretrained_text_encoder_from", None):
            logger.info(
                f"loaded pretrained text encoder from: "
                f"{args.load_pretrained_text_encoder_from}"
            )
            encoder.textual_encoder = checkpoint_utils.load_pretrained_component_from_model(
                component=encoder.textual_encoder,
                checkpoint=args.load_pretrained_text_encoder_from,
                strict=False
            )

        return encoder

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""

        # make sure all arguments are present in older models
        base_architecture(args)

        def build_embedding(dictionary, embed_dim):
            num_embeddings = len(dictionary)
            padding_idx = dictionary.pad()
            return Embedding(num_embeddings, embed_dim, padding_idx)

        decoder_embed_tokens = build_embedding(
            task.target_dictionary, args.decoder_embed_dim
        )
        encoder = cls.build_encoder(args, task, decoder_embed_tokens)
        if getattr(args, "encoder_freeze_module", None):
            utils.freeze_parameters(encoder, args.encoder_freeze_module)
            logging.info("freeze the encoder module: {}".format(args.encoder_freeze_module))

        decoder = cls.build_decoder(args, task, decoder_embed_tokens)
        if getattr(args, "decoder_freeze_module", None):
            utils.freeze_parameters(decoder, args.decoder_freeze_module)
            logging.info("freeze the decoder module: {}".format(args.decoder_freeze_module))

        return cls(encoder, decoder)

    def forward(self, src_tokens, src_lengths, prev_output_tokens, mel_feature, mel_feature_lengths, **kwargs):
        """
        The forward method inherited from the base class has a **kwargs
        argument in its input, which is not supported in torchscript. This
        method overwrites the forward method definition without **kwargs.
        """
        # encoder_out = self.encoder(
        #     src_tokens=src_tokens, src_lengths=src_lengths, mel_feature=mel_feature, mel_feature_lengths=mel_feature_lengths, **kwargs)
        # decoder_out = self.decoder(
        #     prev_output_tokens=prev_output_tokens, encoder_out=encoder_out, **kwargs
        # )
        # return decoder_out

        #########
        encoder_out, fusion_param = self.encoder(
            src_tokens=src_tokens, src_lengths=src_lengths, mel_feature=mel_feature, mel_feature_lengths=mel_feature_lengths, **kwargs)
        decoder_out = self.decoder(
            prev_output_tokens=prev_output_tokens, encoder_out=encoder_out, **kwargs
        )
        return decoder_out, fusion_param
        #########


class TextualEncoder(FairseqEncoder):
    def __init__(self, args, dictionary, embed_tokens=None):

        super().__init__(None)

        self.register_buffer("version", torch.Tensor([3]))  # for consistent
        embed_dim = args.encoder_embed_dim
        layer_num = args.text_encoder_layers
        self.layer_num = layer_num
        self.embed_tokens = embed_tokens

        self.embed_scale = math.sqrt(embed_dim)
        if args.textual_encoder_no_scale_embedding:
            self.embed_scale = 1.0
        self.padding_idx = dictionary.pad_index

        self.encoder_embed_norm = getattr(args, "textual_encoder_embed_norm", False)
        if self.encoder_embed_norm:
            self.embed_ln = LayerNorm(embed_dim)

        self.dropout_module = FairseqDropout(
            p=args.dropout, module_name=self.__class__.__name__
        )

        self.embed_positions = PositionalEmbedding(
            args.max_source_positions, args.encoder_embed_dim, self.padding_idx
        )

        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(args) for _ in range(layer_num)]
        )
        if args.encoder_normalize_before:
            self.layer_norm = LayerNorm(args.encoder_embed_dim)
        else:
            self.layer_norm = None

    def forward(self, x, encoder_padding_mask=None, **kwargs):
        if self.encoder_embed_norm:
            x = self.embed_ln(x)
        x = self.embed_scale * x
        positions = self.embed_positions(encoder_padding_mask).transpose(0, 1)
        x = positions + x
        x = self.dropout_module(x)
        for layer in self.layers:
            x = layer(x, encoder_padding_mask, pos_emb=positions)
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        return x

    def reorder_encoder_out(self, encoder_out, new_order):
        pass


# class FeatureFusion(nn.Module):
#     def __init__(self, d1, d2, fusion_method='attention'):
#         super(FeatureFusion, self).__init__()
#         self.fusion_method = fusion_method

#     def forward(self, audio_out_fbank, audio_out_self_supervised, encoder_padding_mask_fbank, encoder_padding_mask_self_supervised):
#         ### audio_out_fbank: [T1 x B x d1], encoder_padding_mask_fbank: [B x T1]
#         ### audio_out_self_supervised: [T2 x B x d2], encoder_padding_mask_self_supervised: [B x T2]
        
#         # Ensure the tensors are in the same type as the linear layers' parameters
        
#         ### fusion_out: [T1 x B x d1], fusion_padding_mask: [B x T1]
#         return fusion_out, fusion_padding_mask

class FeatureFusion(nn.Module):
    def __init__(self, d1, d2, fusion_method='attention', num_heads=1,
        ########
        all_args=None,
        ########
    ):
        super(FeatureFusion, self).__init__()
        self.fusion_method = fusion_method
        self.d1 = d1
        self.d2 = d2

        # if fusion_method == 'attention':
        #     # Assuming d1 == d2, or add a linear layer to project d2 to d1
        #     self.attention = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)
        #     self.projection = nn.Linear(d2, d1) if d1 != d2 else nn.Identity()

        #########
        self.dim_alignment = all_args.dim_alignment
        self.len_alignment = all_args.len_alignment
        if self.len_alignment == "None":
            self.len_alignment = None
        self.fusion_func = all_args.fusion_func
        self.pass_param = all_args.pass_param

        if self.dim_alignment:
            self.projection = nn.Linear(d2, d1) if d1 != d2 else nn.Identity()

        if self.len_alignment == "attn":
            self.attention = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)
        elif self.len_alignment == "padding_neighbor":
            self.padding_tensor = None
        elif self.len_alignment == "padding_special":
            self.padding_tensor = None

        if self.fusion_func == 'weighted_linear':
            self.weight_func = nn.Linear(2, 1)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=2 ** -0.5)
        if self.fusion_func == 'weighted_sum':
            self.alpha = nn.parameter.Parameter(torch.tensor(0.5), requires_grad=True)
        if self.fusion_func == 'diff_emb_cat':
            dim_in = d1 + d2
            self.weight_func = nn.Linear(dim_in, d1)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=dim_in ** -0.5)
        if self.fusion_func == 'same_emb_cat':
            dim_in = d1 * 2
            self.weight_func = nn.Linear(dim_in, d1)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=dim_in ** -0.5)
        if self.fusion_func == 'same_emb_sum':
            self.weight_func = nn.Linear(d1, d1)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'two_linear_sum_with_act':
            self.fbank_linear_func = nn.Linear(d1, d1)
            self.hubert_linear_func = nn.Linear(d1, d1)
            self.act_func = nn.ReLU()
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'same_emb_mul':
            self.weight_func = nn.Linear(d1, d1)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'linear_sum_gating':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.sigmoid_func = nn.Sigmoid()
            self.bias_matrix = nn.parameter.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'twice_attn_sum':
            self.forward_attn = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)
            self.backward_attn = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)

            self.attention = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)

        # if fusion_method == 'weighted_sum_linear':
        #     self.weight_func = nn.Linear(2, 1)
        # if fusion_method == 'linear':
        #     self.weight_func = nn.Linear(d1 + d2, d1)
        # if fusion_method == 'directly_sum':
        #     self.weight_func = nn.Linear(d1, d1)
        # if fusion_method == 'js_divergence':
        #     # pad feature with L/2 to L and cat two feature to one tensor, project d1 * 2 to d1
        #     self.weight_func = nn.Linear(d1 * 2, d1)
        # if fusion_method == 'cos_similarity':
        #     self.weight_func = nn.Linear(2, 1)
        # if fusion_method == 'mi_info':
        #     # pad feature with L/2 to L and cat two feature to one tensor, project d1 * 2 to d1
        #     self.weight_func = nn.Linear(d1 * 2, d1)
        # if fusion_method == 'multi_head_attention':
        #     # pad feature with L/2 to L and cat two feature to one tensor, project d1 * 2 to d1
        #     self.weight_func = nn.Linear(d1 * 2, d1)
        # if fusion_method == 'task_gating':
        #     # pad feature with L/2 to L and cat two feature to one tensor, project d1 * 2 to d1
        #     self.weight_func = nn.Linear(d1 * 2, d1)
        #########

    def forward(self, audio_out_fbank, audio_out_self_supervised, encoder_padding_mask_fbank, encoder_padding_mask_self_supervised):
        # audio_out_fbank: [T1 x B x d1], encoder_padding_mask_fbank: [B x T1]
        # audio_out_self_supervised: [T2 x B x d2], encoder_padding_mask_self_supervised: [B x T2]

        # # Project the dimensions of audio_out_self_supervised to d1 if necessary
        # audio_out_self_supervised = self.projection(audio_out_self_supervised)

        # Project the dimensions of audio_out_self_supervised to d1 if necessary
        if self.dim_alignment:
            audio_out_self_supervised = self.projection(audio_out_self_supervised)

        # Convert encoder padding masks to attention masks
        # True values are ignored by nn.MultiheadAttention
        attn_mask_fbank = encoder_padding_mask_fbank.transpose(0, 1).unsqueeze(1)
        attn_mask_self_supervised = encoder_padding_mask_self_supervised.transpose(0, 1).unsqueeze(1)

        # print(f"encoder_padding_mask_fbank is : {encoder_padding_mask_fbank}")
        # print(f"encoder_padding_mask_fbank is : {encoder_padding_mask_fbank.size()}")
        # print(f"attn_mask_fbank is : {attn_mask_fbank.size()}")
        # print(f"encoder_padding_mask_self_supervised is : {encoder_padding_mask_self_supervised.size()}")
        # print(f"attn_mask_self_supervised is : {attn_mask_self_supervised.size()}")
        # print(f"audio_out_fbank is  {audio_out_fbank.size()}")
        # print(f"audio_out_self_supervised is  {audio_out_self_supervised.size()}")
        # exit(0)

        fusion_param = {}

        # # Apply attention
        # if self.fusion_method == 'attention':
        #     # Query from fbank, Key and Value from self-supervised
        #     fusion_out, _ = self.attention(
        #         query=audio_out_fbank, key=audio_out_self_supervised, value=audio_out_self_supervised, key_padding_mask=encoder_padding_mask_self_supervised
        #         )
        # else:
        #     raise ValueError("Unsupported fusion method")

        # Apply attention
        if self.len_alignment == "attn":
            audio_out_self_supervised, attn_weight = self.attention(
                query=audio_out_fbank, key=audio_out_self_supervised, value=audio_out_self_supervised, key_padding_mask=encoder_padding_mask_self_supervised
                )
            # audio_out_fbank, attn_weight = self.attention(
            #     query=audio_out_self_supervised, key=audio_out_fbank, value=audio_out_fbank, key_padding_mask=encoder_padding_mask_self_supervised
            #     )
            if self.pass_param:
                fusion_param["attn_weight"] = attn_weight
            else:
                fusion_param["attn_weight"] = None
        elif self.len_alignment == "padding_neighbor":
            audio_out_fbank = self.padding_for_two_feature_similar_len(audio_out_fbank, audio_out_self_supervised, "padding_neighbor")
        elif self.len_alignment == "padding_special":
            audio_out_fbank = self.padding_for_two_feature_similar_len(audio_out_fbank, audio_out_self_supervised, "padding_special")
        else:
            fusion_param["attn_weight"] = None

        #########
        if self.pass_param:
            fusion_param["audio_out_fbank"] = audio_out_fbank
            fusion_param["audio_out_self_supervised"] = audio_out_self_supervised
        else:
            fusion_param["audio_out_fbank"] = None
            fusion_param["audio_out_self_supervised"] = None

        do_fusion = True
        if self.dim_alignment and self.len_alignment:
            assert audio_out_fbank.size() == audio_out_self_supervised.size()
            if self.fusion_func == 'weighted_linear':
                audio_out_fbank = torch.unsqueeze(audio_out_fbank, dim=0)
                audio_out_self_supervised = torch.unsqueeze(audio_out_self_supervised, dim=0)
                all_feature_tensor = torch.cat((audio_out_fbank, audio_out_self_supervised), dim=0)
                fusion_out = torch.squeeze(self.weight_func(all_feature_tensor), dim=0)
            elif self.fusion_func == 'weighted_sum':
                fusion_out = self.alpha * audio_out_fbank + (1 - self.alpha) * audio_out_self_supervised
            elif self.fusion_func == 'same_emb_cat':
                all_feature_tensor = torch.cat((audio_out_fbank, audio_out_self_supervised), dim=-1)
                fusion_out = self.weight_func(all_feature_tensor)
            elif self.fusion_func == 'same_emb_sum':
                all_feature_tensor = audio_out_fbank + audio_out_self_supervised
                fusion_out = self.weight_func(all_feature_tensor)
            elif self.fusion_func == 'same_emb_mul':
                all_feature_tensor = audio_out_fbank * audio_out_self_supervised
                fusion_out = self.weight_func(all_feature_tensor)
            elif self.fusion_func == 'two_linear_sum_with_act':
                audio_out_fbank_proj = self.fbank_linear_func(audio_out_fbank)
                audio_out_self_supervised_proj = self.hubert_linear_func(audio_out_self_supervised)
                fusion_out = self.act_func(audio_out_fbank_proj + audio_out_self_supervised_proj)
            elif self.fusion_func == 'linear_sum_gating':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_self_supervised)
                final_gate = self.sigmoid_func(fbank_gate + hubert_gate + self.bias_matrix)
                fusion_out = final_gate * audio_out_fbank + (1 - final_gate) * audio_out_self_supervised
            else:
                do_fusion = False
        else:
            if self.fusion_func == 'diff_emb_cat':
                all_feature_tensor = torch.cat((audio_out_fbank, audio_out_self_supervised), dim=-1)
                fusion_out = self.weight_func(all_feature_tensor)
            elif self.fusion_func == 'twice_attn_sum':
                audio_out_self_supervised_attn, _ = self.forward_attn(
                    query=audio_out_fbank, key=audio_out_self_supervised, value=audio_out_self_supervised, key_padding_mask=encoder_padding_mask_self_supervised
                    )
                audio_out_fbank_attn, _ = self.backward_attn(
                    query=audio_out_self_supervised, key=audio_out_fbank, value=audio_out_fbank, key_padding_mask=encoder_padding_mask_fbank
                    )

                audio_out_self_supervised_attn, audio_out_fbank_attn = self.padding_for_feature(audio_out_self_supervised_attn, audio_out_fbank_attn, "padding_neighbor")

                fusion_out = audio_out_fbank_attn + audio_out_self_supervised_attn
            else:
                do_fusion = False

        if not do_fusion:
            raise ValueError("diff_emb_cat need dim_alignment == False and other fusion_func need set dim_alignment and len_alignment is True!")
            fusion_param["fusion_func_weight"] = None
        else:
            if self.pass_param:
                if self.fusion_func == 'weighted_sum':
                    fusion_param["fusion_func_weight"] = self.alpha
                elif self.fusion_func == 'two_linear_sum_with_act':
                    fusion_param["fusion_func_weight"] = [self.fbank_linear_func.weight, self.hubert_linear_func.weight]
                elif self.fusion_func != 'twice_attn_sum':
                    fusion_param["fusion_func_weight"] = self.weight_func.weight
                else:
                    fusion_param["fusion_func_weight"] = None
            else:
                fusion_param["fusion_func_weight"] = None
        #########

        # if self.fusion_method == 'js_divergence':
        #     concate_tensor = torch.cat(audio_out_fbank, attn_mask_self_supervised, dim=-1)
        #     fusion_out = self.linear_fusion(concate_tensor)

        # # Output shape of fusion_out: [T1 x B x d1]
        # # Since the attention output follows the query's shape and padding, we can reuse encoder_padding_mask_fbank
        # return fusion_out, encoder_padding_mask_fbank

        return fusion_out, encoder_padding_mask_fbank, fusion_param

    ####### 
    # paddding method for T2 = T1 * 2
    def padding_for_two_feature(audio_out_fbank, audio_out_self_supervised,
    padding_style, padding_tensor=None):
        '''
        audio_out_fbank -> (L/2, batch, embeding)
        audio_out_self_supervised -> (L, batch, embeding)
        padding to same dim -> (L, batch, embeding)
        '''
        # padding_tensor = "to do"
        half_L_num = audio_out_fbank.size(0)
        L_num = audio_out_self_supervised.size(0)
        audio_out_fbank_clone = audio_out_self_supervised.clone().detach()
        
        if half_L_num * 2 >= L_num:
            old_to_new_ids = torch.arange(0, half_L_num) * 2
            all_ids = torch.arange(0, L_num) + 1
            all_ids[old_to_new_ids] == 0
            padding_flag = all_ids != 0
            padding_ids = all_ids[padding_flag] - 1
        else:
            padding_ids_num = L_num - half_L_num
            padding_ids = torch.arange(0, padding_ids_num) * 2 - 1
            old_to_new_ids = torch.arange(0, half_L_num)
            old_to_new_ids[:padding_ids_num] = old_to_new_ids[:padding_ids_num] * 2
            old_to_new_ids[padding_ids_num:] = old_to_new_ids[:padding_ids_num] + padding_ids_num          

        audio_out_fbank_clone[old_to_new_ids] = audio_out_fbank
        if padding_tensor is None:
            padding_tensor = self.padding_tensor
        if padding_style == "padding_special":
            padding_tensor = padding_tensor.stake(padding_ids.size(0), dim=0)
        elif padding_style == "padding_neighbor":
            padding_tensor = audio_out_fbank[:padding_ids.size(0)]
        audio_out_fbank_clone[padding_ids] = padding_tensor        
        audio_out_fbank = audio_out_fbank_clone
        return audio_out_fbank

    # paddding method for T2 ~ T1
    def padding_for_two_feature_similar_len(audio_out_fbank, audio_out_self_supervised,
    padding_style, padding_tensor=None):
        '''
        audio_out_fbank -> (L/2, batch, embeding)
        audio_out_self_supervised -> (L, batch, embeding)
        padding to same dim -> (L, batch, embeding)
        '''
        
    def padding_for_feature(self, audio_out_fbank, audio_out_self_supervised,
    padding_style, padding_tensor=None):
        '''
        audio_out_fbank -> (L, batch, embeding)
        audio_out_self_supervised -> (2 * L, batch, embeding)
        padding to same dim -> (2 * L, batch, embeding)
        '''
        # padding_tensor = "to do"
        half_L_num = audio_out_fbank.size(0)
        L_num = audio_out_self_supervised.size(0)

        def padding_operation(big_len, small_len, small_tensor, padding_style):
            padding_num = big_len - small_len
            padding_tensor = small_tensor[-padding_num:, :, :]
            padding_reasult = torch.cat((small_tensor, padding_tensor), dim=0)
            if padding_style == "padding_neighbor":
                for i in range(big_len):
                    padding_reasult[big_len - 1 - i, :, :] = padding_reasult[small_len - 1 - i, :, :]
                    padding_reasult[big_len - 2 - i, :, :] = padding_reasult[small_len - 1 - i, :, :]
            return padding_reasult

        if half_L_num > L_num:
            audio_out_self_supervised = padding_operation(half_L_num, L_num, audio_out_self_supervised, padding_style)
        if half_L_num < L_num:
            audio_out_fbank = padding_operation(L_num, half_L_num, audio_out_fbank, padding_style)
        return audio_out_fbank, audio_out_self_supervised
    #######

class S2TMultiFeatureEncoder(FairseqEncoder):
    def __init__(self, args, task=None, decoder_embed_tokens=None):
        super().__init__(None)
        self.use_audio_encoder_fbank = args.use_audio_encoder_fbank
        self.use_audio_encoder_self_supervised = args.use_audio_encoder_self_supervised

        #########
        # self.hubert_down_sampling = args.hubert_down_sampling
        self.hubert_down_sampling = False
        #########

        if self.use_audio_encoder_fbank:
            self.audio_encoder_fbank = S2TTransformerEncoder(args, task, decoder_embed_tokens)
            self.freeze_audio_encoder_fbank = args.freeze_audio_encoder_fbank

        if self.use_audio_encoder_self_supervised:
            if getattr(args, "load_pretrained_audio_encoder_self_supervised_from", None):
                logger.info(
                    f"loaded pretrained audio encoder(self supervised features) from: "
                    f"{args.load_pretrained_audio_encoder_self_supervised_from}"
                )
                models, cfg, _ = checkpoint_utils.load_model_ensemble_and_task([args.load_pretrained_audio_encoder_self_supervised_from])
                self.audio_encoder_self_supervised = models[0]
            self.freeze_audio_encoder_self_supervised = args.freeze_audio_encoder_self_supervised

            ### hyc: down sampling (TAB/Fairseq-S2T/fairseq/modules/speech_to_text/subsampling.py)
            self.subsample = Conv1dSubsampling(
                num_layers=1, in_dim=cfg.model.encoder_embed_dim, filters=[args.decoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="none"
                )
        
        assert self.use_audio_encoder_fbank or self.use_audio_encoder_self_supervised
        if self.use_audio_encoder_fbank and self.use_audio_encoder_self_supervised:
            # self.feature_fusion = FeatureFusion(args.decoder_embed_dim, cfg.model.encoder_embed_dim)
        
            #########
            self.feature_fusion = FeatureFusion(args.decoder_embed_dim, cfg.model.encoder_embed_dim, all_args=args)
            #########
        else:
            self.feature_fusion = None
        
        audio_encoder_fbank_attention_type = args.encoder_attention_type
        args.encoder_attention_type = args.text_attention_type
        self.textual_encoder = TextualEncoder(args, task.source_dictionary, decoder_embed_tokens)
        args.encoder_attention_type = audio_encoder_fbank_attention_type

    def encode_audio_fbank(self, src_tokens, src_lengths=None, **kwargs):
        audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
        encoder_out_fbank = audio_encoder_fbank_out["encoder_out"][0]
        encoder_padding_mask_fbank = audio_encoder_fbank_out["encoder_padding_mask"][0]
        return encoder_out_fbank, encoder_padding_mask_fbank

    def encode_audio_self_supervised(self, src_tokens, src_lengths=None, **kwargs):
        padding_mask = lengths_to_padding_mask(src_lengths) # 104000
        self_supervised_feature, padding_mask = self.audio_encoder_self_supervised.extract_features(src_tokens, padding_mask=padding_mask)
        output_length = (1 - padding_mask.int()).sum(dim=1) # 324
        self_supervised_feature = self_supervised_feature.transpose(0, 1) # B x T x C -> T x B x C

        # ### hyc: down-sampling
        # self_supervised_feature_down_subsampled, output_length_down_subsampled = self.subsample(self_supervised_feature, output_length)
        # encoder_padding_mask = lengths_to_padding_mask(output_length_down_subsampled)
        # return self_supervised_feature_down_subsampled, encoder_padding_mask
    
        ##########
        ### hyc: down-sampling
        if self.hubert_down_sampling:
            self_supervised_feature_down_subsampled, output_length_down_subsampled = self.subsample(self_supervised_feature, output_length)
            encoder_padding_mask = lengths_to_padding_mask(output_length_down_subsampled)
            return self_supervised_feature_down_subsampled, encoder_padding_mask
        else:
            return self_supervised_feature, padding_mask
        ##########

    def encode_text(self, x, padding_mask):
        x = self.textual_encoder(x, padding_mask)
        return x

    def forward(self, src_tokens, src_lengths, mel_feature, mel_feature_lengths, **kwargs):
        if self.use_audio_encoder_fbank:
            if self.freeze_audio_encoder_fbank:
                with torch.no_grad():
                    audio_out_fbank, encoder_padding_mask_fbank = self.encode_audio_fbank(mel_feature, mel_feature_lengths)
            else:
                audio_out_fbank, encoder_padding_mask_fbank = self.encode_audio_fbank(mel_feature, mel_feature_lengths)

        if self.use_audio_encoder_self_supervised:
            if self.freeze_audio_encoder_self_supervised:
                with torch.no_grad():
                    audio_out_self_supervised, encoder_padding_mask_self_supervised = self.encode_audio_self_supervised(src_tokens, src_lengths)
            else:
                audio_out_self_supervised, encoder_padding_mask_self_supervised = self.encode_audio_self_supervised(src_tokens, src_lengths)

        ### hyc: 假设已经解决的长度问题
        # assert torch.equal(encoder_padding_mask_self_supervised, encoder_padding_mask_fbank)
        # fusion_out = (audio_out_fbank + audio_out_self_supervised) / 2.0
        # fusion_padding_mask = encoder_padding_mask_self_supervised
        if self.feature_fusion:
            # fusion_out, fusion_padding_mask = self.feature_fusion(
            #     audio_out_fbank, audio_out_self_supervised, encoder_padding_mask_fbank, encoder_padding_mask_self_supervised)
        
            #########
            fusion_out, fusion_padding_mask, fusion_param = self.feature_fusion(
                audio_out_fbank, audio_out_self_supervised, encoder_padding_mask_fbank, encoder_padding_mask_self_supervised)
            #########
        else:
            #########
            fusion_param = {"not_fusion": 1}
            #########
            if self.use_audio_encoder_fbank:
                fusion_out, fusion_padding_mask = audio_out_fbank, encoder_padding_mask_fbank
            elif self.use_audio_encoder_self_supervised:
                fusion_out, fusion_padding_mask = audio_out_self_supervised, encoder_padding_mask_self_supervised
            else:
                raise Exception

        encoder_out = self.encode_text(fusion_out, fusion_padding_mask)
        encoder_out = save_to_dict(encoder_out, fusion_padding_mask)
        # return encoder_out

        ##########
        # my_encoder_return = {}
        # my_encoder_return["audio_out_fbank"] = audio_out_fbank
        # my_encoder_return["audio_out_self_supervised"] = audio_out_self_supervised
        # my_encoder_return["fusion_param"] = fusion_param
        # return encoder_out, my_encoder_return
        return encoder_out, fusion_param
        ##########


    def reorder_encoder_out(self, encoder_out, new_order):
        new_encoder_out = (
            [] if len(encoder_out["encoder_out"]) == 0
            else [x.index_select(1, new_order) for x in encoder_out["encoder_out"]]
        )

        new_encoder_padding_mask = (
            [] if len(encoder_out["encoder_padding_mask"]) == 0
            else [x.index_select(0, new_order) for x in encoder_out["encoder_padding_mask"]]
        )

        new_encoder_embedding = (
            [] if len(encoder_out["encoder_embedding"]) == 0
            else [x.index_select(0, new_order) for x in encoder_out["encoder_embedding"]]
        )

        encoder_states = encoder_out["encoder_states"]
        if len(encoder_states) > 0:
            for idx, state in enumerate(encoder_states):
                encoder_states[idx] = state.index_select(1, new_order)

        return {
            "encoder_out": new_encoder_out,  # T x B x C
            "encoder_padding_mask": new_encoder_padding_mask,  # B x T
            "encoder_embedding": new_encoder_embedding,  # B x T x C
            "encoder_states": encoder_states,  # List[T x B x C]
            "src_tokens": [],  # B x T
            "src_lengths": [],  # B x 1
        }


@register_model_architecture(model_name="s2t_multi_feature", arch_name="s2t_multi_feature")
def base_architecture(args):
    # Convolutional subsampler
    args.subsampling_type = getattr(args, "subsampling_type", "conv1d")
    args.subsampling_layers = getattr(args, "subsampling_layers", 2)
    args.subsampling_filter = getattr(args, "subsampling_filter", 1024)
    args.subsampling_kernel = getattr(args, "subsampling_kernel", 5)
    args.subsampling_stride = getattr(args, "subsampling_stride", 2)
    args.subsampling_norm = getattr(args, "subsampling_norm", "none")
    args.subsampling_activation = getattr(args, "subsampling_activation", "glu")

    # Transformer
    args.audio_encoder_fbank = getattr(args, "audio_encoder_fbank", "transformer")
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_layers = getattr(args, "encoder_layers", 12)
    args.encoder_attention_type = getattr(args, "encoder_attention_type", "selfattn")
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 8)
    args.encoder_normalize_before = getattr(args, "encoder_normalize_before", True)
    args.decoder_embed_dim = getattr(args, "decoder_embed_dim", args.encoder_embed_dim)
    args.decoder_ffn_embed_dim = getattr(
        args, "decoder_ffn_embed_dim", args.encoder_ffn_embed_dim
    )
    args.decoder_layers = getattr(args, "decoder_layers", 6)
    args.decoder_attention_type = getattr(args, "decoder_attention_type", "selfattn")
    args.decoder_attention_heads = getattr(args, "decoder_attention_heads", 8)
    args.decoder_normalize_before = getattr(args, "decoder_normalize_before", True)
    args.decoder_learned_pos = getattr(args, "decoder_learned_pos", False)
    args.dropout = getattr(args, "dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", args.dropout)
    args.activation_dropout = getattr(args, "activation_dropout", args.dropout)
    args.activation_fn = getattr(args, "activation_fn", "relu")
    args.adaptive_softmax_cutoff = getattr(args, "adaptive_softmax_cutoff", None)
    args.adaptive_softmax_dropout = getattr(args, "adaptive_softmax_dropout", 0)
    args.tie_adaptive_weights = getattr(args, "tie_adaptive_weights", False)
    args.tie_adaptive_proj = getattr(args, "tie_adaptive_proj", False)
    args.adaptive_softmax_factor = getattr(args, "adaptive_softmax_factor", 4)

    args.share_decoder_input_output_embed = getattr(
        args, "share_decoder_input_output_embed", False
    )
    args.share_all_embeddings = getattr(args, "share_all_embeddings", False)
    args.no_token_positional_embeddings = getattr(
        args, "no_token_positional_embeddings", False
    )
    args.adaptive_input = getattr(args, "adaptive_input", False)
    args.encoder_layerdrop = getattr(args, "encoder_layerdrop", 0.0)
    args.decoder_layerdrop = getattr(args, "decoder_layerdrop", 0.0)
    args.decoder_output_dim = getattr(
        args, "decoder_output_dim", args.decoder_embed_dim
    )
    args.decoder_input_dim = getattr(args, "decoder_input_dim", args.decoder_embed_dim)
    args.no_scale_embedding = getattr(args, "no_scale_embedding", False)
    args.encoder_no_scale_embedding = getattr(args, "encoder_no_scale_embedding", False)
    args.quant_noise_pq = getattr(args, "quant_noise_pq", 0)

    args.encoder_embed_linear = getattr(args, "encoder_embed_linear", False)
    args.encoder_embed_norm = getattr(args, "encoder_embed_norm", False)

    # CTC
    args.ctc_layer = getattr(args, "ctc_layer", 0)
    args.share_ctc_and_embed = getattr(args, "share_ctc_and_embed", False)

    # Conformer
    args.encoder_activation_fn = getattr(args, "encoder_activation_fn", "relu")
    args.macaron_style = getattr(args, "macaron_style", False)
    args.use_cnn_module = getattr(args, "use_cnn_module", False)
    args.cnn_module_kernel = getattr(args, "cnn_module_kernel", 31)
    args.cnn_module_norm = getattr(args, "cnn_module_norm", "batch_norm")

    # Relative position encoding
    args.max_encoder_relative_length = getattr(args, 'max_encoder_relative_length', -1)
    args.max_decoder_relative_length = getattr(args, 'max_decoder_relative_length', -1)
    args.k_only = getattr(args, 'k_only', True)

    # local modeling
    args.hard_mask_window = getattr(args, 'hard_mask_window', 0)
    args.gauss_mask_sigma = getattr(args, 'gauss_mask_sigma', 0)
    args.init_mask_weight = getattr(args, 'init_mask_weight', 0)

    # interleaved CTC
    args.interleaved_ctc_layers = getattr(args, "interleaved_ctc_layers", None)
    args.interleaved_ctc_temperature = getattr(args, "interleaved_ctc_temperature", 1)
    args.interleaved_ctc_drop_prob = getattr(args, "interleaved_ctc_drop_prob", 0)

    # Text Enocder
    args.text_encoder_layers = getattr(args, "text_encoder_layers", 6)
    args.text_attention_type = getattr(args, "text_attention_type", "selfattn")
    args.textual_encoder_no_scale_embedding = getattr(args, "textual_encoder_no_scale_embedding", False)
    args.textual_encoder_embed_norm = getattr(args, "textual_encoder_embed_norm", False)

    # multi feature
    args.load_pretrained_audio_encoder_self_supervised_from = getattr(args, "load_pretrained_audio_encoder_self_supervised_from", None)
    args.freeze_audio_encoder_fbank = getattr(args, "freeze_audio_encoder_fbank", False)
    args.freeze_audio_encoder_self_supervised = getattr(args, "freeze_audio_encoder_self_supervised", False)
    args.use_audio_encoder_fbank = getattr(args, "use_audio_encoder_fbank", False)
    args.use_audio_encoder_self_supervised = getattr(args, "use_audio_encoder_self_supervised", False)

    # fusion method
    args.dim_alignment = getattr(args, "dim_alignment", 1)
    args.len_alignment = getattr(args, "len_alignment", "attn")
    args.fusion_func = getattr(args, "fusion_func", "same_emb_cat")
    args.pass_param = getattr(args, "pass_param", 0)
    args.hubert_down_sampling = getattr(args, "hubert_down_sampling", 1)
