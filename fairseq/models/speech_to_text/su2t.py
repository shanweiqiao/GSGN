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

#####
from fairseq.modules.speech_to_text import Conv1dSubsampling
from fairseq.models.speech_to_text import S2TTransformerEncoder_Continue, UnitEncoder_s2t, UnitEncoder_Continue, S2TTransformerEncoder_clean, UnitEncoder_s2t_clean, S2TTransformerEncoder_clean_drop
#####

from fairseq.models.hubert import HubertModel
from fairseq.tasks.hubert_pretraining import (
    HubertPretrainingConfig,
    HubertPretrainingTask,
)
logger = logging.getLogger(__name__)

@register_model("su2t")
class SU2TModel(S2TTransformerModel):
    def __init__(self, encoder, decoder):
        super().__init__(encoder, decoder)

    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        S2TTransformerModel.add_args(parser)
        SU2TModel.add_specific_args(parser)

    @staticmethod
    def add_specific_args(parser):
        # S2U setting
        parser.add_argument(
            "--unit-nums",
            default=500,
            type=int,
            help="cluster num of units",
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
            "--load-pretrained-audio-encoder-unit-from",
            type=str,
            metavar="STR",
            help="model to take unit encoder weights from (for initialization)",
        )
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
            "--load-pretrained-text-encoder-from",
            type=str,
            metavar="STR",
            help="model to take text encoder weights from (for initialization)",
        )

        #########
        parser.add_argument(
            "--use-audio-encoder-fbank-feature",
            action="store_true",
            help="if True, use the fbank feature",
        )
        parser.add_argument(
            "--use-audio-encoder-unit-feature",
            action="store_true",
            help="if True, use the unit feature",
        )
        parser.add_argument(
            "--load-pretrained-unit-encoder-embeding-from",
            type=str,
            metavar="STR",
            help="model to take unit encoder embeding from (for initialization)",
        )

        parser.add_argument(
            "--fusion-feature-pre-encoder",
            action="store_true",
            help="if True, use the fusion feature before compute encoder",
        )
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
                "padding_base_fbank",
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
                "two_weighted",
                "linear_sum_gating",
                "linear_glu_gating",
                "linear_glu_gating_fbank",
                "linear_glu_gating_unit",
                "linear_gelu_gating",
                "linear_swish_gating",
                "gate_fbank_gate_unit",
                "linear_mish_gating",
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
        parser.add_argument(
            "--unit-embeding-dim",
            default=768,
            type=int,
            help="unit embeding dim for project k-means centor dim to unit encoder hidden dim",
        )
        parser.add_argument(
            "--use-kmeans-center-embeding",
            action="store_true",
            help="if True, use k-means centor as embeding weight",
        )
        parser.add_argument(
            "--incorporate-by-attn",
            action="store_true",
            help="if True, incorporate unit feature to fbank encoder by attn in each layer",
        )
        parser.add_argument(
            "--incorporate-after-fbank-encoder",
            action="store_true",
            help="if True, incorporate unit feature to fbank encoder output",
        )
        parser.add_argument(
            "--attn-do-fusion-and-alignment",
            action="store_true",
            help="if True, use attention to do len alignment and feature fusion",
        )
        parser.add_argument(
            "--pnet-drop-value",
            default=1,
            type=float,
            help="dropout value for each attn branch",
        )
        parser.add_argument(
            "--pnet-drop-mode",
            default="None",
            type=str,
            choices=[
                "paper",
                "only_fbank",
                "only_unit",
                "newcode_drop_paper",
                "None",
            ],
            help="apply dropout to one choice branch",
        )
        parser.add_argument(
            "--fusion-after-n-layer-fbank",
            default=0,
            type=int,
            help="fusion fbank feature with other features after n layers",
        )
        parser.add_argument(
            "--fusion-after-n-layer-unit",
            default=0,
            type=int,
            help="fusion unit feature with other features after n layers",
        )
        parser.add_argument(
            "--after-ctc-loss",
            default="before_fusion",
            choices=[
                "after_fusion",
                "before_fusion",
                "after_two_ctc",
                "only_mid",
                "both",
                "None"
            ],
            type=str,
            help="mix function for two features",
        )
        parser.add_argument(
            "--add-bottom-encoder",
            default=0,
            type=int,
            help="add additional bottom encoder layer for unit feature",
        )
        parser.add_argument(
            "--unit-fusion-direct",
            action="store_true",
            help="direct fusion unit feature in to other branch after compute embeding",
        )
        parser.add_argument(
            "--inter-ctc-layer",
            default=0,
            type=int,
            help="use inter ctc loss in encoder",
        )
        parser.add_argument(
            "--encoder-arch",
            default="base",
            choices=[
                "base",
                "middel_fusion",
                "middel_fusion_clean",
                "middel_fusion_clean_drop",
                "None"
            ],
            type=str,
            help="encoder architecture for fusion",
        )
        parser.add_argument(
            "--fbank-unit-encoder-share",
            action="store_true",
            help="whether to share fbank and unit encoder",
        )
        parser.add_argument(
            "--pre-down-sample-fusion",
            action="store_true",
            help="If True, fusion two feature before fbank second down sampling",
        )
        parser.add_argument(
            "--use-feature-layernorm",
            action="store_true",
            help="If True, use layer norm before fusion",
        )
        #########


    @classmethod
    def build_encoder(cls, args, task=None, decoder_embed_tokens=None):
        # encoder = SU2TEncoder(args, task, decoder_embed_tokens)
        if args.encoder_arch == "base":
            encoder = SU2TEncoder(args, task, decoder_embed_tokens)
        elif args.encoder_arch == "middel_fusion":
            encoder = SU2TEncodermidfusion(args, task, decoder_embed_tokens)
        elif args.encoder_arch == "middel_fusion_clean" or args.encoder_arch == "middel_fusion_clean_drop":
            encoder = SU2TEncodermidfusion_clean(args, task, decoder_embed_tokens)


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
            #encoder.audio_encoder_unit._share_parameters(encoder.audio_encoder_fbank)
        if args.use_kmeans_center_embeding:
            # load k-means-center to unit encoder embeding
            if getattr(args, "load_pretrained_unit_encoder_embeding_from", None):
                logger.info(
                    f"loaded embeding of unit encoder(unit features) from: "
                    f"{args.load_pretrained_unit_encoder_embeding_from}"
                )
                encoder.audio_encoder_unit = checkpoint_utils.my_load_embeding_component(
                    component=encoder.audio_encoder_unit,
                    checkpoint=args.load_pretrained_unit_encoder_embeding_from,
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

    def forward(self, src_tokens, src_lengths, prev_output_tokens, unit, unit_lengths, **kwargs):
        """
        The forward method inherited from the base class has a **kwargs
        argument in its input, which is not supported in torchscript. This
        method overwrites the forward method definition without **kwargs.
        """
        # encoder_out = self.encoder(
        #     src_tokens=src_tokens, src_lengths=src_lengths, unit=unit, unit_lengths=unit_lengths, **kwargs)
        # decoder_out = self.decoder(
        #     prev_output_tokens=prev_output_tokens, encoder_out=encoder_out, **kwargs
        # )
        # return decoder_out

        #########
        encoder_out, fusion_param = self.encoder(
            src_tokens=src_tokens, src_lengths=src_lengths, unit=unit, unit_lengths=unit_lengths, **kwargs)
        decoder_out = self.decoder(
            prev_output_tokens=prev_output_tokens, encoder_out=encoder_out, **kwargs
        )
        # return decoder_out, fusion_param
        return decoder_out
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
        self.use_feature_layernorm = all_args.use_feature_layernorm
        if self.dim_alignment:
            self.projection = nn.Linear(d2, d1) if d1 != d2 else nn.Identity()

        self.attn_do_fusion_and_alignment = all_args.attn_do_fusion_and_alignment

        if self.len_alignment == "attn":
            self.attention = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)
        elif self.len_alignment == "padding_neighbor":
            self.padding_tensor = None
        elif self.len_alignment == "padding_special":
            self.padding_tensor = None
        elif self.len_alignment == "padding_base_fbank":
            self.padding_tensor = None
        self.sp_padding = ["padding_neighbor", "padding_special", "padding_base_fbank"]

        if self.use_feature_layernorm:
            self.fbank_layer_norm = LayerNorm(d1)
            self.unit_layer_norm = LayerNorm(d2)

        if self.fusion_func == 'weighted_linear':
            self.weight_func = nn.Linear(2, 1)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=2 ** -0.5)
        if self.fusion_func == 'weighted_sum':
            self.alpha = nn.Parameter(torch.randn(1), requires_grad=True)
        if self.fusion_func == 'two_weighted':
            self.alpha = nn.Parameter(torch.randn(1), requires_grad=True)
            self.beta = nn.Parameter(torch.randn(1), requires_grad=True)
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
            self.bias_matrix = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'linear_glu_gating':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.sigmoid_func1 = nn.Sigmoid()
            self.sigmoid_func2 = nn.Sigmoid()
            self.bias_matrix1 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            self.bias_matrix2 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'linear_glu_gating_fbank' or self.fusion_func == 'linear_glu_gating_unit':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.sigmoid_func = nn.Sigmoid()
            self.bias_matrix1 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            self.bias_matrix2 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'gate_fbank_gate_unit':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.fbank_proj_func = nn.Linear(d1, d1)
            self.hubert_proj_func = nn.Linear(d1, d1)
            self.sigmoid_func1 = nn.Sigmoid()
            self.sigmoid_func2 = nn.Sigmoid()
            self.bias_matrix1 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            self.bias_matrix2 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'linear_mish_gating':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.mish1 = nn.functional.mish()
            self.mish2 = nn.functional.mish()
            self.bias_matrix1 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            self.bias_matrix2 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'linear_gelu_gating':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.bias_matrix1 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            self.bias_matrix2 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'linear_swish_gating':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.silu1 = nn.SiLU()
            self.silu2 = nn.SiLU()
            self.bias_matrix1 = nn.Parameter(torch.zeros(d1), requires_grad=True)
            self.bias_matrix2 = nn.Parameter(torch.zeros(d1), requires_grad=True)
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

    def forward(self, audio_out_fbank, audio_out_unit, encoder_padding_mask_fbank, encoder_padding_mask_unit, **kwargs):
        # audio_out_fbank: [T1 x B x d1], encoder_padding_mask_fbank: [B x T1]
        # audio_out_unit: [T2 x B x d2], encoder_padding_mask_unit: [B x T2]

        # # Transpose audio_out_unit to match [T2 x B x d2]
        # audio_out_unit = audio_out_unit.transpose(0, 1)

        # # Project the dimensions of audio_out_unit to d1 if necessary
        # audio_out_unit = self.projection(audio_out_unit)

        # Project the dimensions of audio_out_unit to d1 if necessary
        if self.dim_alignment:
            audio_out_unit = self.projection(audio_out_unit)

        # Convert encoder padding masks to attention masks
        # True values are ignored by nn.MultiheadAttention
        attn_mask_fbank = encoder_padding_mask_fbank.transpose(0, 1).unsqueeze(1)
        attn_mask_unit = encoder_padding_mask_unit.transpose(0, 1).unsqueeze(1)

        # # Apply attention
        # if self.fusion_method == 'attention':
        #     # Query from fbank, Key and Value from unit
        #     fusion_out, _ = self.attention(
        #         query=audio_out_fbank, key=audio_out_unit, value=audio_out_unit, key_padding_mask=encoder_padding_mask_unit
        #         )
        # else:
        #     raise ValueError("Unsupported fusion method")

        my_kwargs = kwargs["my_kwargs"]
        pre_fusion = my_kwargs["pre_fusion"]
        fusion_param = {}

        if self.use_feature_layernorm:
            audio_out_fbank = self.fbank_layer_norm(audio_out_fbank)
            audio_out_unit = self.unit_layer_norm(audio_out_unit)

        # Apply attention
        if self.len_alignment == "attn":
            audio_out_unit, attn_weight = self.attention(
                query=audio_out_fbank, key=audio_out_unit, value=audio_out_unit, key_padding_mask=encoder_padding_mask_unit
                )
            fusion_param["attn_weight"] = None
            # if self.pass_param:
            #     fusion_param["attn_weight"] = attn_weight
            # else:
            #     fusion_param["attn_weight"] = None
        elif self.len_alignment in self.sp_padding:
            if pre_fusion:
                audio_out_fbank, audio_out_unit, encoder_padding_mask_fbank, encoder_padding_mask_unit = self.pre_padding_for_feature(audio_out_fbank, audio_out_unit, encoder_padding_mask_fbank, encoder_padding_mask_unit, self.len_alignment)
            else:
                audio_out_fbank, audio_out_unit = self.padding_for_feature(audio_out_fbank, audio_out_unit, self.len_alignment)
        else:
            fusion_param["attn_weight"] = None

        #########
        if self.pass_param:
            fusion_param["audio_out_fbank"] = audio_out_fbank
            fusion_param["audio_out_unit"] = audio_out_unit
        else:
            fusion_param["audio_out_fbank"] = None
            fusion_param["audio_out_unit"] = None

        do_fusion = True
        same_dim_tag = audio_out_fbank.size(-1) == audio_out_unit.size(-1)
        same_len_tag = audio_out_fbank.size(0) == audio_out_unit.size(0)
        if same_dim_tag and same_len_tag and not self.attn_do_fusion_and_alignment:
            if self.fusion_func == 'weighted_linear':
                audio_out_fbank = torch.unsqueeze(audio_out_fbank, dim=0)
                audio_out_unit = torch.unsqueeze(audio_out_unit, dim=0)
                all_feature_tensor = torch.cat((audio_out_fbank, audio_out_unit), dim=0)
                fusion_out = torch.squeeze(self.weight_func(all_feature_tensor), dim=0)
                fusion_param["self.weight_func"] = self.weight_func.weight
            elif self.fusion_func == 'weighted_sum':
                fusion_out = self.alpha * audio_out_fbank + (1 - self.alpha) * audio_out_unit
                fusion_param["self.weight_func"] = self.alpha.item()
            elif self.fusion_func == 'two_weighted':
                fusion_out = self.alpha * audio_out_fbank + self.beta * audio_out_unit
                fusion_param["fusion_func_weight1"] = self.alpha.item()
                fusion_param["fusion_func_weight2"] = self.beta.item()
            elif self.fusion_func == 'same_emb_cat':
                all_feature_tensor = torch.cat((audio_out_fbank, audio_out_unit), dim=-1)
                fusion_out = self.weight_func(all_feature_tensor)
                fusion_param["self.weight_func"] = self.weight_func.weight
            elif self.fusion_func == 'same_emb_sum':
                all_feature_tensor = audio_out_fbank + audio_out_unit
                fusion_out = self.weight_func(all_feature_tensor)
                fusion_param["self.weight_func"] = self.weight_func.weight
            elif self.fusion_func == 'same_emb_mul':
                all_feature_tensor = audio_out_fbank * audio_out_unit
                fusion_out = self.weight_func(all_feature_tensor)
                fusion_param["self.weight_func"] = self.weight_func.weight
            elif self.fusion_func == 'two_linear_sum_with_act':
                audio_out_fbank_proj = self.fbank_linear_func(audio_out_fbank)
                audio_out_unit_proj = self.hubert_linear_func(audio_out_unit)
                fusion_out = self.act_func(audio_out_fbank_proj + audio_out_unit_proj)

                proj_result = {}
                proj_result["audio_out_fbank_proj"] = audio_out_fbank_proj
                proj_result["audio_out_unit_proj"] = audio_out_unit_proj
                proj_weight = {}
                proj_weight["fbank_linear_func"] = self.fbank_linear_func.weight
                proj_weight["hubert_linear_func"] = self.hubert_linear_func.weight
                proj_dict = {}
                proj_dict["proj_result"] = proj_result
                proj_dict["proj_weight"] = proj_weight
                fusion_param["fusion_func_weight"] = proj_dict
                
            elif self.fusion_func == 'linear_sum_gating':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate = self.sigmoid_func(fbank_gate + hubert_gate + self.bias_matrix)
                fusion_out = final_gate * audio_out_fbank + (1 - final_gate) * audio_out_unit
                fusion_param["fusion_func_weight"] = torch.mean(final_gate).item()
                # fusion_param["fusion_func_weight"] = final_gate
                # fusion_param["fbank_input"] = audio_out_fbank
                # fusion_param["unit_input"] = audio_out_unit
                # # torch.set_printoptions(threshold=float('inf'))
                # print(f"final_gate is : {final_gate}")
                # print(f"audio_out_fbank is : {audio_out_fbank}")
                # print(f"audio_out_unit is : {audio_out_unit}")
                # print(f"final_gate is : {final_gate.size()}")
                # print(f"audio_out_fbank is : {audio_out_fbank.size()}")
                # print(f"audio_out_unit is : {audio_out_unit.size()}")
                # exit(0)
            elif self.fusion_func == 'linear_glu_gating':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate1 = self.sigmoid_func1(fbank_gate + self.bias_matrix1)
                final_gate2 = self.sigmoid_func2(hubert_gate + self.bias_matrix2)
                fusion_out = final_gate1 * audio_out_fbank + final_gate2 * audio_out_unit
                fusion_param["fusion_func_weight"] = torch.mean(final_gate).item()
            elif self.fusion_func == 'linear_gelu_gating':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate1 = nn.functional.gelu(fbank_gate + self.bias_matrix1)
                final_gate2 = nn.functional.gelu(hubert_gate + self.bias_matrix2)
                fusion_out = final_gate1 * audio_out_fbank + final_gate2 * audio_out_unit
                fusion_param["fusion_func_weight1"] = torch.mean(final_gate1).item()
                fusion_param["fusion_func_weight2"] = torch.mean(final_gate2).item()
            elif self.fusion_func == 'linear_swish_gating':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate1 = self.silu1(fbank_gate + self.bias_matrix1)
                final_gate2 = self.silu2(hubert_gate + self.bias_matrix2)
                fusion_out = final_gate1 * audio_out_fbank + final_gate2 * audio_out_unit
                fusion_param["fusion_func_weight"] = torch.mean(final_gate).item()
            elif self.fusion_func == 'linear_mish_gating':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate1 = self.mish1(fbank_gate + self.bias_matrix1)
                final_gate2 = self.mish2(hubert_gate + self.bias_matrix2)
                fusion_out = final_gate1 * audio_out_fbank + final_gate2 * audio_out_unit
                fusion_param["fusion_func_weight"] = torch.mean(final_gate).item()
            elif self.fusion_func == 'gate_fbank_gate_unit':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                fbank_out = self.fbank_proj_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                hubert_out = self.hubert_proj_func(audio_out_unit)

                final_gate1 = self.sigmoid_func1(fbank_gate * fbank_out + self.bias_matrix1)
                final_gate2 = self.sigmoid_func2(hubert_gate * hubert_out + self.bias_matrix2)
                fusion_out = final_gate1 * audio_out_fbank + final_gate2 * audio_out_unit
                fusion_param["fusion_func_weight1"] = torch.mean(final_gate1).item()
                fusion_param["fusion_func_weight2"] = torch.mean(final_gate2).item()
            elif self.fusion_func == 'linear_glu_gating_fbank':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate1 = self.sigmoid_func(fbank_gate + self.bias_matrix1)
                final_gate2 = hubert_gate + self.bias_matrix2
                fusion_out = final_gate1 * audio_out_fbank + final_gate2 * audio_out_unit
                fusion_param["fusion_func_weight"] = torch.mean(final_gate).item()
            elif self.fusion_func == 'linear_glu_gating_unit':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate1 = fbank_gate + self.bias_matrix1
                final_gate2 = self.sigmoid_func(hubert_gate + self.bias_matrix2)
                fusion_out = final_gate1 * audio_out_fbank + final_gate2 * audio_out_unit
                fusion_param["fusion_func_weight"] = torch.mean(final_gate).item()
            elif self.fusion_func == 'diff_emb_cat':
                all_feature_tensor = torch.cat((audio_out_fbank, audio_out_unit), dim=-1)
                fusion_out = self.weight_func(all_feature_tensor)
                half_dim = audio_out_fbank.size(-1)
                audio_out_fbank_weight = torch.mean(self.weight_func.weight[:, :half_dim][~self.weight_func.weight[:, :half_dim].isnan()])
                audio_out_unit_weight = torch.mean(self.weight_func.weight[:, half_dim:][~self.weight_func.weight[:, half_dim:].isnan()])
                fusion_param["fbank_weight"] = audio_out_fbank_weight.item()
                fusion_param["unit_weight"] = audio_out_unit_weight.item()
            else:
                do_fusion = False
        elif self.len_alignment == "attn" and self.attn_do_fusion_and_alignment:
            if self.len_alignment != "attn":
                raise ValueError("when self.attn_do_fusion_and_alignment == 1, must set self.len_alignment == \"attn\".")
        else:
            # if self.fusion_func == 'diff_emb_cat':
            #     all_feature_tensor = torch.cat((audio_out_fbank, audio_out_unit), dim=-1)
            #     fusion_out = self.weight_func(all_feature_tensor)
            if self.fusion_func == 'twice_attn_sum':
                audio_out_fbank, audio_out_unit, encoder_padding_mask_fbank, encoder_padding_mask_unit = self.pre_padding_for_feature(audio_out_fbank, audio_out_unit, encoder_padding_mask_fbank, encoder_padding_mask_unit, self.len_alignment)

                audio_out_unit_attn, _ = self.forward_attn(
                    query=audio_out_fbank, key=audio_out_unit, value=audio_out_unit, key_padding_mask=encoder_padding_mask_unit
                    )
                audio_out_fbank_attn, _ = self.backward_attn(
                    query=audio_out_unit, key=audio_out_fbank, value=audio_out_fbank, key_padding_mask=encoder_padding_mask_fbank
                    )

                # audio_out_unit_attn, audio_out_fbank_attn = self.padding_for_feature(audio_out_unit_attn, audio_out_fbank_attn, "padding_neighbor")
                
                attn_weight = {}
                attn_weight["audio_out_unit_attn"] = audio_out_unit_attn
                attn_weight["audio_out_fbank_attn"] = audio_out_fbank_attn
                fusion_param["fusion_func_weight"] = attn_weight
                
                fusion_out = audio_out_fbank_attn + audio_out_unit_attn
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
        #########

        # if self.fusion_method == 'js_divergence':
        #     concate_tensor = torch.cat(audio_out_fbank, attn_mask_self_supervised, dim=-1)
        #     fusion_out = self.linear_fusion(concate_tensor)

        # # Output shape of fusion_out: [T1 x B x d1]
        # # Since the attention output follows the query's shape and padding, we can reuse encoder_padding_mask_fbank
        # return fusion_out, encoder_padding_mask_fbank

        return fusion_out, encoder_padding_mask_fbank, fusion_param

    ####### 
    # # paddding method for T2 = T1 * 2
    # def padding_for_two_feature(audio_out_fbank, audio_out_self_supervised,
    # padding_style, padding_tensor=None):
    #     '''
    #     audio_out_fbank -> (L/2, batch, embeding)
    #     audio_out_self_supervised -> (L, batch, embeding)
    #     padding to same dim -> (L, batch, embeding)
    #     '''
    #     # padding_tensor = "to do"
    #     half_L_num = audio_out_fbank.size(0)
    #     L_num = audio_out_self_supervised.size(0)
    #     audio_out_fbank_clone = audio_out_self_supervised.clone().detach()
        
    #     if half_L_num * 2 >= L_num:
    #         old_to_new_ids = torch.arange(0, half_L_num) * 2
    #         all_ids = torch.arange(0, L_num) + 1
    #         all_ids[old_to_new_ids] == 0
    #         padding_flag = all_ids != 0
    #         padding_ids = all_ids[padding_flag] - 1
    #     else:
    #         padding_ids_num = L_num - half_L_num
    #         padding_ids = torch.arange(0, padding_ids_num) * 2 - 1
    #         old_to_new_ids = torch.arange(0, half_L_num)
    #         old_to_new_ids[:padding_ids_num] = old_to_new_ids[:padding_ids_num] * 2
    #         old_to_new_ids[padding_ids_num:] = old_to_new_ids[:padding_ids_num] + padding_ids_num          

    #     audio_out_fbank_clone[old_to_new_ids] = audio_out_fbank
    #     if padding_tensor is None:
    #         padding_tensor = self.padding_tensor
    #     if padding_style == "padding_special":
    #         padding_tensor = padding_tensor.stake(padding_ids.size(0), dim=0)
    #     elif padding_style == "padding_neighbor":
    #         padding_tensor = audio_out_fbank[:padding_ids.size(0)]
    #     audio_out_fbank_clone[padding_ids] = padding_tensor        
    #     audio_out_fbank = audio_out_fbank_clone
    #     return audio_out_fbank

    # # paddding method for T2 ~ T1
    # def padding_for_two_feature_similar_len(audio_out_fbank, audio_out_self_supervised,
    # padding_style, padding_tensor=None):
    #     '''
    #     audio_out_fbank -> (L/2, batch, embeding)
    #     audio_out_self_supervised -> (L, batch, embeding)
    #     padding to same dim -> (L, batch, embeding)
    #     '''

    def pre_padding_for_feature(self, audio_out_fbank, audio_out_self_supervised,
    mask_fbank, mask_self_supervised, padding_style, padding_tensor=None):
        '''
        audio_out_fbank -> (L, batch, embeding)
        audio_out_self_supervised -> (2 * L, batch, embeding)
        padding to same dim -> (2 * L, batch, embeding)
        '''
        # padding_tensor = "to do"
        half_L_num = audio_out_fbank.size(0)
        L_num = audio_out_self_supervised.size(0)

        if half_L_num != L_num:
            mask_fbank = mask_fbank.transpose(0, 1)
            mask_self_supervised = mask_self_supervised.transpose(0, 1)

        def padding_operation(big_len, small_len, small_tensor, small_mask_tensor, padding_style):
            padding_num = big_len - small_len
            padding_tensor = small_tensor[-padding_num:, :, :]
            mask_padding_tensor = small_mask_tensor[-padding_num:, :]
            padding_reasult = torch.cat((small_tensor, padding_tensor), dim=0)
            mask_padding_reasult = torch.cat((small_mask_tensor, mask_padding_tensor), dim=0)            
            if padding_style == "padding_neighbor" or padding_style == "padding_base_fbank":
                for i in range(big_len):
                    padding_reasult[big_len - 1 - i, :, :] = padding_reasult[small_len - 1 - i, :, :]
                    padding_reasult[big_len - 2 - i, :, :] = padding_reasult[small_len - 1 - i, :, :]
                    mask_padding_reasult[big_len - 1 - i, :] = mask_padding_reasult[small_len - 1 - i, :]
                    mask_padding_reasult[big_len - 2 - i, :] = mask_padding_reasult[small_len - 1 - i, :]
            return padding_reasult, mask_padding_reasult

        if half_L_num > L_num:
            audio_out_self_supervised, mask_self_supervised = padding_operation(half_L_num, L_num, audio_out_self_supervised, mask_self_supervised, padding_style)
        if half_L_num < L_num:
            if padding_style == "padding_base_fbank":
                audio_out_self_supervised = audio_out_self_supervised[:half_L_num, :, :]
                mask_self_supervised = mask_self_supervised[:half_L_num, :]
            else:
                audio_out_fbank, mask_fbank = padding_operation(L_num, half_L_num, audio_out_fbank, mask_fbank, padding_style)
        
        if half_L_num != L_num:
            mask_fbank = mask_fbank.transpose(0, 1)
            mask_self_supervised = mask_self_supervised.transpose(0, 1)
        
        return audio_out_fbank, audio_out_self_supervised, mask_fbank, mask_self_supervised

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
            if padding_style == "padding_neighbor" or padding_style == "padding_base_fbank":
                for i in range(big_len):
                    padding_reasult[big_len - 1 - i, :, :] = padding_reasult[small_len - 1 - i, :, :]
                    padding_reasult[big_len - 2 - i, :, :] = padding_reasult[small_len - 1 - i, :, :]
            return padding_reasult

        if half_L_num > L_num:
            audio_out_self_supervised = padding_operation(half_L_num, L_num, audio_out_self_supervised, padding_style)
        if half_L_num < L_num:
            if padding_style == "padding_base_fbank":
                audio_out_self_supervised = audio_out_self_supervised[:half_L_num, :, :]
            else:
                audio_out_fbank = padding_operation(L_num, half_L_num, audio_out_fbank, padding_style)
        return audio_out_fbank, audio_out_self_supervised
    #######

class UnitEncoder_bak(S2TTransformerEncoder):
    def __init__(self, args, task=None, decoder_embed_tokens=None, shared_encoder=None):
        super().__init__(args, task, decoder_embed_tokens)
        if shared_encoder is not None:
            self._share_parameters(shared_encoder)
        self.unit_embed = nn.Embedding(args.unit_nums, args.encoder_embed_dim, self.padding_idx)
        self.unit_embed_positions = PositionalEmbedding(
            args.max_source_positions, 
            args.encoder_embed_dim,
            self.padding_idx
        )
        
        # self.unit_embed = nn.Embedding(args.unit_nums + 4, args.unit_embeding_dim, self.padding_idx)
        # self.unit_embed_positions = PositionalEmbedding(
        #     args.max_source_positions, 
        #     args.unit_embeding_dim,
        #     self.padding_idx
        # )
        # self.unit_embed.weight.requires_grad = False
        # self.unit_embed_project = nn.Linear(args.unit_embeding_dim, args.encoder_embed_dim)
        
        
    def forward(self, unit, unit_lengths, **kwargs):
        encoder_padding_mask = lengths_to_padding_mask(unit_lengths)
        # Tu x B x C
        x = self.unit_embed(unit).transpose(0, 1)
        # x = self.unit_embed_project(x)
        x = self.embed_scale * x
        positions = self.unit_embed_positions(encoder_padding_mask).transpose(0, 1)
        x = positions + x
        x = self.dropout_module(x)
        for layer in self.layers:
            x = layer(x, encoder_padding_mask, pos_emb=None)
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        ctc_logit = None
        if self.use_ctc and ctc_logit is None:
            ctc_logit = self.ctc(x, encoder_padding_mask, "Source output", is_top=True)

        return {
            "encoder_out": [x],  # Tu x B x C
            "ctc_logit": [] if ctc_logit is None else [ctc_logit],  # Tu x B x C
            "encoder_padding_mask": [encoder_padding_mask],  # B x T
            "encoder_embedding": [],  # B x Tu x C
            "encoder_states": [],  # List[Tu x B x C]
            "src_tokens": [],
            "src_lengths": [],
        }
    # def _share_parameters(self, shared_encoder):
    #     for name, param in shared_encoder.named_parameters():
    #         if name in dict(self.named_parameters()):
    #             getattr(self, name).data = param.data
    #             getattr(self, name).share_memory_()
    # def _share_parameters(self, shared_encoder):
    #     shared_state_dict = shared_encoder.state_dict()
    #     self_state_dict = self.state_dict()
        
    #     for name, param in shared_state_dict.items():
    #         if name in self_state_dict:
    #             self_state_dict[name] = param

    #     self.load_state_dict(self_state_dict)
    def _share_parameters(self, shared_encoder):
        for name, param in shared_encoder.named_parameters():
            # if name in self.state_dict():
            #     self.state_dict()[name].copy_(param.data)
            if name in dict(self.named_parameters()):
                self._parameters[name] = param
                #self._parameters[name].share_memory_()


class UnitEncoder(FairseqEncoder):
    def __init__(self, args, shared_encoder):
        super().__init__(None)
        self.shared_encoder = shared_encoder
        
        self.use_kmeans_center_embeding = args.use_kmeans_center_embeding
        if self.use_kmeans_center_embeding:
            self.unit_embed = Embedding(args.unit_nums + 4, args.unit_embeding_dim, self.shared_encoder.padding_idx)
            self.unit_embed.weight.requires_grad = False
            self.unit_embed_project = nn.Linear(args.unit_embeding_dim, args.encoder_embed_dim)
        else:
            self.unit_embed = Embedding(args.unit_nums + 4, args.encoder_embed_dim, self.shared_encoder.padding_idx)

        # # load k-means-center to unit encoder embeding
        # if getattr(args, "load_pretrained_unit_encoder_embeding_from", None):
        #     logger.info(
        #         f"loaded unit encoder embeding from: "
        #         f"{args.load_pretrained_unit_encoder_embeding_from}"
        #     )
        #     self.unit_embed
            
        #     unit_embeding_state = torch.load(checkpoint, map_location=torch.device("cpu"))
            
        #     unit_embeding_state_padding = component.unit_embed.weight[:4, :]
        #     unit_embeding_state = torch.cat((unit_embeding_state_padding, unit_embeding_state), dim=0)
        #     component.unit_embed.weight.copy_(unit_embeding_state)

    def forward(self, unit, unit_lengths, **kwargs):
        
        ########
        my_kwargs = kwargs["my_kwargs"]
        pre_embeding = my_kwargs["pre_embeding"]
        after_ctc_loss = my_kwargs["after_ctc_loss"]
        incorporate_after_fbank_encoder = my_kwargs["incorporate_after_fbank_encoder"]
        unit_encoder_pre = my_kwargs["unit_encoder_pre"]
        add_bottom_encoder = my_kwargs["add_bottom_encoder"]
        fusion_after_n_layer_unit = my_kwargs["fusion_after_n_layer_unit"]

        not_pass_ln = add_bottom_encoder and not fusion_after_n_layer_unit

        if not not_pass_ln:
            if pre_embeding != 2:
                encoder_padding_mask = lengths_to_padding_mask(unit_lengths)
                # Tu x B x C
                x = self.unit_embed(unit).transpose(0, 1)
                if self.use_kmeans_center_embeding:
                    x = self.unit_embed_project(x)
                x = self.shared_encoder.embed_scale * x
                # position embedding
                positions = self.shared_encoder.embed_positions(x)

            if pre_embeding == 1:
                return {
                    "encoder_out": [x],  # Tu x B x C
                    "encoder_padding_mask": [encoder_padding_mask],  # B x T
                }
            #######
            
            x = self.shared_encoder.dropout_module(x)
        else:
            encoder_padding_mask = lengths_to_padding_mask(unit_lengths)
            positions = self.shared_encoder.embed_positions(x)

        for layer in self.shared_encoder.layers:
            x = layer(x, encoder_padding_mask, pos_emb=positions, **kwargs)
        
        if not incorporate_after_fbank_encoder or not unit_encoder_pre or after_ctc_loss == "both" or after_ctc_loss == "before_fusion":
            if self.shared_encoder.layer_norm is not None:
                x = self.shared_encoder.layer_norm(x)
            ctc_logit = None
            if self.shared_encoder.use_ctc and ctc_logit is None:
                ctc_logit = self.shared_encoder.ctc(x, encoder_padding_mask, "Source unit output", is_top=True)

        return {
            "encoder_out": [x],  # Tu x B x C
            "ctc_logit": [] if ctc_logit is None else [ctc_logit],  # Tu x B x C
            "encoder_padding_mask": [encoder_padding_mask],  # B x T
            "encoder_embedding": [],  # B x Tu x C
            "encoder_states": [],  # List[Tu x B x C]
            "src_tokens": [],
            "src_lengths": [],
        }
        

class UnitEncoder_clean(FairseqEncoder):
    def __init__(self, args, shared_encoder):
        super().__init__(None)
        self.shared_encoder = shared_encoder
        
        self.use_kmeans_center_embeding = args.use_kmeans_center_embeding
        if self.use_kmeans_center_embeding:
            self.unit_embed = Embedding(args.unit_nums + 4, args.unit_embeding_dim, self.shared_encoder.padding_idx)
            self.unit_embed.weight.requires_grad = False
            self.unit_embed_project = nn.Linear(args.unit_embeding_dim, args.encoder_embed_dim)
        else:
            self.unit_embed = Embedding(args.unit_nums + 4, args.encoder_embed_dim, self.shared_encoder.padding_idx)

        self.pre_down_sample_fusion = args.pre_down_sample_fusion
        self.hubert_down_sampling = args.hubert_down_sampling
        if self.hubert_down_sampling:
            self.subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="glu"
                )
            
        self.fusion_after_n_layer_fbank = args.fusion_after_n_layer_fbank
        self.fusion_after_n_layer_unit = args.fusion_after_n_layer_unit
        self.unit_fusion_direct = args.unit_fusion_direct

    def forward(self, unit, unit_lengths, **kwargs):
        
        ########
        my_kwargs = kwargs["my_kwargs"]

        encoder_padding_mask = lengths_to_padding_mask(unit_lengths)
        
        # Tu x B x C
        x = self.unit_embed(unit).transpose(0, 1)
        if self.use_kmeans_center_embeding:
            x = self.unit_embed_project(x)
            
        if self.hubert_down_sampling and not self.pre_down_sample_fusion:
            x, unit_lengths = self.subsample(x, unit_lengths)
            encoder_padding_mask = lengths_to_padding_mask(unit_lengths)
            
        x = self.shared_encoder.embed_scale * x
        # position embedding
        positions = self.shared_encoder.embed_positions(x)
        
        x = self.shared_encoder.dropout_module(x)

        layer_idx = 0
        if self.fusion_after_n_layer_fbank > layer_idx:
            for layer in self.shared_encoder.layers:
                layer_idx += 1
                if self.fusion_after_n_layer_fbank < layer_idx:
                    break
                x = layer(x, encoder_padding_mask, pos_emb=positions, **kwargs)
        
        ctc_logit = None
        pre_fusion = self.fusion_after_n_layer_fbank == 0 and self.fusion_after_n_layer_unit == 0
        if not pre_fusion or self.unit_fusion_direct:
            if self.shared_encoder.layer_norm is not None:
                x = self.shared_encoder.layer_norm(x)
            if self.shared_encoder.use_ctc and ctc_logit is None:
                ctc_logit = self.shared_encoder.ctc(x, encoder_padding_mask, "Source unit output", is_top=True)

        return {
            "encoder_out": [x],  # Tu x B x C
            "ctc_logit": [] if ctc_logit is None else [ctc_logit],  # Tu x B x C
            "encoder_padding_mask": [encoder_padding_mask],  # B x T
            "encoder_embedding": [],  # B x Tu x C
            "encoder_states": [],  # List[Tu x B x C]
            "src_tokens": [],
            "src_lengths": [],
        }


class SU2TEncoder(FairseqEncoder):
    def __init__(self, args, task=None, decoder_embed_tokens=None):
        super().__init__(None)

        self.use_audio_encoder_fbank_feature = args.use_audio_encoder_fbank_feature
        self.use_audio_encoder_unit_feature = args.use_audio_encoder_unit_feature

        args.ctc_weight = float(args.ctc_weight_fbank)
        args.ctc_weight_unit = float(args.ctc_weight_unit)
        self.ctc_weight_fbank = float(args.ctc_weight_fbank)
        self.ctc_weight_unit = float(args.ctc_weight_unit)

        # if self.use_audio_encoder_fbank_feature:
        #     self.audio_encoder_fbank = S2TTransformerEncoder(args, task, decoder_embed_tokens)

        # if self.use_audio_encoder_unit_feature:
        #     #self.audio_encoder_unit = UnitEncoder(args, task, decoder_embed_tokens, self.audio_encoder_fbank)
        #     self.audio_encoder_unit = UnitEncoder(args, self.audio_encoder_fbank)

        ########
        self.fusion_after_n_layer_fbank = args.fusion_after_n_layer_fbank
        self.fusion_after_n_layer_unit = args.fusion_after_n_layer_unit
        self.encoder_layer_num = args.encoder_layers
        self.add_bottom_encoder = args.add_bottom_encoder
        if self.use_audio_encoder_fbank_feature:
            if self.fusion_after_n_layer_fbank != self.encoder_layer_num:
                self.audio_encoder_fbank = S2TTransformerEncoder(args, task, decoder_embed_tokens)
                self.audio_encoder_fbank_continue = S2TTransformerEncoder_Continue(args, task, decoder_embed_tokens)
            else:
                self.audio_encoder_fbank = S2TTransformerEncoder(args, task, decoder_embed_tokens)
        if self.use_audio_encoder_unit_feature:
            if self.fusion_after_n_layer_unit:
                self.audio_encoder_unit = UnitEncoder_s2t(args, task)
            elif self.add_bottom_encoder and not self.fusion_after_n_layer_unit:
                self.audio_encoder_unit = UnitEncoder(args, self.audio_encoder_fbank)
            elif self.add_bottom_encoder and self.fusion_after_n_layer_unit:
                self.audio_encoder_unit = UnitEncoder(args, self.audio_encoder_fbank)
                self.audio_encoder_unit_continue = UnitEncoder_Continue(args, self.audio_encoder_fbank)
            else:
                self.audio_encoder_unit = UnitEncoder(args, self.audio_encoder_fbank)
        ########

        assert self.use_audio_encoder_fbank_feature or self.use_audio_encoder_unit_feature
        if self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            # self.feature_fusion = FeatureFusion(args.decoder_embed_dim, args.encoder_embed_dim)
            
            #########
            self.feature_fusion = FeatureFusion(args.decoder_embed_dim, args.encoder_embed_dim, all_args=args)
            #########
        else:
            self.feature_fusion = None

        audio_encoder_fbank_attention_type = args.encoder_attention_type
        args.encoder_attention_type = args.text_attention_type
        self.textual_encoder = TextualEncoder(args, task.source_dictionary, decoder_embed_tokens)
        args.encoder_attention_type = audio_encoder_fbank_attention_type

        ##########
        self.hubert_down_sampling = args.hubert_down_sampling
        if self.hubert_down_sampling:
            self.subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="none"
                )
            
        self.fusion_feature_pre_encoder = args.fusion_feature_pre_encoder
        # if self.fusion_feature_pre_encoder and self.ctc_weight_unit != 0:
        #     raise ValueError("If want fusion before compute encoder, must set ctc_weight_unit == 0")
        # elif not self.fusion_feature_pre_encoder and self.ctc_weight_unit == 0:
        #     raise ValueError("Fusion after encoder, think about set set ctc_weight_unit > 0")
        
        self.incorporate_by_attn = args.incorporate_by_attn
        self.incorporate_after_fbank_encoder = args.incorporate_after_fbank_encoder
        self.pnet_drop_value = args.pnet_drop_value
        self.pnet_drop_mode = args.pnet_drop_mode
        self.after_ctc_loss = args.after_ctc_loss
        self.unit_fusion_direct = args.unit_fusion_direct
        self.inter_ctc_layer = args.inter_ctc_layer
        self.add_bottom_encoder = args.add_bottom_encoder
        ##########

    def forward(self, src_tokens, src_lengths, unit, unit_lengths, **kwargs):
        # audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
        # audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
        
        my_kwargs = {}
        my_kwargs["pre_embeding"] = 0
        my_kwargs["incorporate_by_attn"] = self.incorporate_by_attn
        my_kwargs["pnet_drop_value"] = self.pnet_drop_value
        my_kwargs["pnet_drop_mode"] = self.pnet_drop_mode
        my_kwargs["after_ctc_loss"] = self.after_ctc_loss
        my_kwargs["incorporate_after_fbank_encoder"] = self.incorporate_after_fbank_encoder
        my_kwargs["fbank_encoder_pre"] = self.fusion_after_n_layer_fbank != self.encoder_layer_num
        my_kwargs["unit_encoder_pre"] = self.fusion_after_n_layer_unit != 0
        my_kwargs["inter_ctc_layer"] = self.inter_ctc_layer
        my_kwargs["pre_fusion"] = False
        my_kwargs["add_bottom_encoder"] = self.add_bottom_encoder
        my_kwargs["fusion_after_n_layer_unit"] = self.fusion_after_n_layer_unit
        ctc_logit_fbank = None
        ctc_logit_unit = None
        fusion_param = {}

        if self.fusion_feature_pre_encoder and self.feature_fusion:
            my_kwargs["pre_fusion"] = True
            my_kwargs["pre_embeding"] = 1
            kwargs["my_kwargs"] = my_kwargs
            if self.use_audio_encoder_fbank_feature:
                audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
                src_lengths = audio_encoder_fbank_out["src_lengths"][0]
            if self.use_audio_encoder_unit_feature:
                audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
            fbank_len = audio_encoder_fbank_out["encoder_out"][0].size(0)
            unit_len = audio_encoder_unit_out["encoder_out"][0].size(0)

            fbank_embeding = audio_encoder_fbank_out["encoder_out"][0]
            fbank_padding_mask = audio_encoder_fbank_out["encoder_padding_mask"][0]
            unit_embeding = audio_encoder_unit_out["encoder_out"][0]
            unit_padding_mask = audio_encoder_unit_out["encoder_padding_mask"][0]

            if self.hubert_down_sampling:
                unit_embeding, unit_lengths = self.subsample(unit_embeding, unit_lengths)
                unit_padding_mask = lengths_to_padding_mask(unit_lengths)

            try:
                assert all([src_lengths[i] == unit_lengths[i] for i in range(len(src_lengths))])
            except:
                print(f"Src lengths: {src_lengths}\nUnit lengths: {unit_lengths}")
            
            if fbank_len > unit_len:
                unit_lengths = src_lengths
            else:
                src_lengths = unit_lengths

            pre_fusion_out, _, pre_fusion_param = self.feature_fusion(
                fbank_embeding, unit_embeding,
                fbank_padding_mask, unit_padding_mask, **kwargs)

            fusion_param = pre_fusion_param
            my_kwargs["pre_embeding"] = 2

        if self.incorporate_after_fbank_encoder or self.incorporate_by_attn:
            not_fusion_mid = self.fusion_after_n_layer_fbank == self.encoder_layer_num and self.fusion_after_n_layer_unit == 0
            if not_fusion_mid or self.unit_fusion_direct:
                my_kwargs["pre_embeding"] = 1
                kwargs["my_kwargs"] = my_kwargs
                if self.use_audio_encoder_unit_feature:
                    audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
                # unit_lengths = audio_encoder_unit_out["encoder_out"][0].size(0)
                unit_embeding = audio_encoder_unit_out["encoder_out"][0]
                unit_padding_mask = audio_encoder_unit_out["encoder_padding_mask"][0]
                if self.hubert_down_sampling:
                    unit_embeding, unit_lengths = self.subsample(unit_embeding, unit_lengths)
                    unit_padding_mask = lengths_to_padding_mask(unit_lengths)
                if self.incorporate_after_fbank_encoder:
                    my_kwargs["pre_embeding"] = 0
                    my_kwargs["pre_fusion"] = False
                    kwargs["my_kwargs"] = my_kwargs

        if self.fusion_feature_pre_encoder:
            audio_encoder_fusion_out = self.audio_encoder_fbank(pre_fusion_out, src_lengths, **kwargs)
            fusion_out = audio_encoder_fusion_out["encoder_out"][0]
            fusion_padding_mask = audio_encoder_fusion_out["encoder_padding_mask"][0]
        elif self.incorporate_after_fbank_encoder:
            if self.fusion_after_n_layer_fbank == self.encoder_layer_num and self.fusion_after_n_layer_unit == 0:
                if self.use_audio_encoder_fbank_feature:
                    audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
                fusion_out, fusion_padding_mask, fusion_param = self.feature_fusion(
                    audio_encoder_fbank_out["encoder_out"][0], unit_embeding,
                    audio_encoder_fbank_out["encoder_padding_mask"][0], unit_padding_mask, **kwargs)
                ctc_logit_fbank = audio_encoder_fbank_out['ctc_logit'][0]
            else:
                kwargs["my_kwargs"] = my_kwargs
                audio_encoder_fbank_out_pre = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
                
                if not self.unit_fusion_direct:
                    if self.add_bottom_encoder and self.fusion_after_n_layer_unit:
                        audio_encoder_unit_out_first = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
                        audio_encoder_unit_out_pre = self.audio_encoder_unit_continue(audio_encoder_unit_out_first["encoder_out"][0], unit_lengths, **kwargs)
                    elif self.fusion_after_n_layer_unit:
                        audio_encoder_unit_out_pre = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
                    fusion_out, fusion_padding_mask, fusion_param = self.feature_fusion(
                        audio_encoder_fbank_out_pre["encoder_out"][0], audio_encoder_unit_out_pre["encoder_out"][0],
                        audio_encoder_fbank_out_pre["encoder_padding_mask"][0], audio_encoder_unit_out_pre["encoder_padding_mask"][0], **kwargs)
                else:
                    fusion_out, fusion_padding_mask, fusion_param = self.feature_fusion(
                        audio_encoder_fbank_out_pre["encoder_out"][0], unit_embeding,
                        audio_encoder_fbank_out_pre["encoder_padding_mask"][0], unit_padding_mask, **kwargs)
                if self.fusion_after_n_layer_fbank != self.encoder_layer_num:
                    audio_encoder_fbank_out_after = self.audio_encoder_fbank_continue(fusion_out, src_lengths, audio_encoder_fbank_out_pre["encoder_padding_mask"][0], **kwargs)
                fusion_out = audio_encoder_fbank_out_after["encoder_out"][0]
                fusion_padding_mask = audio_encoder_fbank_out_after["encoder_padding_mask"][0]
                if self.after_ctc_loss == "both":
                    ctc_logit_fbank = audio_encoder_fbank_out_pre['ctc_logit'][0] + audio_encoder_fbank_out_after['ctc_logit'][0]
                    ctc_logit_unit = audio_encoder_unit_out_pre['ctc_logit'][0]
                elif self.after_ctc_loss == "before_fusion":
                    ctc_logit_fbank = audio_encoder_fbank_out_pre['ctc_logit'][0]
                    ctc_logit_unit = audio_encoder_unit_out_pre['ctc_logit'][0]
                elif self.after_ctc_loss == "after_fusion":
                    ctc_logit_fbank = audio_encoder_fbank_out_after['ctc_logit'][0]
                elif self.after_ctc_loss == "None":
                    ctc_logit_fbank = None
                    ctc_logit_unit = None
        elif self.incorporate_by_attn:
            my_kwargs["pre_embeding"] = 0
            my_kwargs["pre_fusion"] = False
            my_kwargs["unit_embeding"] = unit_embeding
            my_kwargs["unit_padding_mask"] = unit_padding_mask
            kwargs["my_kwargs"] = my_kwargs
            if self.use_audio_encoder_fbank_feature:
                audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
            fusion_out = audio_encoder_fbank_out["encoder_out"][0]
            fusion_padding_mask = audio_encoder_fbank_out["encoder_padding_mask"][0]
        else:
            if self.use_audio_encoder_fbank_feature:
                audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
            if self.use_audio_encoder_unit_feature:
                audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)

            if self.feature_fusion:
                # fusion_out, fusion_padding_mask = self.feature_fusion(
                #     audio_encoder_fbank_out["encoder_out"][0], audio_encoder_unit_out["encoder_out"][0],
                #     audio_encoder_fbank_out["encoder_padding_mask"][0], audio_encoder_unit_out["encoder_padding_mask"][0])
                #########
                fusion_out, fusion_padding_mask, fusion_param = self.feature_fusion(
                    audio_encoder_fbank_out["encoder_out"][0], audio_encoder_unit_out["encoder_out"][0],
                    audio_encoder_fbank_out["encoder_padding_mask"][0], audio_encoder_unit_out["encoder_padding_mask"][0], **kwargs)
                #########
            else:
                #########
                fusion_param = {"not_fusion": 1}
                #########
                if self.use_audio_encoder_fbank_feature:
                    fusion_out, fusion_padding_mask = audio_encoder_fbank_out["encoder_out"][0], audio_encoder_fbank_out["encoder_padding_mask"][0]
                elif self.use_audio_encoder_unit_feature:
                    fusion_out, fusion_padding_mask = audio_encoder_unit_out["encoder_out"][0], audio_encoder_unit_out["encoder_padding_mask"][0]
                else:
                    raise Exception

        encoder_out = self.textual_encoder(fusion_out, fusion_padding_mask)
        # return {
        #     "encoder_out": [encoder_out],  # T x B x C
        #     "ctc_logit_fbank": [] if audio_encoder_fbank_out['ctc_logit'][0] is None else [audio_encoder_fbank_out['ctc_logit'][0]],  # T x B x C
        #     "ctc_logit_unit": [] if audio_encoder_unit_out['ctc_logit'][0] is None else [audio_encoder_unit_out['ctc_logit'][0]],  # Tu x B x C
        #     "encoder_padding_mask": [fusion_padding_mask],  # B x T
        #     "encoder_padding_mask_unit": [audio_encoder_unit_out["encoder_padding_mask"][0]],  # B x Tu
        #     "encoder_embedding": [],  # B x T x C
        #     "encoder_states": [],  # List[T x B x C]
        #     "src_tokens": [],
        #     "src_lengths": [],
        # }

        ##########
        # my_encoder_return = {}
        # my_encoder_return["audio_out_fbank"] = audio_out_fbank
        # my_encoder_return["audio_out_self_supervised"] = audio_out_self_supervised
        # my_encoder_return["fusion_param"] = fusion_param
        if self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            if self.fusion_feature_pre_encoder:
                return {
                    "encoder_out": [encoder_out],  # T x B x C
                    "ctc_logit_fbank": [] if audio_encoder_fusion_out['ctc_logit'][0] is None else [audio_encoder_fusion_out['ctc_logit'][0]],  # T x B x C
                    "ctc_logit_unit": [] ,  # Tu x B x C
                    "encoder_padding_mask": [fusion_padding_mask],  # B x T
                    "encoder_padding_mask_unit": [],  # B x Tu
                    "encoder_embedding": [],  # B x T x C
                    "encoder_states": [],  # List[T x B x C]
                    "src_tokens": [],
                    "src_lengths": [],
                }, fusion_param
            elif self.fusion_feature_pre_encoder or self.incorporate_by_attn:
                return {
                    "encoder_out": [encoder_out],  # T x B x C
                    "ctc_logit_fbank": [] if audio_encoder_fbank_out['ctc_logit'][0] is None else [audio_encoder_fbank_out['ctc_logit'][0]],  # T x B x C
                    "ctc_logit_unit": [] ,  # Tu x B x C
                    "encoder_padding_mask": [fusion_padding_mask],  # B x T
                    "encoder_padding_mask_unit": [],  # B x Tu
                    "encoder_embedding": [],  # B x T x C
                    "encoder_states": [],  # List[T x B x C]
                    "src_tokens": [],
                    "src_lengths": [],
                }, fusion_param
            elif self.incorporate_after_fbank_encoder:
                return {
                    "encoder_out": [encoder_out],  # T x B x C
                    "ctc_logit_fbank": [] if ctc_logit_fbank is None else [ctc_logit_fbank],  # T x B x C
                    "ctc_logit_unit": [] if ctc_logit_unit is None else [ctc_logit_unit],  # Tu x B x C
                    "encoder_padding_mask": [fusion_padding_mask],  # B x T
                    "encoder_padding_mask_unit": [fusion_padding_mask],  # B x Tu
                    "encoder_embedding": [],  # B x T x C
                    "encoder_states": [],  # List[T x B x C]
                    "src_tokens": [],
                    "src_lengths": [],
                }, fusion_param
            else:
                return {
                    "encoder_out": [encoder_out],  # T x B x C
                    "ctc_logit_fbank": [] if audio_encoder_fbank_out['ctc_logit'][0] is None else [audio_encoder_fbank_out['ctc_logit'][0]],  # T x B x C
                    "ctc_logit_unit": [] if audio_encoder_unit_out['ctc_logit'][0] is None else [audio_encoder_unit_out['ctc_logit'][0]],  # Tu x B x C
                    "encoder_padding_mask": [fusion_padding_mask],  # B x T
                    "encoder_padding_mask_unit": [audio_encoder_unit_out["encoder_padding_mask"][0]],  # B x Tu
                    "encoder_embedding": [],  # B x T x C
                    "encoder_states": [],  # List[T x B x C]
                    "src_tokens": [],
                    "src_lengths": [],
                }, fusion_param
        elif not self.use_audio_encoder_fbank_feature and self.ctc_weight_unit != 0:
            return {
                "encoder_out": [encoder_out],  # T x B x C
                "ctc_logit_fbank": [] ,
                "ctc_logit_unit": [] if audio_encoder_unit_out['ctc_logit'][0] is None else [audio_encoder_unit_out['ctc_logit'][0]],  # Tu x B x C
                "encoder_padding_mask": [fusion_padding_mask],  # B x T
                "encoder_padding_mask_unit": [audio_encoder_unit_out["encoder_padding_mask"][0]],  # B x Tu
                "encoder_embedding": [],  # B x T x C
                "encoder_states": [],  # List[T x B x C]
                "src_tokens": [],
                "src_lengths": [],
            }, fusion_param
        elif not self.use_audio_encoder_unit_feature and self.ctc_weight_fbank != 0:
            return {
                "encoder_out": [encoder_out],  # T x B x C
                "ctc_logit_fbank": [] if audio_encoder_fbank_out['ctc_logit'][0] is None else [audio_encoder_fbank_out['ctc_logit'][0]],  # T x B x C
                "ctc_logit_unit": [] ,  # Tu x B x C
                "encoder_padding_mask": [fusion_padding_mask],  # B x T
                "encoder_padding_mask_unit": [],  # B x Tu
                "encoder_embedding": [],  # B x T x C
                "encoder_states": [],  # List[T x B x C]
                "src_tokens": [],
                "src_lengths": [],
            }, fusion_param
        else:
            return {
                "encoder_out": [encoder_out],  # T x B x C
                "ctc_logit_fbank": [],  # T x B x C
                "ctc_logit_unit": [] ,  # Tu x B x C
                "encoder_padding_mask": [fusion_padding_mask],  # B x T
                "encoder_padding_mask_unit": [],  # B x Tu
                "encoder_embedding": [],  # B x T x C
                "encoder_states": [],  # List[T x B x C]
                "src_tokens": [],
                "src_lengths": [],
            }, fusion_param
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


######
class SU2TEncodermidfusion(FairseqEncoder):
    def __init__(self, args, task=None, decoder_embed_tokens=None):
        super().__init__(None)

        self.use_audio_encoder_fbank_feature = args.use_audio_encoder_fbank_feature
        self.use_audio_encoder_unit_feature = args.use_audio_encoder_unit_feature

        args.ctc_weight = float(args.ctc_weight_fbank)
        args.ctc_weight_unit = float(args.ctc_weight_unit)
        self.ctc_weight_fbank = float(args.ctc_weight_fbank)
        self.ctc_weight_unit = float(args.ctc_weight_unit)

        ########
        self.fusion_after_n_layer_fbank = args.fusion_after_n_layer_fbank
        self.fusion_after_n_layer_unit = args.fusion_after_n_layer_unit
        self.encoder_layer_num = args.encoder_layers
        self.add_bottom_encoder = args.add_bottom_encoder

        if self.use_audio_encoder_fbank_feature:
            self.audio_encoder_fbank = S2TTransformerEncoder(args, task, decoder_embed_tokens)
            self.audio_encoder_fbank_continue = S2TTransformerEncoder_Continue(args, task, decoder_embed_tokens)
            
        if self.use_audio_encoder_unit_feature:
            if self.fusion_after_n_layer_unit:
                self.audio_encoder_unit = UnitEncoder_s2t(args, task)
            elif self.add_bottom_encoder and not self.fusion_after_n_layer_unit:
                self.audio_encoder_unit_add = UnitEncoder_s2t(args, task)
                self.audio_encoder_unit = UnitEncoder(args, self.audio_encoder_fbank)
            else:
                self.audio_encoder_unit = UnitEncoder(args, self.audio_encoder_fbank)
        ########

        assert self.use_audio_encoder_fbank_feature or self.use_audio_encoder_unit_feature
        if self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            # self.feature_fusion = FeatureFusion(args.decoder_embed_dim, args.encoder_embed_dim)
            
            #########
            self.feature_fusion = FeatureFusion(args.decoder_embed_dim, args.encoder_embed_dim, all_args=args)
            #########
        else:
            self.feature_fusion = None

        audio_encoder_fbank_attention_type = args.encoder_attention_type
        args.encoder_attention_type = args.text_attention_type
        self.textual_encoder = TextualEncoder(args, task.source_dictionary, decoder_embed_tokens)
        args.encoder_attention_type = audio_encoder_fbank_attention_type

        ##########
        self.hubert_down_sampling = args.hubert_down_sampling
        if self.hubert_down_sampling:
            self.subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="glu"
                )
        
        self.fusion_feature_pre_encoder = args.fusion_feature_pre_encoder

        self.incorporate_by_attn = args.incorporate_by_attn
        self.incorporate_after_fbank_encoder = args.incorporate_after_fbank_encoder
        self.pnet_drop_value = args.pnet_drop_value
        self.pnet_drop_mode = args.pnet_drop_mode
        self.after_ctc_loss = args.after_ctc_loss
        self.unit_fusion_direct = args.unit_fusion_direct
        self.inter_ctc_layer = args.inter_ctc_layer
        ##########

    def forward(self, src_tokens, src_lengths, unit, unit_lengths, **kwargs):
        # audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
        # audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
        
        my_kwargs = {}
        my_kwargs["pre_embeding"] = 0
        my_kwargs["incorporate_by_attn"] = self.incorporate_by_attn
        my_kwargs["pnet_drop_value"] = self.pnet_drop_value
        my_kwargs["pnet_drop_mode"] = self.pnet_drop_mode
        my_kwargs["after_ctc_loss"] = self.after_ctc_loss
        my_kwargs["incorporate_after_fbank_encoder"] = self.incorporate_after_fbank_encoder
        my_kwargs["fbank_encoder_pre"] = self.fusion_after_n_layer_fbank != self.encoder_layer_num
        my_kwargs["unit_encoder_pre"] = self.fusion_after_n_layer_unit != 0
        my_kwargs["inter_ctc_layer"] = self.inter_ctc_layer
        my_kwargs["add_bottom_encoder"] = self.add_bottom_encoder
        my_kwargs["fusion_after_n_layer_unit"] = self.fusion_after_n_layer_unit
        my_kwargs["pre_fusion"] = False
        ctc_logit_fbank = None
        ctc_logit_unit = None
        fusion_param = {}
        kwargs["my_kwargs"] = my_kwargs

        if self.use_audio_encoder_fbank_feature:
            audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
            if self.after_ctc_loss == "both" or self.after_ctc_loss == "before_fusion":
                fbank_pre_ctc = audio_encoder_fbank_out['ctc_logit'][0]
        
        ctc_logit_unit = None
        if self.unit_fusion_direct:
            my_kwargs["pre_embeding"] = 1
            kwargs["my_kwargs"] = my_kwargs
            if self.use_audio_encoder_unit_feature:
                audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
            # unit_lengths = audio_encoder_unit_out["encoder_out"][0].size(0)
            unit_embeding = audio_encoder_unit_out["encoder_out"][0]
            unit_padding_mask = audio_encoder_unit_out["encoder_padding_mask"][0]
            if self.hubert_down_sampling:
                unit_embeding, unit_lengths = self.subsample(unit_embeding, unit_lengths)
                unit_padding_mask = lengths_to_padding_mask(unit_lengths)
        elif self.add_bottom_encoder:
            if self.fusion_after_n_layer_unit != 0:
                audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
            else:
                audio_encoder_unit_out_add = self.audio_encoder_unit_add(unit, unit_lengths, **kwargs)
                audio_encoder_unit_out = self.audio_encoder_unit(audio_encoder_unit_out_add["encoder_out"][0], unit_lengths, **kwargs)
            unit_embeding = audio_encoder_unit_out["encoder_out"][0]
            unit_padding_mask = audio_encoder_unit_out["encoder_padding_mask"][0]
            if self.after_ctc_loss == "both" or self.after_ctc_loss == "before_fusion":
                ctc_logit_unit = audio_encoder_unit_out['ctc_logit'][0]
        elif self.fusion_after_n_layer_unit == 0:
            audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
            unit_embeding = audio_encoder_unit_out["encoder_out"][0]
            unit_padding_mask = audio_encoder_unit_out["encoder_padding_mask"][0]
            if self.after_ctc_loss == "both" or self.after_ctc_loss == "before_fusion":
                ctc_logit_unit = audio_encoder_unit_out['ctc_logit'][0]
        my_kwargs["pre_embeding"] = 0
        
        fusion_out, fusion_padding_mask, fusion_param = self.feature_fusion(
            audio_encoder_fbank_out["encoder_out"][0], unit_embeding,
            audio_encoder_fbank_out["encoder_padding_mask"][0], unit_padding_mask, **kwargs)

        if self.fusion_after_n_layer_fbank != self.encoder_layer_num:
            audio_encoder_fbank_out_after = self.audio_encoder_fbank_continue(fusion_out,
             src_lengths, audio_encoder_fbank_out["encoder_padding_mask"][0], **kwargs)
            fbank_after_ctc = audio_encoder_fbank_out_after['ctc_logit'][0]
            
        fusion_out = audio_encoder_fbank_out_after["encoder_out"][0]
        fusion_padding_mask = audio_encoder_fbank_out_after["encoder_padding_mask"][0]

        encoder_out = self.textual_encoder(fusion_out, fusion_padding_mask)

        if self.after_ctc_loss == "both":
            ctc_logit_fbank = fbank_pre_ctc + fbank_after_ctc
        elif self.after_ctc_loss == "before_fusion":
            ctc_logit_fbank = fbank_pre_ctc
        elif self.after_ctc_loss == "after_fusion" or "after_two_ctc":
            ctc_logit_fbank = fbank_after_ctc
            ctc_logit_unit = None
        elif self.after_ctc_loss == "None":
            ctc_logit_fbank = None
            ctc_logit_unit = None

        return {
            "encoder_out": [encoder_out],  # T x B x C
            "ctc_logit_fbank": [] if ctc_logit_fbank is None else [ctc_logit_fbank],  # T x B x C
            "ctc_logit_unit": [] if ctc_logit_unit is None else [ctc_logit_unit],  # Tu x B x C
            "encoder_padding_mask": [fusion_padding_mask],  # B x T
            "encoder_padding_mask_unit": [unit_padding_mask],  # B x Tu
            "encoder_embedding": [],  # B x T x C
            "encoder_states": [],  # List[T x B x C]
            "src_tokens": [],
            "src_lengths": [],
        }, fusion_param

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

class SU2TEncodermidfusion_clean(FairseqEncoder):
    def __init__(self, args, task=None, decoder_embed_tokens=None):
        super().__init__(None)

        self.use_audio_encoder_fbank_feature = args.use_audio_encoder_fbank_feature
        self.use_audio_encoder_unit_feature = args.use_audio_encoder_unit_feature

        args.ctc_weight = float(args.ctc_weight_fbank)
        args.ctc_weight_unit = float(args.ctc_weight_unit)
        self.ctc_weight_fbank = float(args.ctc_weight_fbank)
        self.ctc_weight_unit = float(args.ctc_weight_unit)

        ########
        self.fusion_after_n_layer_fbank = args.fusion_after_n_layer_fbank
        self.fusion_after_n_layer_unit = args.fusion_after_n_layer_unit
        self.encoder_layer_num = args.encoder_layers
        self.add_bottom_encoder = args.add_bottom_encoder
        self.encoder_arch = args.encoder_arch

        self.fbank_unit_encoder_share = args.fbank_unit_encoder_share

        try:
            assert self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature
        except:
            print("SU2TEncodermidfusion_clean class need use fbank and unit feature together.")

        if self.use_audio_encoder_fbank_feature:
            if self.encoder_arch == "middel_fusion_clean":
                self.audio_encoder_fbank = S2TTransformerEncoder_clean(args, task, decoder_embed_tokens)
            elif self.encoder_arch == "middel_fusion_clean_drop":
                self.audio_encoder_fbank = S2TTransformerEncoder_clean_drop(args, task, decoder_embed_tokens)

        if self.use_audio_encoder_unit_feature:
            if self.fusion_after_n_layer_unit:
                self.audio_encoder_unit = UnitEncoder_s2t_clean(args, task)
            else:
                self.audio_encoder_unit = UnitEncoder_clean(args, self.audio_encoder_fbank)
        ########

        audio_encoder_fbank_attention_type = args.encoder_attention_type
        args.encoder_attention_type = args.text_attention_type
        self.textual_encoder = TextualEncoder(args, task.source_dictionary, decoder_embed_tokens)
        args.encoder_attention_type = audio_encoder_fbank_attention_type

        ##########
        self.hubert_down_sampling = args.hubert_down_sampling
        if self.hubert_down_sampling:
            self.subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="glu"
                )
        
        self.fusion_feature_pre_encoder = args.fusion_feature_pre_encoder

        self.incorporate_by_attn = args.incorporate_by_attn
        self.incorporate_after_fbank_encoder = args.incorporate_after_fbank_encoder
        self.pnet_drop_value = args.pnet_drop_value
        self.pnet_drop_mode = args.pnet_drop_mode
        self.after_ctc_loss = args.after_ctc_loss
        self.unit_fusion_direct = args.unit_fusion_direct
        self.inter_ctc_layer = args.inter_ctc_layer
        ##########

    def forward(self, src_tokens, src_lengths, unit, unit_lengths, **kwargs):
        # audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, src_lengths, **kwargs)
        # audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
        
        my_kwargs = {}
        my_kwargs["pre_embeding"] = 0
        my_kwargs["incorporate_by_attn"] = self.incorporate_by_attn
        my_kwargs["pnet_drop_value"] = self.pnet_drop_value
        my_kwargs["pnet_drop_mode"] = self.pnet_drop_mode
        my_kwargs["after_ctc_loss"] = self.after_ctc_loss
        my_kwargs["incorporate_after_fbank_encoder"] = self.incorporate_after_fbank_encoder
        my_kwargs["fbank_encoder_pre"] = self.fusion_after_n_layer_fbank != self.encoder_layer_num
        my_kwargs["unit_encoder_pre"] = self.fusion_after_n_layer_unit != 0
        my_kwargs["inter_ctc_layer"] = self.inter_ctc_layer
        my_kwargs["add_bottom_encoder"] = self.add_bottom_encoder
        my_kwargs["fusion_after_n_layer_unit"] = self.fusion_after_n_layer_unit
        my_kwargs["pre_fusion"] = False
        kwargs["my_kwargs"] = my_kwargs

        if self.use_audio_encoder_unit_feature:
            audio_encoder_unit_out = self.audio_encoder_unit(unit, unit_lengths, **kwargs)
            if len(audio_encoder_unit_out['ctc_logit']) != 0:
                unit_ctc = audio_encoder_unit_out['ctc_logit'][0]
            else:
                unit_ctc = None
        if self.use_audio_encoder_fbank_feature:
            audio_encoder_fbank_out = self.audio_encoder_fbank(src_tokens, 
                                                               audio_encoder_unit_out["encoder_out"][0],
                                                               audio_encoder_unit_out["encoder_padding_mask"][0],
                                                               unit_ctc,
                                                               src_lengths, 
                                                               **kwargs)
            
        fusion_out = audio_encoder_fbank_out["encoder_out"][0]
        fusion_padding_mask = audio_encoder_fbank_out["encoder_padding_mask"][0]
        
        ctc_logit_fbank = audio_encoder_fbank_out['ctc_logit'][0]
        fusion_param = audio_encoder_fbank_out["fusion_param"][0]

        encoder_out = self.textual_encoder(fusion_out, fusion_padding_mask)

        return {
            "encoder_out": [encoder_out],  # T x B x C
            "ctc_logit_fbank": [] if ctc_logit_fbank is None else [ctc_logit_fbank],  # T x B x C
            "ctc_logit_unit": [],  # Tu x B x C
            "encoder_padding_mask": [fusion_padding_mask],  # B x T
            "encoder_padding_mask_unit": [],  # B x Tu
            "encoder_embedding": [],  # B x T x C
            "encoder_states": [],  # List[T x B x C]
            "src_tokens": [],
            "src_lengths": [],
        }, fusion_param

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
######


@register_model_architecture(model_name="su2t", arch_name="su2t")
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

    # SU2T
    args.unit_nums = getattr(args, "unit_nums", 500)

    # multi feature
    args.use_audio_encoder_fbank_feature = getattr(args, "use_audio_encoder_fbank_feature", False)
    args.use_audio_encoder_unit_feature = getattr(args, "use_audio_encoder_unit_feature", False)

    # fusion method
    args.dim_alignment = getattr(args, "dim_alignment", 1)
    args.len_alignment = getattr(args, "len_alignment", "attn")
    args.fusion_func = getattr(args, "fusion_func", "same_emb_cat")
    args.pass_param = getattr(args, "pass_param", 0)
    args.hubert_down_sampling = getattr(args, "hubert_down_sampling", 1)
    args.fusion_feature_pre_encoder = getattr(args, "fusion_feature_pre_encoder", 0)
    args.load_pretrained_unit_encoder_embeding_from = getattr(args, "load_pretrained_unit_encoder_embeding_from", False)
    args.unit_embeding_dim = getattr(args, "unit_embeding_dim", 768)
    args.use_feature_layernorm = getattr(args, "use_feature_layernorm", True)
    args.use_kmeans_center_embeding = getattr(args, "use_kmeans_center_embeding", 0)
    args.incorporate_by_attn = getattr(args, "incorporate_by_attn", 0)
    args.incorporate_after_fbank_encoder = getattr(args, "incorporate_after_fbank_encoder", 0)
    args.attn_do_fusion_and_alignment = getattr(args, "attn_do_fusion_and_alignment", 0)
    args.pnet_drop_value = getattr(args, "pnet_drop_value", 1.0)
    args.pnet_drop_mode = getattr(args, "pnet_drop_mode", "None")
    args.fusion_after_n_layer_fbank = getattr(args, "fusion_after_n_layer_fbank", 6)
    args.fusion_after_n_layer_unit = getattr(args, "fusion_after_n_layer_unit", 0)
    args.after_ctc_loss = getattr(args, "after_ctc_loss", "before_fusion")
    args.add_bottom_encoder = getattr(args, "add_bottom_encoder", 0)
    args.unit_fusion_direct = getattr(args, "unit_fusion_direct", False)
    args.inter_ctc_layer = getattr(args, "inter_ctc_layer", 0)
    args.encoder_arch = getattr(args, "encoder_arch", "base")
    args.encoder_arch = getattr(args, "encoder_arch", "base")
    args.fbank_unit_encoder_share = getattr(args, "fbank_unit_encoder_share", 12)
    args.pre_down_sample_fusion = getattr(args, "pre_down_sample_fusion", False)
    