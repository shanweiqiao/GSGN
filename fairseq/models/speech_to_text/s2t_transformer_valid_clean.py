import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from fairseq import checkpoint_utils, utils
from fairseq.data.data_utils import lengths_to_padding_mask
from fairseq.models import (
    FairseqEncoder,
    FairseqEncoderDecoderModel,
    register_model,
    register_model_architecture,
)
from fairseq.modules.speech_to_text import CTC
from fairseq.models.transformer import Embedding, TransformerDecoder
from fairseq.modules import (
    FairseqDropout,
    LayerNorm,
    PositionalEmbedding,
    LegacyRelPositionalEncoding,
    RelPositionalEncoding,
    S2TTransformerEncoderLayer,
    DynamicLinearCombination,
)
from fairseq.modules.speech_to_text import (
    subsampling
)

from torch import Tensor

#########
from fairseq.modules.speech_to_text import Conv1dSubsampling
# from fairseq.models.speech_to_text.su2t import FeatureFusion
import copy
import torch.nn.functional as F
import random
#########

logger = logging.getLogger(__name__)


@register_model("s2t_transformer_valid_clean")
class S2TTransformerModel_Valid_Clean(FairseqEncoderDecoderModel):
    """Adapted Transformer model (https://arxiv.org/abs/1706.03762) for
    speech-to-text tasks. The Transformer encoder/decoder remains the same.
    A trainable input subsampler is prepended to the Transformer encoder to
    project inputs into the encoder dimension as well as downsample input
    sequence for computational efficiency."""

    def __init__(self, encoder, decoder):
        super().__init__(encoder, decoder)

    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        # subsampling
        parser.add_argument(
            "--subsampling-type",
            type=str,
            help="subsampling type, like conv1d and conv2d",
        )
        parser.add_argument(
            "--subsampling-layers",
            type=int,
            help="subsampling layers",
        )
        parser.add_argument(
            "--subsampling-filter",
            type=int,
            help="subsampling filter",
        )
        parser.add_argument(
            "--subsampling-kernel",
            type=int,
            help="subsampling kernel",
        )
        parser.add_argument(
            "--subsampling-stride",
            type=int,
            help="subsampling stride",
        )
        parser.add_argument(
            "--subsampling-norm",
            type=str,
            default="none",
            help="subsampling normalization type",
        )
        parser.add_argument(
            "--subsampling-activation",
            type=str,
            default="none",
            help="subsampling activation function type",
        )
        # Transformer
        parser.add_argument(
            "--activation-fn",
            type=str,
            default="relu",
            choices=utils.get_available_activation_fns(),
            help="activation function to use",
        )
        parser.add_argument(
            "--dropout", type=float, metavar="D", help="dropout probability"
        )
        parser.add_argument(
            "--attention-dropout",
            type=float,
            metavar="D",
            help="dropout probability for attention weights",
        )
        parser.add_argument(
            "--activation-dropout",
            "--relu-dropout",
            type=float,
            metavar="D",
            help="dropout probability after activation in FFN.",
        )
        parser.add_argument(
            "--encoder-embed-dim",
            type=int,
            metavar="N",
            help="encoder embedding dimension",
        )
        parser.add_argument(
            "--encoder-ffn-embed-dim",
            type=int,
            metavar="N",
            help="encoder embedding dimension for FFN",
        )
        parser.add_argument(
            "--encoder-layers", type=int, metavar="N", help="num encoder layers"
        )
        parser.add_argument(
            "--encoder-attention-type",
            type=str,
            default="selfattn",
            choices=[
                "local",
                "selfattn",
                "reduced",
                "rel_selfattn",
                "relative",
                "rel_pos_legacy",
                "rel_pos",
                "rope",
                "abs",
                "transfer",
                "reduced_rel_pos",
            ],
            help="transformer encoder self-attention layer type"
        )
        # transfer
        parser.add_argument(
            "--relative-pos-enc",
            action="store_true",
            help="use relative position encoding for attention",
        )
        parser.add_argument(
            "--linear-att",
            action="store_true",
            help="use linear attention",
        )

        # reduced attention
        parser.add_argument(
            "--attention-reduced-method",
            type=str,
            default="conv",
            help="reduction method for attention",
        )
        parser.add_argument(
            "--attention-reduced-q",
            action="store_true",
            help="use reduction for query or not"
        )
        parser.add_argument(
            "--encoder-attention-heads",
            type=int,
            metavar="N",
            help="num encoder attention heads",
        )
        parser.add_argument(
            "--encoder-normalize-before",
            action="store_true",
            help="apply layernorm before each encoder block",
        )
        parser.add_argument(
            "--decoder-embed-dim",
            type=int,
            metavar="N",
            help="decoder embedding dimension",
        )
        parser.add_argument(
            "--decoder-ffn-embed-dim",
            type=int,
            metavar="N",
            help="decoder embedding dimension for FFN",
        )
        parser.add_argument(
            "--decoder-layers", type=int, metavar="N", help="num decoder layers"
        )
        parser.add_argument(
            "--decoder-attention-type",
            type=str,
            default="selfattn",
            choices=[
                "selfattn",
                "rel_selfattn",
                "relative",
                "local",
            ],
            help="transformer decoder self-attention layer type"
        )
        parser.add_argument(
            "--decoder-attention-heads",
            type=int,
            metavar="N",
            help="num decoder attention heads",
        )
        parser.add_argument(
            "--decoder-normalize-before",
            action="store_true",
            help="apply layernorm before each decoder block",
        )
        parser.add_argument(
            "--share-decoder-input-output-embed",
            action="store_true",
            help="share decoder input and output embeddings",
        )
        parser.add_argument('--share-all-embeddings',
                            action='store_true',
                            help='share encoder, decoder and output embeddings'
                                 ' (requires shared dictionary and embed dim)')
        parser.add_argument(
            "--layernorm-embedding",
            action="store_true",
            help="add layernorm to embedding",
        )
        parser.add_argument(
            "--no-scale-embedding",
            action="store_true",
            help="if True, dont scale embeddings",
        )
        parser.add_argument(
            "--encoder-no-scale-embedding",
            action="store_true",
            help="if True, dont scale embeddings in encoder",
        )
        parser.add_argument('--adaptive-softmax-cutoff', metavar='EXPR',
                            help='comma separated list of adaptive softmax cutoff points. '
                                 'Must be used with adaptive_loss criterion'),
        parser.add_argument('--adaptive-softmax-dropout', type=float, metavar='D',
                            help='sets adaptive softmax dropout for the tail projections')
        parser.add_argument('--max-encoder-relative-length', type=int, default=-1,
                            help='the max relative length')
        parser.add_argument('--max-decoder-relative-length', type=int, default=-1,
                            help='the max relative length')
        parser.add_argument('--k-only', default=False, action='store_true',
                            help='select the relative mode to map relative position information')
        parser.add_argument(
            "--load-pretrained-encoder-from",
            type=str,
            metavar="STR",
            help="model to take encoder weights from (for initialization)",
        )
        parser.add_argument(
            "--load-pretrained-decoder-from",
            type=str,
            metavar="STR",
            help="model to take decoder weights from (for initialization)",
        )
        parser.add_argument(
            "--encoder-freeze-module",
            type=str,
            metavar="STR",
            help="freeze the module of the encoder",
        )
        parser.add_argument(
            "--decoder-freeze-module",
            type=str,
            metavar="STR",
            help="freeze the module of the decoder",
        )
        # args for "Reducing Transformer Depth on Demand with Structured Dropout" (Fan et al., 2019)
        parser.add_argument('--encoder-layerdrop', type=float, metavar='D', default=0,
                            help='LayerDrop probability for encoder')
        parser.add_argument('--decoder-layerdrop', type=float, metavar='D', default=0,
                            help='LayerDrop probability for decoder')
        # DLCL
        parser.add_argument(
            "--use-enc-dlcl",
            default=False,
            action='store_true',
            help="use dlcl encoder",
        )
        parser.add_argument(
            "--use-dec-dlcl",
            default=False,
            action='store_true',
            help="use dlcl encoder",
        )
        parser.add_argument('--init-value', type=str, default='avg', choices=['avg', 'one'],
                            help='how to init the learned weight matrix')
        parser.add_argument('--weight-type', type=str, default='scalar',
                            help='type of learned weight [scalar, scalar_n(n>1), vector]')
        parser.add_argument('--encoder-learnable', type=eval, default='True',
                            help='enable to learn weights for encoder')
        parser.add_argument('--decoder-learnable', type=eval, default='True',
                            help='enable to learn weights for decoder')
        parser.add_argument('--normalize-learned-weight', type=eval, default='False',
                            help='normalize learned weight by softmax')
        parser.add_argument('--normalize-embedding', type=eval, default='False',
                            help='normalize the input of embedding')
        parser.add_argument('--history-dropout', type=float, default=0.0, metavar='D',
                            help='dropout for history output')
        parser.add_argument('--history-window-size', type=int, default='-1',
                            help='how many past layers are considered. -1 means all')
        # CTC
        parser.add_argument(
            "--ctc-layer",
            default=0,
            type=int,
            help="the position of the ctc loss",
        )
        parser.add_argument(
            "--share-ctc-and-embed",
            action="store_true",
            help="share the weight of ctc and embedding",
        )

        # local modeling
        parser.add_argument(
            '--hard-mask-window',
            type=float,
            metavar="D",
            default=0,
            help='window size of local mask'
        )
        parser.add_argument(
            '--gauss-mask-sigma',
            type=float,
            metavar="D",
            default=0,
            help='standard deviation of the gauss mask'
        )
        parser.add_argument(
            '--init-mask-weight',
            type=float,
            metavar="D",
            default=0.5,
            help='initialized weight for local mask'
        )

        # Conformer setting
        parser.add_argument(
            "--encoder-activation-fn",
            type=str,
            default="relu",
            choices=utils.get_available_activation_fns(),
            help="activation function to use",
        )
        parser.add_argument(
            "--macaron-style",
            default=False,
            type=bool,
            help="Whether to use macaron style for positionwise layer",
        )
        # Attention
        parser.add_argument(
            "--zero-triu",
            default=False,
            type=bool,
            help="If true, zero the upper triangular part of attention matrix.",
        )
        # Relative positional encoding
        parser.add_argument(
            "--rel-pos-type",
            type=str,
            default="legacy",
            choices=["legacy", "latest"],
            help="Whether to use the latest relative positional encoding or the legacy one."
                 "The legacy relative positional encoding will be deprecated in the future."
                 "More Details can be found in https://github.com/espnet/espnet/pull/2816.",
        )
        # CNN module
        parser.add_argument(
            "--use-cnn-module",
            default=False,
            type=bool,
            help="Use convolution module or not",
        )
        parser.add_argument(
            "--cnn-module-norm",
            default="batch_norm",
            type=str,
            help="normalization type of cnn module",
        )
        parser.add_argument(
            "--cnn-module-kernel",
            default=31,
            type=int,
            help="Kernel size of convolution module.",
        )
        parser.add_argument(
            "--encoder-embed-linear",
            action="store_true",
            help="use linear transform after down-sampling",
        )
        parser.add_argument(
            "--encoder-embed-norm",
            action="store_true",
            help="use layer norm after down-sampling",
        )

        # interleaved CTC layers
        parser.add_argument(
            "--interleaved-ctc-layers",
            default=None,
            type=str,
            help="the position of interleaved ctc layers, separated by comma ",
        )
        parser.add_argument(
            "--interleaved-ctc-drop-prob",
            default=0,
            type=float,
            help="probability of dropping the followed layers",
        )
        parser.add_argument(
            "--share-interleaved-ctc",
            action="store_true",
            help="share the weight of all interleaved ctc modules",
        )

        # Mixup
        parser.add_argument(
            "--inter-mixup",
            action="store_true",
            help="use mixup or not",
        )
        parser.add_argument(
            "--inter-mixup-layer",
            default=None,
            type=int,
            help="the layers to apply mixup",
        )
        parser.add_argument(
            "--inter-mixup-beta",
            default=0.5,
            type=float,
            help="the coefficient beta of mixup",
        )
        parser.add_argument(
            "--inter-mixup-prob",
            default=1,
            type=float,
            help="the probability of mixup",
        )
        parser.add_argument(
            "--inter-mixup-ratio",
            default=1,
            type=float,
            help="the ratio of mixup",
        )

        # ########
        # parser.add_argument(
        #     "--dim-alignment",
        #     default=True,
        #     type=bool,
        #     help="whether to align dimention between two features",
        # )
        # parser.add_argument(
        #     "--len-alignment",
        #     default=True,
        #     type=bool,
        #     help="whether to align length between two features",
        # )
        # parser.add_argument(
        #     "--fusion-func",
        #     default="weighted",
        #     type=str,
        #     help="mix function for two features",
        # )
        # ########
        
        pass

    @classmethod
    def build_encoder(cls, args, task=None, embed_tokens=None):
        encoder = S2TTransformerEncoder_Valid_Clean(args, task, embed_tokens)

        if getattr(args, "load_pretrained_encoder_from", None):
            encoder = checkpoint_utils.load_pretrained_component_from_model(
                component=encoder, checkpoint=args.load_pretrained_encoder_from, strict=False
            )
            logger.info(
                f"loaded pretrained encoder from: "
                f"{args.load_pretrained_encoder_from}"
            )

        return encoder

    @classmethod
    def build_decoder(cls, args, task, embed_tokens):

        if getattr(args, "simul", False):
            from examples.simultaneous_translation.models.transformer_monotonic_attention import (
                TransformerMonotonicDecoder,
            )

            decoder = TransformerMonotonicDecoder(args, task.target_dictionary, embed_tokens)
        else:
            decoder = TransformerDecoderScriptable(args, task.target_dictionary, embed_tokens)

        if getattr(args, "load_pretrained_decoder_from", None):
            logger.info(
                f"loaded pretrained decoder from: "
                f"{args.load_pretrained_decoder_from}"
            )
            decoder = checkpoint_utils.load_pretrained_component_from_model(
                component=decoder, checkpoint=args.load_pretrained_decoder_from, strict=False
            )

        return decoder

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

    def get_normalized_probs(
            self,
            net_output: Tuple[Tensor, Optional[Dict[str, List[Optional[Tensor]]]]],
            log_probs: bool,
            sample: Optional[Dict[str, Tensor]] = None,
    ):
        # net_output['encoder_out'] is a (B, T, D) tensor
        lprobs = self.get_normalized_probs_scriptable(net_output, log_probs, sample)
        lprobs.batch_first = True
        return lprobs

    def forward(self, src_tokens, src_lengths, prev_output_tokens, **kwargs):
        """
        The forward method inherited from the base class has a **kwargs
        argument in its input, which is not supported in torchscript. This
        method overwrites the forward method definition without **kwargs.
        """
        encoder_out = self.encoder(src_tokens=src_tokens, src_lengths=src_lengths, **kwargs)
        decoder_out = self.decoder(
            prev_output_tokens=prev_output_tokens, encoder_out=encoder_out
        )
        return decoder_out

class S2TTransformerEncoder_Valid_Clean(FairseqEncoder):
    """Speech-to-text Transformer encoder that consists of input subsampler and
    Transformer encoder."""

    def __init__(self, args, task=None, embed_tokens=None):
        super().__init__(None)

        dim = args.encoder_embed_dim
        self.dropout_module = FairseqDropout(
            p=args.dropout, module_name=self.__class__.__name__
        )
        self.embed_scale = math.sqrt(dim)
        if args.encoder_no_scale_embedding:
            self.embed_scale = 1.0
        self.padding_idx = 1

        self.use_audio_encoder_fbank_feature = args.use_audio_encoder_fbank_feature
        self.use_audio_encoder_unit_feature = args.use_audio_encoder_unit_feature

        self.pre_down_sample_fusion = args.pre_down_sample_fusion
        self.hubert_down_sampling = args.hubert_down_sampling
        if self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            my_args = copy.deepcopy(args)
            my_args.subsampling_layers = 1
            self.subsample = subsampling(my_args)
            self.sec_subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="glu"
                )
        else:
            self.subsample = subsampling(args)

        # self.subsample = subsampling(args)
        self.encoder_embed_linear = getattr(args, "encoder_embed_linear", False)
        self.encoder_embed_norm = getattr(args, "encoder_embed_norm", False)
        if self.encoder_embed_linear:
            self.linear = nn.Linear(dim, dim)
        if self.encoder_embed_norm:
            self.embed_ln = LayerNorm(dim)

        self.attn_type = getattr(args, "encoder_attention_type", "selfattn")
        if self.attn_type == "rel_pos":
            self.embed_positions = RelPositionalEncoding(
                args.max_source_positions, args.encoder_embed_dim
            )
        elif self.attn_type in ["rel_selfattn", "rel_pos_legacy"]:
            self.embed_positions = LegacyRelPositionalEncoding(
                args.encoder_embed_dim, args.dropout, args.max_source_positions
            )
        elif self.attn_type == "rope":
            self.embed_positions = None
        else:  # Use absolute positional embedding
            self.embed_positions = PositionalEmbedding(
                args.max_source_positions, args.encoder_embed_dim, self.padding_idx
            )

        self.fusion_after_n_layer_fbank = args.fusion_after_n_layer_fbank
        self.layers = nn.ModuleList(
            [S2TTransformerEncoderLayer(args) for _ in range(args.encoder_layers)]
        )

        if args.encoder_normalize_before:
            self.layer_norm = LayerNorm(dim)
        else:
            self.layer_norm = None

        if args.use_enc_dlcl:
            self.history = DynamicLinearCombination(args, is_encoder=True)
        else:
            self.history = None

        # self.use_ctc = "sate" in args.arch or getattr(args, "ctc_weight", 0) > 0
        self.use_ctc = getattr(args, "ctc_weight", 0) > 0
        if self.use_ctc:
            self.ctc_layer = args.ctc_layer
            self.inter_ctc = True if self.ctc_layer != 0 and self.ctc_layer != args.encoder_layers else False
            if self.inter_ctc:
                logger.info("Intermedia CTC loss in layer %d" % self.ctc_layer)
            self.ctc = CTC(dim,
                           dictionary_size=len(task.source_dictionary),
                           dropout=args.dropout,
                           need_layernorm=True if self.inter_ctc else False)

            if getattr(args, "share_ctc_and_embed", False) and \
                    task.source_dictionary == task.target_dictionary and \
                    embed_tokens is not None and dim == embed_tokens.embedding_dim:
                self.ctc.ctc_projection.weight = embed_tokens.weight

        self.interleaved_ctc_drop_prob = args.interleaved_ctc_drop_prob
        self.share_interleaved_ctc = getattr(args, "share_interleaved_ctc", False)
        self.interleaved_ctc_layers = []
        self.use_inter_ctc = False
        if args.interleaved_ctc_layers is not None:
            self.use_inter_ctc = True
            interleaved_ctc_layers = args.interleaved_ctc_layers.split(",")
            for layer_idx in interleaved_ctc_layers:
                layer_idx = int(layer_idx)
                if layer_idx <= 0:
                    layer_idx += args.encoder_layers
                self.interleaved_ctc_layers.append(layer_idx)

                logger.info("Interleaved CTC loss in layer %d" % layer_idx)

            if not (self.use_ctc and self.share_interleaved_ctc):
                if not self.share_interleaved_ctc:
                    for layer_idx in self.interleaved_ctc_layers:
                        inter_layer_norm = LayerNorm(dim)
                        inter_ctc = CTC(dim,
                                        dictionary_size=len(task.source_dictionary),
                                        dropout=args.dropout,
                                        )
                        setattr(self, "inter_ctc%d" % layer_idx, inter_ctc)
                        setattr(self, "inter_layer_norm%d" % layer_idx, inter_layer_norm)
                else:
                    self.ctc = CTC(dim,
                                   dictionary_size=len(task.source_dictionary),
                                   dropout=args.dropout,
                                   )
                    if getattr(args, "share_ctc_and_embed", False) and \
                            task.source_dictionary == task.target_dictionary and \
                            embed_tokens is not None and dim == embed_tokens.embedding_dim:
                        self.ctc.ctc_projection.weight = embed_tokens.weight

        # mixup
        self.mixup = getattr(args, "inter_mixup", False)
        if self.mixup:
            self.mixup_layer = int(args.inter_mixup_layer)
            self.mixup_prob = float(args.inter_mixup_prob)
            self.mixup_ratio = float(args.inter_mixup_ratio)

            beta = float(args.inter_mixup_beta)
            from torch.distributions import Beta
            self.beta = Beta(torch.Tensor([beta]), torch.Tensor([beta]))
            logger.info("Use mixup in layer %d with beta %.2f, prob %.2f, ratio %.2f." % (
                self.mixup_layer, beta, self.mixup_prob, self.mixup_ratio))

        # gather cosine similarity
        self.gather_cos_sim = getattr(args, "gather_cos_sim", False)
        self.dis = 2
        self.cos_sim = dict()

        # debug the variance
        self.debug_var = False

        self.update_num = 0
        self.curr_temp = 0
        
        ########
        self.save_dict = {}
        self.after_ctc_loss = args.after_ctc_loss
        if self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            self.fusion_function = FeatureFusion_Valid_Clean(args.decoder_embed_dim, args.encoder_embed_dim, all_args=args)
            
        self.pre_down_sample_once = args.pre_down_sample_once
        ########

    def set_num_updates(self, num_updates):
        super().set_num_updates(num_updates)
        self.update_num = num_updates

    def set_ctc_infer(self, ctc_infer, post_process, src_dict=None, tgt_dict=None, path=None):
        if hasattr(self, "ctc"):
            assert src_dict is not None
            self.ctc.set_infer(ctc_infer, post_process, src_dict,
                               path=path + ".ctc" if path is not None else None)

    def ctc_valid(self, lprobs, targets, input_lengths,
                  dictionary, lang="source"):
        if hasattr(self, "ctc"):
            return self.ctc.valid(lprobs, targets, input_lengths,
                                  dictionary)

        logger.error("No ctc module in textual encoder")

    def set_debug_var(self, debug_var_flag):
        self.debug_var = debug_var_flag

    @staticmethod
    def pooling_ratio():
        return 4

    def add_to_dict(self, x, dis, idx):
        sim = 0
        seq_len = x.size(0)
        cos = nn.CosineSimilarity(dim=-1, eps=1e-6)
        for i in range(dis, seq_len - dis):
            a = x[i, :, :]
            for j in range(-dis, dis + 1):
                if j == 0:
                    continue
                b = x[i + j, :, :]
                sim_j = cos(a, b).mean()
                sim += sim_j
        sim = sim / 2 / dis / (seq_len - 2 * dis)

        if idx not in self.cos_sim:
            self.cos_sim[idx] = []
        self.cos_sim[idx].append(float(sim))

    def apply_mixup(self, x, encoder_padding_mask):
        batch = x.size(1)
        indices = np.random.permutation(batch)
        if self.mixup_ratio == 1:
            if len(indices) % 2 != 0:
                indices = np.append(indices, (indices[-1]))
            idx1 = indices[0::2]
            idx2 = indices[1::2]

        else:
            mix_size = int(max(2, batch * self.mixup_ratio // 2 * 2))
            mix_indices = indices[: mix_size]
            idx1 = np.append(mix_indices[0::2], (indices[mix_size:]))
            idx2 = np.append(mix_indices[1::2], (indices[mix_size:]))

        idx1 = torch.from_numpy(idx1).to(x.device)
        idx2 = torch.from_numpy(idx2).to(x.device)

        x1 = x[:, idx1]
        x2 = x[:, idx2]

        coef = self.beta.sample().to(x.device).type_as(x)
        x = (coef * x1 + (1 - coef) * x2)

        pad1 = encoder_padding_mask[idx1]
        pad2 = encoder_padding_mask[idx2]
        encoder_padding_mask = pad1 & pad2
        input_lengths = (~encoder_padding_mask).sum(-1)

        mixup = {
            "ratio": self.mixup_ratio,
            "coef": coef,
            "index1": idx1,
            "index2": idx2,
        }
        return x, encoder_padding_mask, input_lengths, mixup

    def show_debug(self, x, text=None):
        if not self.debug_var:
            return
        if text:
            logger.info("--- Variance of %s: %f." % (text, x.var()))
        else:
            logger.info("--- Variance: %f." % (x.var()))

    def forward(self, src_tokens, unit, unit_padding_mask, ctc_logit_unit, unit_lengths, src_lengths=None, **kwargs):
        
        ########
        my_kwargs = kwargs["my_kwargs"]
        inter_ctc_layer = my_kwargs["inter_ctc_layer"]
        now_layer_id = 0
        fbank_midlayer_ctc_logit = None
        midlayer_ctc_logit = None
        fusion_param = None

        # if True:
        #     unit_max = torch.max(unit).item()
        #     unit_min = torch.min(unit).item()
        #     unit = (unit_max - unit_min) * torch.rand_like(unit) + unit_min

        layer_idx = -1
        mixup = None

        if self.history is not None:
            self.history.clean()

        # (B, T, D) -> (T, B, D)
        x = src_tokens.transpose(0, 1)
        input_lengths = src_lengths

        # self.show_debug(x, "input x")
        # # gather cosine similarity
        # cos_sim_idx = -1
        # dis = self.dis
        # if self.gather_cos_sim:
        #     self.add_to_dict(x, dis, cos_sim_idx)

        # if self.training and self.mixup and layer_idx == self.mixup_layer:
        #     if torch.rand(1) < self.mixup_prob:
        #         encoder_padding_mask = lengths_to_padding_mask(input_lengths)
        #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

        # down-sampling
        x, input_lengths = self.subsample(x, input_lengths)

        if self.use_audio_encoder_unit_feature:
            try:
                assert all([input_lengths[i] == unit_lengths[i] for i in range(len(input_lengths))])
            except:
                print(f"Src lengths: {input_lengths}\nUnit lengths: {unit_lengths}")

        if self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            if self.fusion_after_n_layer_fbank == now_layer_id:
                encoder_padding_mask = lengths_to_padding_mask(input_lengths)
                x, fusion_padding_mask, fusion_param = self.fusion_function(
                x, unit,
                encoder_padding_mask, unit_padding_mask, **kwargs)
            x, input_lengths = self.sec_subsample(x, input_lengths)
        self.show_debug(x, "x after subsampling")

        encoder_padding_mask = lengths_to_padding_mask(input_lengths)
        if encoder_padding_mask is not None:
            x = x * (1 - encoder_padding_mask.transpose(0, 1).unsqueeze(-1).type_as(x))

        if self.encoder_embed_norm:
            x = self.embed_ln(x)
            self.show_debug(x, "x after embed norm")

        # embedding scaling
        x = self.embed_scale * x
        self.show_debug(x, "x after scale")

        # position embedding
        if self.attn_type in ["rel_pos", "rel_pos_legacy", "rel_selfattn"]:
            positions = self.embed_positions(x)

        elif self.attn_type == "rope":
            positions = None

        else:
            positions = self.embed_positions(encoder_padding_mask).transpose(0, 1)
            x += positions
            positions = None
        self.show_debug(x, "x after position embedding")

        if self.fusion_after_n_layer_fbank == now_layer_id and not self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            x_ori = x.clone().detach()
            x, encoder_padding_mask, fusion_param = self.fusion_function(
            x, unit,
            encoder_padding_mask, unit_padding_mask, **kwargs)
            
            # x = x # fusion
            # x = x_ori # fbank
            # x = unit # fusion
        ########

        if self.encoder_embed_linear:
            x = self.linear(x)
            self.show_debug(x, "x after embed linear")

        x = self.dropout_module(x)

        # add emb into history
        if self.history is not None:
            self.history.push(x)

        # # gather cosine similarity
        # cos_sim_idx = (cos_sim_idx + 10) // 10 * 10 - 1
        # if self.gather_cos_sim:
        #     cos_sim_idx += 1
        #     self.add_to_dict(x, dis, cos_sim_idx)

        layer_idx += 1
        ctc_logit = None
        interleaved_ctc_logits = []

        # if self.training and self.mixup and layer_idx == self.mixup_layer:
        #     if torch.rand(1) < self.mixup_prob:
        #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

        # if self.fusion_after_n_layer_fbank == now_layer_id and not self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
        #     x, encoder_padding_mask, fusion_param = self.fusion_function(
        #     x, unit,
        #     encoder_padding_mask, unit_padding_mask, **kwargs)

        self.show_debug(x, "x before encoding")
        for layer in self.layers:
            now_layer_id += 1
            if self.history is not None:
                x = self.history.pop()

            # encoder layer
            # x = layer(x, encoder_padding_mask, pos_emb=positions)
            
            #######
            x = layer(x, encoder_padding_mask, pos_emb=positions, **kwargs)
            #######

            layer_idx += 1
            self.show_debug(x, "x after layer %d" % layer_idx)

            # if self.training and self.mixup and layer_idx == self.mixup_layer:
            #     if torch.rand(1) < self.mixup_prob:
            #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

            if self.use_ctc and self.fusion_after_n_layer_fbank == now_layer_id:
                fbank_midlayer_ctc_logit = self.ctc(x.clone(), encoder_padding_mask, "Source Layer %d" % layer_idx)
            if self.fusion_after_n_layer_fbank == now_layer_id and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
                x, encoder_padding_mask, fusion_param = self.fusion_function(
                x, unit,
                encoder_padding_mask, unit_padding_mask, **kwargs)

            if self.use_ctc and inter_ctc_layer == now_layer_id:
                midlayer_ctc_logit = self.ctc(x.clone(), encoder_padding_mask, "Source Layer %d" % layer_idx)

            # # interleaved CTC
            # if layer_idx in self.interleaved_ctc_layers:
            #     if self.interleaved_ctc_drop_prob > 0:
            #         p = torch.rand(1).uniform_()
            #         if p < self.interleaved_ctc_drop_prob:
            #             break

            #     if self.share_interleaved_ctc:
            #         inter_ctc = self.ctc
            #         layer_norm = self.layer_norm
            #     else:
            #         inter_ctc = getattr(self, "inter_ctc%d" % layer_idx)
            #         layer_norm = getattr(self, "inter_layer_norm%d" % layer_idx)

            #     norm_x = layer_norm(x)
            #     logit = inter_ctc(norm_x, encoder_padding_mask, "Source Layer %d" % layer_idx)
            #     interleaved_ctc_logits.append(logit)

            # # gather cosine similarity
            # if self.gather_cos_sim:
            #     cos_sim_idx += 1
            #     self.add_to_dict(x, dis, cos_sim_idx)

            if self.history is not None:
                self.history.push(x)

        if self.history is not None:
            x = self.history.pop()

        self.show_debug(x, "x after encoding")
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        self.show_debug(x, "x after encoding layer norm")

        if self.use_ctc and ctc_logit is None:
            ctc_logit = self.ctc(x, encoder_padding_mask, "Source output", is_top=True)
            self.show_debug(x, "x after ctc")

        if self.use_audio_encoder_unit_feature:
            if self.after_ctc_loss == "both":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit + ctc_logit
            elif self.after_ctc_loss == "all":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit + midlayer_ctc_logit + ctc_logit
            elif self.after_ctc_loss == "before_fusion":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit
            elif self.after_ctc_loss == "after_fusion":
                final_ctc_logit = ctc_logit
            elif self.after_ctc_loss == "after_two_ctc":
                final_ctc_logit = ctc_logit + midlayer_ctc_logit
            elif self.after_ctc_loss == "only_mid":
                final_ctc_logit = midlayer_ctc_logit
            elif self.after_ctc_loss == "None":
                final_ctc_logit = None
        elif self.use_audio_encoder_fbank_feature:
            if self.after_ctc_loss == "before_fusion":
                final_ctc_logit = ctc_logit
        else:
            if self.after_ctc_loss == "before_fusion":
                final_ctc_logit = fbank_midlayer_ctc_logit
            elif self.after_ctc_loss == "after_fusion":
                final_ctc_logit = ctc_logit
            elif self.after_ctc_loss == "after_two_ctc":
                final_ctc_logit = ctc_logit + midlayer_ctc_logit
            elif self.after_ctc_loss == "only_mid":
                final_ctc_logit = midlayer_ctc_logit

        return {
            "encoder_out": [x],  # T x B x C
            "ctc_logit": [] if final_ctc_logit is None else [fbank_midlayer_ctc_logit, ctc_logit_unit, midlayer_ctc_logit, ctc_logit, final_ctc_logit],  # T x B x C
            "interleaved_ctc_logits": interleaved_ctc_logits,  # T x B x C
            "encoder_padding_mask": [encoder_padding_mask],  # B x T
            # "oracle": [oracle, oracle_mask, force_emit],
            "mixup": mixup,
            "encoder_embedding": [],  # B x T x C
            "encoder_states": [],  # List[T x B x C]
            "src_tokens": [],
            "src_lengths": [],
            "fusion_param": [fusion_param],
        }

    def reorder_encoder_out(self, encoder_out, new_order):
        new_encoder_out = (
            [] if len(encoder_out["encoder_out"]) == 0
            else [x.index_select(1, new_order) for x in encoder_out["encoder_out"]]
        )

        new_ctc_logit = (
            [] if len(encoder_out["ctc_logit"]) == 0
            else [x.index_select(1, new_order) for x in encoder_out["ctc_logit"] if x is not None]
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
            "ctc_logit": new_ctc_logit,  # T x B x C
            "encoder_padding_mask": new_encoder_padding_mask,  # B x T
            "encoder_embedding": new_encoder_embedding,  # B x T x C
            "encoder_states": encoder_states,  # List[T x B x C]
            "src_tokens": [],  # B x T
            "src_lengths": [],  # B x 1
        }

class S2TTransformerEncoder_Valid_Clean_Drop(FairseqEncoder):
    """Speech-to-text Transformer encoder that consists of input subsampler and
    Transformer encoder."""

    def __init__(self, args, task=None, embed_tokens=None):
        super().__init__(None)

        dim = args.encoder_embed_dim
        self.dropout_module = FairseqDropout(
            p=args.dropout, module_name=self.__class__.__name__
        )
        self.embed_scale = math.sqrt(dim)
        if args.encoder_no_scale_embedding:
            self.embed_scale = 1.0
        self.padding_idx = 1

        self.use_audio_encoder_fbank_feature = args.use_audio_encoder_fbank_feature
        self.use_audio_encoder_unit_feature = args.use_audio_encoder_unit_feature

        self.pre_down_sample_fusion = args.pre_down_sample_fusion
        self.hubert_down_sampling = args.hubert_down_sampling
        if self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            my_args = copy.deepcopy(args)
            my_args.subsampling_layers = 1
            self.subsample = subsampling(my_args)
            self.sec_subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="glu"
                )
        else:
            self.subsample = subsampling(args)

        # self.subsample = subsampling(args)
        self.encoder_embed_linear = getattr(args, "encoder_embed_linear", False)
        self.encoder_embed_norm = getattr(args, "encoder_embed_norm", False)
        if self.encoder_embed_linear:
            self.linear = nn.Linear(dim, dim)
        if self.encoder_embed_norm:
            self.embed_ln = LayerNorm(dim)

        self.attn_type = getattr(args, "encoder_attention_type", "selfattn")
        if self.attn_type == "rel_pos":
            self.embed_positions = RelPositionalEncoding(
                args.max_source_positions, args.encoder_embed_dim
            )
        elif self.attn_type in ["rel_selfattn", "rel_pos_legacy"]:
            self.embed_positions = LegacyRelPositionalEncoding(
                args.encoder_embed_dim, args.dropout, args.max_source_positions
            )
        elif self.attn_type == "rope":
            self.embed_positions = None
        else:  # Use absolute positional embedding
            self.embed_positions = PositionalEmbedding(
                args.max_source_positions, args.encoder_embed_dim, self.padding_idx
            )

        self.fusion_after_n_layer_fbank = args.fusion_after_n_layer_fbank
        self.layers = nn.ModuleList(
            [S2TTransformerEncoderLayer(args) for _ in range(args.encoder_layers)]
        )

        if args.encoder_normalize_before:
            self.layer_norm = LayerNorm(dim)
        else:
            self.layer_norm = None

        if args.use_enc_dlcl:
            self.history = DynamicLinearCombination(args, is_encoder=True)
        else:
            self.history = None

        # self.use_ctc = "sate" in args.arch or getattr(args, "ctc_weight", 0) > 0
        self.use_ctc = getattr(args, "ctc_weight", 0) > 0
        if self.use_ctc:
            self.ctc_layer = args.ctc_layer
            self.inter_ctc = True if self.ctc_layer != 0 and self.ctc_layer != args.encoder_layers else False
            if self.inter_ctc:
                logger.info("Intermedia CTC loss in layer %d" % self.ctc_layer)
            self.ctc = CTC(dim,
                           dictionary_size=len(task.source_dictionary),
                           dropout=args.dropout,
                           need_layernorm=True if self.inter_ctc else False)

            if getattr(args, "share_ctc_and_embed", False) and \
                    task.source_dictionary == task.target_dictionary and \
                    embed_tokens is not None and dim == embed_tokens.embedding_dim:
                self.ctc.ctc_projection.weight = embed_tokens.weight

        self.interleaved_ctc_drop_prob = args.interleaved_ctc_drop_prob
        self.share_interleaved_ctc = getattr(args, "share_interleaved_ctc", False)
        self.interleaved_ctc_layers = []
        self.use_inter_ctc = False
        if args.interleaved_ctc_layers is not None:
            self.use_inter_ctc = True
            interleaved_ctc_layers = args.interleaved_ctc_layers.split(",")
            for layer_idx in interleaved_ctc_layers:
                layer_idx = int(layer_idx)
                if layer_idx <= 0:
                    layer_idx += args.encoder_layers
                self.interleaved_ctc_layers.append(layer_idx)

                logger.info("Interleaved CTC loss in layer %d" % layer_idx)

            if not (self.use_ctc and self.share_interleaved_ctc):
                if not self.share_interleaved_ctc:
                    for layer_idx in self.interleaved_ctc_layers:
                        inter_layer_norm = LayerNorm(dim)
                        inter_ctc = CTC(dim,
                                        dictionary_size=len(task.source_dictionary),
                                        dropout=args.dropout,
                                        )
                        setattr(self, "inter_ctc%d" % layer_idx, inter_ctc)
                        setattr(self, "inter_layer_norm%d" % layer_idx, inter_layer_norm)
                else:
                    self.ctc = CTC(dim,
                                   dictionary_size=len(task.source_dictionary),
                                   dropout=args.dropout,
                                   )
                    if getattr(args, "share_ctc_and_embed", False) and \
                            task.source_dictionary == task.target_dictionary and \
                            embed_tokens is not None and dim == embed_tokens.embedding_dim:
                        self.ctc.ctc_projection.weight = embed_tokens.weight

        # mixup
        self.mixup = getattr(args, "inter_mixup", False)
        if self.mixup:
            self.mixup_layer = int(args.inter_mixup_layer)
            self.mixup_prob = float(args.inter_mixup_prob)
            self.mixup_ratio = float(args.inter_mixup_ratio)

            beta = float(args.inter_mixup_beta)
            from torch.distributions import Beta
            self.beta = Beta(torch.Tensor([beta]), torch.Tensor([beta]))
            logger.info("Use mixup in layer %d with beta %.2f, prob %.2f, ratio %.2f." % (
                self.mixup_layer, beta, self.mixup_prob, self.mixup_ratio))

        # gather cosine similarity
        self.gather_cos_sim = getattr(args, "gather_cos_sim", False)
        self.dis = 2
        self.cos_sim = dict()

        # debug the variance
        self.debug_var = False

        self.update_num = 0
        self.curr_temp = 0
        
        ########
        self.save_dict = {}
        self.after_ctc_loss = args.after_ctc_loss
        if self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            self.fusion_function = FeatureFusion_Valid_Clean(args.decoder_embed_dim, args.encoder_embed_dim, all_args=args)
        ########

    def set_num_updates(self, num_updates):
        super().set_num_updates(num_updates)
        self.update_num = num_updates

    def set_ctc_infer(self, ctc_infer, post_process, src_dict=None, tgt_dict=None, path=None):
        if hasattr(self, "ctc"):
            assert src_dict is not None
            self.ctc.set_infer(ctc_infer, post_process, src_dict,
                               path=path + ".ctc" if path is not None else None)

    def ctc_valid(self, lprobs, targets, input_lengths,
                  dictionary, lang="source"):
        if hasattr(self, "ctc"):
            return self.ctc.valid(lprobs, targets, input_lengths,
                                  dictionary)

        logger.error("No ctc module in textual encoder")

    def set_debug_var(self, debug_var_flag):
        self.debug_var = debug_var_flag

    @staticmethod
    def pooling_ratio():
        return 4

    def add_to_dict(self, x, dis, idx):
        sim = 0
        seq_len = x.size(0)
        cos = nn.CosineSimilarity(dim=-1, eps=1e-6)
        for i in range(dis, seq_len - dis):
            a = x[i, :, :]
            for j in range(-dis, dis + 1):
                if j == 0:
                    continue
                b = x[i + j, :, :]
                sim_j = cos(a, b).mean()
                sim += sim_j
        sim = sim / 2 / dis / (seq_len - 2 * dis)

        if idx not in self.cos_sim:
            self.cos_sim[idx] = []
        self.cos_sim[idx].append(float(sim))

    def apply_mixup(self, x, encoder_padding_mask):
        batch = x.size(1)
        indices = np.random.permutation(batch)
        if self.mixup_ratio == 1:
            if len(indices) % 2 != 0:
                indices = np.append(indices, (indices[-1]))
            idx1 = indices[0::2]
            idx2 = indices[1::2]

        else:
            mix_size = int(max(2, batch * self.mixup_ratio // 2 * 2))
            mix_indices = indices[: mix_size]
            idx1 = np.append(mix_indices[0::2], (indices[mix_size:]))
            idx2 = np.append(mix_indices[1::2], (indices[mix_size:]))

        idx1 = torch.from_numpy(idx1).to(x.device)
        idx2 = torch.from_numpy(idx2).to(x.device)

        x1 = x[:, idx1]
        x2 = x[:, idx2]

        coef = self.beta.sample().to(x.device).type_as(x)
        x = (coef * x1 + (1 - coef) * x2)

        pad1 = encoder_padding_mask[idx1]
        pad2 = encoder_padding_mask[idx2]
        encoder_padding_mask = pad1 & pad2
        input_lengths = (~encoder_padding_mask).sum(-1)

        mixup = {
            "ratio": self.mixup_ratio,
            "coef": coef,
            "index1": idx1,
            "index2": idx2,
        }
        return x, encoder_padding_mask, input_lengths, mixup

    def show_debug(self, x, text=None):
        if not self.debug_var:
            return
        if text:
            logger.info("--- Variance of %s: %f." % (text, x.var()))
        else:
            logger.info("--- Variance: %f." % (x.var()))

    def forward(self, src_tokens, unit, unit_padding_mask, ctc_logit_unit, unit_lengths, src_lengths=None, **kwargs):
        
        ########
        my_kwargs = kwargs["my_kwargs"]
        inter_ctc_layer = my_kwargs["inter_ctc_layer"]
        pnet_drop_value = my_kwargs["pnet_drop_value"]
        pnet_drop_mode = my_kwargs["pnet_drop_mode"]
        rand_number = torch.clamp(torch.rand(1) * 1.1, min=0, max=1)
        use_unit_attn = 0
        use_fbank_attn = 0
        use_add_fbank_unit_attn = 0
        now_layer_id = 0
        fbank_midlayer_ctc_logit = None
        midlayer_ctc_logit = None

        layer_idx = -1
        mixup = None

        if self.history is not None:
            self.history.clean()

        # (B, T, D) -> (T, B, D)
        x = src_tokens.transpose(0, 1)
        input_lengths = src_lengths

        # self.show_debug(x, "input x")
        # # gather cosine similarity
        # cos_sim_idx = -1
        # dis = self.dis
        # if self.gather_cos_sim:
        #     self.add_to_dict(x, dis, cos_sim_idx)

        # if self.training and self.mixup and layer_idx == self.mixup_layer:
        #     if torch.rand(1) < self.mixup_prob:
        #         encoder_padding_mask = lengths_to_padding_mask(input_lengths)
        #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

        # down-sampling
        x, input_lengths = self.subsample(x, input_lengths)

        if self.use_audio_encoder_unit_feature:
            try:
                assert all([input_lengths[i] == unit_lengths[i] for i in range(len(input_lengths))])
            except:
                print(f"Src lengths: {input_lengths}\nUnit lengths: {unit_lengths}")

        if self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            if self.fusion_after_n_layer_fbank == now_layer_id:
                encoder_padding_mask = lengths_to_padding_mask(input_lengths)
                x_fusion, fusion_padding_mask, fusion_param = self.fusion_function(
                x, unit,
                encoder_padding_mask, unit_padding_mask, **kwargs)
                if pnet_drop_mode == "newcode_drop_paper" and self.training:
                    if rand_number < pnet_drop_value / 2:
                        use_unit_attn = 1
                    if rand_number > 1 - pnet_drop_value / 2:
                        use_fbank_attn = 1
                    if pnet_drop_value / 2 <= rand_number <= 1 - pnet_drop_value / 2:
                        use_add_fbank_unit_attn = 1
                    x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
                else:
                    x = x_fusion
            x, input_lengths = self.sec_subsample(x, input_lengths)
        self.show_debug(x, "x after subsampling")

        encoder_padding_mask = lengths_to_padding_mask(input_lengths)
        if encoder_padding_mask is not None:
            x = x * (1 - encoder_padding_mask.transpose(0, 1).unsqueeze(-1).type_as(x))

        if self.encoder_embed_norm:
            x = self.embed_ln(x)
            self.show_debug(x, "x after embed norm")

        # embedding scaling
        x = self.embed_scale * x
        self.show_debug(x, "x after scale")

        # position embedding
        if self.attn_type in ["rel_pos", "rel_pos_legacy", "rel_selfattn"]:
            positions = self.embed_positions(x)

        elif self.attn_type == "rope":
            positions = None

        else:
            positions = self.embed_positions(encoder_padding_mask).transpose(0, 1)
            x += positions
            positions = None
        self.show_debug(x, "x after position embedding")

        if self.fusion_after_n_layer_fbank == now_layer_id and not self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            x_fusion, encoder_padding_mask, fusion_param = self.fusion_function(
            x, unit,
            encoder_padding_mask, unit_padding_mask, **kwargs)
            if pnet_drop_mode == "newcode_drop_paper" and self.training:
                if rand_number < pnet_drop_value / 2:
                    use_unit_attn = 1
                if rand_number > 1 - pnet_drop_value / 2:
                    use_fbank_attn = 1
                if pnet_drop_value / 2 <= rand_number <= 1 - pnet_drop_value / 2:
                    use_add_fbank_unit_attn = 1
                x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
            else:
                x = x_fusion
        ########

        if self.encoder_embed_linear:
            x = self.linear(x)
            self.show_debug(x, "x after embed linear")

        x = self.dropout_module(x)

        # add emb into history
        if self.history is not None:
            self.history.push(x)

        # # gather cosine similarity
        # cos_sim_idx = (cos_sim_idx + 10) // 10 * 10 - 1
        # if self.gather_cos_sim:
        #     cos_sim_idx += 1
        #     self.add_to_dict(x, dis, cos_sim_idx)

        layer_idx += 1
        ctc_logit = None
        interleaved_ctc_logits = []

        # if self.training and self.mixup and layer_idx == self.mixup_layer:
        #     if torch.rand(1) < self.mixup_prob:
        #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

        # if self.fusion_after_n_layer_fbank == now_layer_id and not self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
        #     x_fusion, encoder_padding_mask, fusion_param = self.fusion_function(
        #     x, unit,
        #     encoder_padding_mask, unit_padding_mask, **kwargs)
        #     if  pnet_drop_mode == "newcode_drop_paper" and self.training:
        #         if rand_number < pnet_drop_value / 2:
        #             use_unit_attn = 1
        #         if rand_number > 1 - pnet_drop_value / 2:
        #             use_fbank_attn = 1
        #         if pnet_drop_value / 2 <= rand_number <= 1 - pnet_drop_value / 2:
        #             use_add_fbank_unit_attn = 1
        #         x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        #     else:
        #         x = x_fusion

        self.show_debug(x, "x before encoding")
        for layer in self.layers:
            now_layer_id += 1
            if self.history is not None:
                x = self.history.pop()

            # encoder layer
            # x = layer(x, encoder_padding_mask, pos_emb=positions)
            
            #######
            x = layer(x, encoder_padding_mask, pos_emb=positions, **kwargs)
            #######

            layer_idx += 1
            self.show_debug(x, "x after layer %d" % layer_idx)

            # if self.training and self.mixup and layer_idx == self.mixup_layer:
            #     if torch.rand(1) < self.mixup_prob:
            #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

            if self.use_ctc and self.fusion_after_n_layer_fbank == now_layer_id:
                fbank_midlayer_ctc_logit = self.ctc(x.clone(), encoder_padding_mask, "Source Layer %d" % layer_idx)

            if self.fusion_after_n_layer_fbank == now_layer_id and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
                x_fusion, encoder_padding_mask, fusion_param = self.fusion_function(
                x, unit,
                encoder_padding_mask, unit_padding_mask, **kwargs)
                if pnet_drop_mode == "newcode_drop_paper" and self.training:
                    if rand_number < pnet_drop_value / 2:
                        use_unit_attn = 1
                    if rand_number > 1 - pnet_drop_value / 2:
                        use_fbank_attn = 1
                    if pnet_drop_value / 2 <= rand_number <= 1 - pnet_drop_value / 2:
                        use_add_fbank_unit_attn = 1
                    x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
                else:
                    x = x_fusion

            if self.use_ctc and inter_ctc_layer == now_layer_id:
                midlayer_ctc_logit = self.ctc(x.clone(), encoder_padding_mask, "Source Layer %d" % layer_idx)

            # # interleaved CTC
            # if layer_idx in self.interleaved_ctc_layers:
            #     if self.interleaved_ctc_drop_prob > 0:
            #         p = torch.rand(1).uniform_()
            #         if p < self.interleaved_ctc_drop_prob:
            #             break

            #     if self.share_interleaved_ctc:
            #         inter_ctc = self.ctc
            #         layer_norm = self.layer_norm
            #     else:
            #         inter_ctc = getattr(self, "inter_ctc%d" % layer_idx)
            #         layer_norm = getattr(self, "inter_layer_norm%d" % layer_idx)

            #     norm_x = layer_norm(x)
            #     logit = inter_ctc(norm_x, encoder_padding_mask, "Source Layer %d" % layer_idx)
            #     interleaved_ctc_logits.append(logit)

            # # gather cosine similarity
            # if self.gather_cos_sim:
            #     cos_sim_idx += 1
            #     self.add_to_dict(x, dis, cos_sim_idx)

            if self.history is not None:
                self.history.push(x)

        if self.history is not None:
            x = self.history.pop()

        self.show_debug(x, "x after encoding")
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        self.show_debug(x, "x after encoding layer norm")

        if self.use_ctc and ctc_logit is None:
            ctc_logit = self.ctc(x, encoder_padding_mask, "Source output", is_top=True)
            self.show_debug(x, "x after ctc")

        if self.use_audio_encoder_unit_feature:
            if self.after_ctc_loss == "both":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit + ctc_logit
            elif self.after_ctc_loss == "all":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit + midlayer_ctc_logit + ctc_logit
            elif self.after_ctc_loss == "before_fusion":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit
            elif self.after_ctc_loss == "after_fusion":
                final_ctc_logit = ctc_logit
            elif self.after_ctc_loss == "after_two_ctc":
                final_ctc_logit = ctc_logit + midlayer_ctc_logit
            elif self.after_ctc_loss == "only_mid":
                final_ctc_logit = midlayer_ctc_logit
            elif self.after_ctc_loss == "None":
                final_ctc_logit = None
        else:
            if self.after_ctc_loss == "before_fusion":
                final_ctc_logit = fbank_midlayer_ctc_logit
            elif self.after_ctc_loss == "after_fusion":
                final_ctc_logit = ctc_logit
            elif self.after_ctc_loss == "after_two_ctc":
                final_ctc_logit = ctc_logit + midlayer_ctc_logit
            elif self.after_ctc_loss == "only_mid":
                final_ctc_logit = midlayer_ctc_logit

        return {
            "encoder_out": [x],  # T x B x C
            "ctc_logit": [] if final_ctc_logit is None else [fbank_midlayer_ctc_logit, ctc_logit_unit, midlayer_ctc_logit, ctc_logit, final_ctc_logit],  # T x B x C
            "interleaved_ctc_logits": interleaved_ctc_logits,  # T x B x C
            "encoder_padding_mask": [encoder_padding_mask],  # B x T
            # "oracle": [oracle, oracle_mask, force_emit],
            "mixup": mixup,
            "encoder_embedding": [],  # B x T x C
            "encoder_states": [],  # List[T x B x C]
            "src_tokens": [],
            "src_lengths": [],
            "fusion_param": [fusion_param],
        }

    def reorder_encoder_out(self, encoder_out, new_order):
        new_encoder_out = (
            [] if len(encoder_out["encoder_out"]) == 0
            else [x.index_select(1, new_order) for x in encoder_out["encoder_out"]]
        )

        new_ctc_logit = (
            [] if len(encoder_out["ctc_logit"]) == 0
            else [x.index_select(1, new_order) for x in encoder_out["ctc_logit"] if x is not None]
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
            "ctc_logit": new_ctc_logit,  # T x B x C
            "encoder_padding_mask": new_encoder_padding_mask,  # B x T
            "encoder_embedding": new_encoder_embedding,  # B x T x C
            "encoder_states": encoder_states,  # List[T x B x C]
            "src_tokens": [],  # B x T
            "src_lengths": [],  # B x 1
        }

class S2TTransformerEncoder_Valid_Clean_Drop_Stage(FairseqEncoder):
    """Speech-to-text Transformer encoder that consists of input subsampler and
    Transformer encoder."""

    def __init__(self, args, task=None, embed_tokens=None):
        super().__init__(None)

        dim = args.encoder_embed_dim
        self.dropout_module = FairseqDropout(
            p=args.dropout, module_name=self.__class__.__name__
        )
        self.embed_scale = math.sqrt(dim)
        if args.encoder_no_scale_embedding:
            self.embed_scale = 1.0
        self.padding_idx = 1

        self.use_audio_encoder_fbank_feature = args.use_audio_encoder_fbank_feature
        self.use_audio_encoder_unit_feature = args.use_audio_encoder_unit_feature

        self.pre_down_sample_fusion = args.pre_down_sample_fusion
        self.hubert_down_sampling = args.hubert_down_sampling
        if self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            my_args = copy.deepcopy(args)
            my_args.subsampling_layers = 1
            self.subsample = subsampling(my_args)
            self.sec_subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="glu"
                )
        else:
            self.subsample = subsampling(args)

        # self.subsample = subsampling(args)
        self.encoder_embed_linear = getattr(args, "encoder_embed_linear", False)
        self.encoder_embed_norm = getattr(args, "encoder_embed_norm", False)
        if self.encoder_embed_linear:
            self.linear = nn.Linear(dim, dim)
        if self.encoder_embed_norm:
            self.embed_ln = LayerNorm(dim)

        self.attn_type = getattr(args, "encoder_attention_type", "selfattn")
        if self.attn_type == "rel_pos":
            self.embed_positions = RelPositionalEncoding(
                args.max_source_positions, args.encoder_embed_dim
            )
        elif self.attn_type in ["rel_selfattn", "rel_pos_legacy"]:
            self.embed_positions = LegacyRelPositionalEncoding(
                args.encoder_embed_dim, args.dropout, args.max_source_positions
            )
        elif self.attn_type == "rope":
            self.embed_positions = None
        else:  # Use absolute positional embedding
            self.embed_positions = PositionalEmbedding(
                args.max_source_positions, args.encoder_embed_dim, self.padding_idx
            )

        self.fusion_after_n_layer_fbank = args.fusion_after_n_layer_fbank
        self.layers = nn.ModuleList(
            [S2TTransformerEncoderLayer(args) for _ in range(args.encoder_layers)]
        )

        if args.encoder_normalize_before:
            self.layer_norm = LayerNorm(dim)
        else:
            self.layer_norm = None

        if args.use_enc_dlcl:
            self.history = DynamicLinearCombination(args, is_encoder=True)
        else:
            self.history = None

        # self.use_ctc = "sate" in args.arch or getattr(args, "ctc_weight", 0) > 0
        self.use_ctc = getattr(args, "ctc_weight", 0) > 0
        if self.use_ctc:
            self.ctc_layer = args.ctc_layer
            self.inter_ctc = True if self.ctc_layer != 0 and self.ctc_layer != args.encoder_layers else False
            if self.inter_ctc:
                logger.info("Intermedia CTC loss in layer %d" % self.ctc_layer)
            self.ctc = CTC(dim,
                           dictionary_size=len(task.source_dictionary),
                           dropout=args.dropout,
                           need_layernorm=True if self.inter_ctc else False)

            if getattr(args, "share_ctc_and_embed", False) and \
                    task.source_dictionary == task.target_dictionary and \
                    embed_tokens is not None and dim == embed_tokens.embedding_dim:
                self.ctc.ctc_projection.weight = embed_tokens.weight

        self.interleaved_ctc_drop_prob = args.interleaved_ctc_drop_prob
        self.share_interleaved_ctc = getattr(args, "share_interleaved_ctc", False)
        self.interleaved_ctc_layers = []
        self.use_inter_ctc = False
        if args.interleaved_ctc_layers is not None:
            self.use_inter_ctc = True
            interleaved_ctc_layers = args.interleaved_ctc_layers.split(",")
            for layer_idx in interleaved_ctc_layers:
                layer_idx = int(layer_idx)
                if layer_idx <= 0:
                    layer_idx += args.encoder_layers
                self.interleaved_ctc_layers.append(layer_idx)

                logger.info("Interleaved CTC loss in layer %d" % layer_idx)

            if not (self.use_ctc and self.share_interleaved_ctc):
                if not self.share_interleaved_ctc:
                    for layer_idx in self.interleaved_ctc_layers:
                        inter_layer_norm = LayerNorm(dim)
                        inter_ctc = CTC(dim,
                                        dictionary_size=len(task.source_dictionary),
                                        dropout=args.dropout,
                                        )
                        setattr(self, "inter_ctc%d" % layer_idx, inter_ctc)
                        setattr(self, "inter_layer_norm%d" % layer_idx, inter_layer_norm)
                else:
                    self.ctc = CTC(dim,
                                   dictionary_size=len(task.source_dictionary),
                                   dropout=args.dropout,
                                   )
                    if getattr(args, "share_ctc_and_embed", False) and \
                            task.source_dictionary == task.target_dictionary and \
                            embed_tokens is not None and dim == embed_tokens.embedding_dim:
                        self.ctc.ctc_projection.weight = embed_tokens.weight

        # mixup
        self.mixup = getattr(args, "inter_mixup", False)
        if self.mixup:
            self.mixup_layer = int(args.inter_mixup_layer)
            self.mixup_prob = float(args.inter_mixup_prob)
            self.mixup_ratio = float(args.inter_mixup_ratio)

            beta = float(args.inter_mixup_beta)
            from torch.distributions import Beta
            self.beta = Beta(torch.Tensor([beta]), torch.Tensor([beta]))
            logger.info("Use mixup in layer %d with beta %.2f, prob %.2f, ratio %.2f." % (
                self.mixup_layer, beta, self.mixup_prob, self.mixup_ratio))

        # gather cosine similarity
        self.gather_cos_sim = getattr(args, "gather_cos_sim", False)
        self.dis = 2
        self.cos_sim = dict()

        # debug the variance
        self.debug_var = False

        self.update_num = 0
        self.curr_temp = 0
        
        ########
        self.save_dict = {}
        self.after_ctc_loss = args.after_ctc_loss
        if self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            self.fusion_function = FeatureFusion_Valid_Clean(args.decoder_embed_dim, args.encoder_embed_dim, all_args=args)
        self.begin_fusion_epoch = args.begin_fusion_epoch
        
        self.rand_tensor_replace_unit = args.rand_tensor_replace_unit
        
        self.branch_cat = nn.Linear(args.encoder_embed_dim * 3, args.encoder_embed_dim)
        self.cp_flag = nn.Linear(args.encoder_embed_dim * 2, 2)
        self.cp_flag_3 = nn.Linear(args.encoder_embed_dim * 2, 3)
        self.encoder_embed_dim = args.encoder_embed_dim
        
        # self.cp_flag_back = nn.Linear(args.encoder_embed_dim * 2, args.encoder_embed_dim)
        # self.cp_flag_act = nn.ReLU()
        # self.cp_fusion_out = nn.Linear(args.encoder_embed_dim * 2, args.encoder_embed_dim)
        # self.forward_attn = nn.MultiheadAttention(embed_dim=args.encoder_embed_dim, num_heads=args.encoder_attention_heads)
        # self.backward_attn = nn.MultiheadAttention(embed_dim=args.encoder_embed_dim, num_heads=args.encoder_attention_heads)
        
        not_write = True
        if not_write:
            self.output_rand_branch_file = None
        else:
            self.output_rand_branch_file = open(args.save_dir + "/rand_branch_file.txt", "a", encoding="utf-8")
        self.first_stage_2 = True
        self.first_stage_3 = True
        ########

    def set_num_updates(self, num_updates):
        super().set_num_updates(num_updates)
        self.update_num = num_updates

    def set_ctc_infer(self, ctc_infer, post_process, src_dict=None, tgt_dict=None, path=None):
        if hasattr(self, "ctc"):
            assert src_dict is not None
            self.ctc.set_infer(ctc_infer, post_process, src_dict,
                               path=path + ".ctc" if path is not None else None)

    def ctc_valid(self, lprobs, targets, input_lengths,
                  dictionary, lang="source"):
        if hasattr(self, "ctc"):
            return self.ctc.valid(lprobs, targets, input_lengths,
                                  dictionary)

        logger.error("No ctc module in textual encoder")

    def set_debug_var(self, debug_var_flag):
        self.debug_var = debug_var_flag

    @staticmethod
    def pooling_ratio():
        return 4

    def add_to_dict(self, x, dis, idx):
        sim = 0
        seq_len = x.size(0)
        cos = nn.CosineSimilarity(dim=-1, eps=1e-6)
        for i in range(dis, seq_len - dis):
            a = x[i, :, :]
            for j in range(-dis, dis + 1):
                if j == 0:
                    continue
                b = x[i + j, :, :]
                sim_j = cos(a, b).mean()
                sim += sim_j
        sim = sim / 2 / dis / (seq_len - 2 * dis)

        if idx not in self.cos_sim:
            self.cos_sim[idx] = []
        self.cos_sim[idx].append(float(sim))

    def apply_mixup(self, x, encoder_padding_mask):
        batch = x.size(1)
        indices = np.random.permutation(batch)
        if self.mixup_ratio == 1:
            if len(indices) % 2 != 0:
                indices = np.append(indices, (indices[-1]))
            idx1 = indices[0::2]
            idx2 = indices[1::2]

        else:
            mix_size = int(max(2, batch * self.mixup_ratio // 2 * 2))
            mix_indices = indices[: mix_size]
            idx1 = np.append(mix_indices[0::2], (indices[mix_size:]))
            idx2 = np.append(mix_indices[1::2], (indices[mix_size:]))

        idx1 = torch.from_numpy(idx1).to(x.device)
        idx2 = torch.from_numpy(idx2).to(x.device)

        x1 = x[:, idx1]
        x2 = x[:, idx2]

        coef = self.beta.sample().to(x.device).type_as(x)
        x = (coef * x1 + (1 - coef) * x2)

        pad1 = encoder_padding_mask[idx1]
        pad2 = encoder_padding_mask[idx2]
        encoder_padding_mask = pad1 & pad2
        input_lengths = (~encoder_padding_mask).sum(-1)

        mixup = {
            "ratio": self.mixup_ratio,
            "coef": coef,
            "index1": idx1,
            "index2": idx2,
        }
        return x, encoder_padding_mask, input_lengths, mixup

    def show_debug(self, x, text=None):
        if not self.debug_var:
            return
        if text:
            logger.info("--- Variance of %s: %f." % (text, x.var()))
        else:
            logger.info("--- Variance: %f." % (x.var()))

    def forward(self, src_tokens, unit, unit_padding_mask, ctc_logit_unit, unit_lengths, src_lengths=None, **kwargs):
        
        ########
        my_kwargs = kwargs["my_kwargs"]
        inter_ctc_layer = my_kwargs["inter_ctc_layer"]

        # # if self.rand_tensor_replace_unit:
        # if True:
        #     unit_max = torch.max(unit).item()
        #     unit_min = torch.min(unit).item()
        #     unit = (unit_max - unit_min) * torch.rand_like(unit) + unit_min

        # args for drop branch
        my_training_kwargs = my_kwargs["my_training_kwargs"]
        begin_fusion_epoch = my_kwargs["begin_fusion_epoch"]
        do_fusion_flag = False
        if my_training_kwargs is not None:
            now_epoch = my_training_kwargs["now_epoch"]
            if now_epoch > begin_fusion_epoch:
                do_fusion_flag = True
        if not self.training:
            do_fusion_flag = True
        rand_number = torch.clamp(torch.rand(1) * 1.1, min=0, max=1)
        rand_tensor = torch.clamp(torch.rand_like(unit) * 1.1, min=0, max=1)
        rand_tensor = rand_tensor.mean(dim=-1)
        # rand_number = random.random()

        # variable for drop branch
        now_layer_id = 0
        fbank_midlayer_ctc_logit = None
        midlayer_ctc_logit = None
        fusion_param = None
        drop_args = {}
        drop_args["rand_number"] = rand_number
        drop_args["rand_tensor"] = rand_tensor
        if my_training_kwargs is not None:
            drop_args["now_epoch"] = now_epoch

        layer_idx = -1
        mixup = None

        if self.history is not None:
            self.history.clean()

        # (B, T, D) -> (T, B, D)
        x = src_tokens.transpose(0, 1)
        input_lengths = src_lengths

        # self.show_debug(x, "input x")
        # # gather cosine similarity
        # cos_sim_idx = -1
        # dis = self.dis
        # if self.gather_cos_sim:
        #     self.add_to_dict(x, dis, cos_sim_idx)

        # if self.training and self.mixup and layer_idx == self.mixup_layer:
        #     if torch.rand(1) < self.mixup_prob:
        #         encoder_padding_mask = lengths_to_padding_mask(input_lengths)
        #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

        # down-sampling
        x, input_lengths = self.subsample(x, input_lengths)
        
        if self.use_audio_encoder_unit_feature:
            try:
                assert all([input_lengths[i] == unit_lengths[i] for i in range(len(input_lengths))])
            except:
                print(f"Src lengths: {input_lengths}\nUnit lengths: {unit_lengths}")

        if self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature:
            if self.fusion_after_n_layer_fbank == now_layer_id and do_fusion_flag:
                encoder_padding_mask = lengths_to_padding_mask(input_lengths)
                x_fusion, fusion_padding_mask, fusion_param = self.fusion_function(
                x, unit,
                encoder_padding_mask, unit_padding_mask, **kwargs)
                x, mycp_return = self.drop_branch_base_prob(x, x_fusion, unit, encoder_padding_mask, fusion_padding_mask, unit_padding_mask, drop_args, my_kwargs)
            x, input_lengths = self.sec_subsample(x, input_lengths)
        self.show_debug(x, "x after subsampling")

        encoder_padding_mask = lengths_to_padding_mask(input_lengths)
        if encoder_padding_mask is not None:
            x = x * (1 - encoder_padding_mask.transpose(0, 1).unsqueeze(-1).type_as(x))

        if self.encoder_embed_norm:
            x = self.embed_ln(x)
            self.show_debug(x, "x after embed norm")

        # embedding scaling
        x = self.embed_scale * x
        self.show_debug(x, "x after scale")

        # position embedding
        if self.attn_type in ["rel_pos", "rel_pos_legacy", "rel_selfattn"]:
            positions = self.embed_positions(x)

        elif self.attn_type == "rope":
            positions = None

        else:
            positions = self.embed_positions(encoder_padding_mask).transpose(0, 1)
            x += positions
            positions = None
        self.show_debug(x, "x after position embedding")

        if self.fusion_after_n_layer_fbank == now_layer_id and not self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature and do_fusion_flag:
            x_fusion, fusion_padding_mask, fusion_param = self.fusion_function(
            x, unit,
            encoder_padding_mask, unit_padding_mask, **kwargs)
            x, mycp_return = self.drop_branch_base_prob(x, x_fusion, unit, encoder_padding_mask, fusion_padding_mask, unit_padding_mask, drop_args, my_kwargs)
            encoder_padding_mask = fusion_padding_mask
        ########

        if self.encoder_embed_linear:
            x = self.linear(x)
            self.show_debug(x, "x after embed linear")

        x = self.dropout_module(x)

        # add emb into history
        if self.history is not None:
            self.history.push(x)

        # # gather cosine similarity
        # cos_sim_idx = (cos_sim_idx + 10) // 10 * 10 - 1
        # if self.gather_cos_sim:
        #     cos_sim_idx += 1
        #     self.add_to_dict(x, dis, cos_sim_idx)

        layer_idx += 1
        ctc_logit = None
        interleaved_ctc_logits = []

        # if self.training and self.mixup and layer_idx == self.mixup_layer:
        #     if torch.rand(1) < self.mixup_prob:
        #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

        # if self.fusion_after_n_layer_fbank == now_layer_id and not self.pre_down_sample_fusion and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature and do_fusion_flag:
        #     x_fusion, encoder_padding_mask, fusion_param = self.fusion_function(
        #     x, unit,
        #     encoder_padding_mask, unit_padding_mask, **kwargs)
        #     if  pnet_drop_mode == "newcode_drop_paper" and self.training:
        #         if rand_number < pnet_drop_value / 2:
        #             use_unit_attn = 1
        #         if rand_number > 1 - pnet_drop_value / 2:
        #             use_fbank_attn = 1
        #         if pnet_drop_value / 2 <= rand_number <= 1 - pnet_drop_value / 2:
        #             use_add_fbank_unit_attn = 1
        #         x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        #     else:
        #         x = x_fusion

        self.show_debug(x, "x before encoding")
        for layer in self.layers:
            now_layer_id += 1
            if self.history is not None:
                x = self.history.pop()

            # encoder layer
            # x = layer(x, encoder_padding_mask, pos_emb=positions)
            
            #######
            x = layer(x, encoder_padding_mask, pos_emb=positions, **kwargs)
            #######

            layer_idx += 1
            self.show_debug(x, "x after layer %d" % layer_idx)

            # if self.training and self.mixup and layer_idx == self.mixup_layer:
            #     if torch.rand(1) < self.mixup_prob:
            #         x, encoder_padding_mask, input_lengths, mixup = self.apply_mixup(x, encoder_padding_mask)

            if self.use_ctc and self.fusion_after_n_layer_fbank == now_layer_id:
                fbank_midlayer_ctc_logit = self.ctc(x.clone(), encoder_padding_mask, "Source Layer %d" % layer_idx)

            if self.fusion_after_n_layer_fbank == now_layer_id and self.use_audio_encoder_fbank_feature and self.use_audio_encoder_unit_feature and do_fusion_flag:
                x_fusion, fusion_padding_mask, fusion_param = self.fusion_function(
                x, unit,
                encoder_padding_mask, unit_padding_mask, **kwargs)
                x, mycp_return = self.drop_branch_base_prob(x, x_fusion, unit, encoder_padding_mask, fusion_padding_mask, unit_padding_mask, drop_args, my_kwargs)
                encoder_padding_mask = fusion_padding_mask
            if self.use_ctc and inter_ctc_layer == now_layer_id:
                midlayer_ctc_logit = self.ctc(x.clone(), encoder_padding_mask, "Source Layer %d" % layer_idx)

            # # interleaved CTC
            # if layer_idx in self.interleaved_ctc_layers:
            #     if self.interleaved_ctc_drop_prob > 0:
            #         p = torch.rand(1).uniform_()
            #         if p < self.interleaved_ctc_drop_prob:
            #             break

            #     if self.share_interleaved_ctc:
            #         inter_ctc = self.ctc
            #         layer_norm = self.layer_norm
            #     else:
            #         inter_ctc = getattr(self, "inter_ctc%d" % layer_idx)
            #         layer_norm = getattr(self, "inter_layer_norm%d" % layer_idx)

            #     norm_x = layer_norm(x)
            #     logit = inter_ctc(norm_x, encoder_padding_mask, "Source Layer %d" % layer_idx)
            #     interleaved_ctc_logits.append(logit)

            # # gather cosine similarity
            # if self.gather_cos_sim:
            #     cos_sim_idx += 1
            #     self.add_to_dict(x, dis, cos_sim_idx)

            if self.history is not None:
                self.history.push(x)

        if self.history is not None:
            x = self.history.pop()

        self.show_debug(x, "x after encoding")
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        self.show_debug(x, "x after encoding layer norm")

        if self.use_ctc and ctc_logit is None:
            ctc_logit = self.ctc(x, encoder_padding_mask, "Source output", is_top=True)
            self.show_debug(x, "x after ctc")

        if self.use_audio_encoder_unit_feature:
            if self.after_ctc_loss == "both":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit + ctc_logit
            elif self.after_ctc_loss == "all":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit + midlayer_ctc_logit + ctc_logit
            elif self.after_ctc_loss == "before_fusion":
                final_ctc_logit = fbank_midlayer_ctc_logit + ctc_logit_unit
            elif self.after_ctc_loss == "after_fusion":
                final_ctc_logit = ctc_logit
            elif self.after_ctc_loss == "after_two_ctc":
                final_ctc_logit = ctc_logit + midlayer_ctc_logit
            elif self.after_ctc_loss == "only_mid":
                final_ctc_logit = midlayer_ctc_logit
            elif self.after_ctc_loss == "None":
                final_ctc_logit = None
        else:
            if self.after_ctc_loss == "before_fusion":
                final_ctc_logit = fbank_midlayer_ctc_logit
            elif self.after_ctc_loss == "after_fusion":
                final_ctc_logit = ctc_logit
            elif self.after_ctc_loss == "after_two_ctc":
                final_ctc_logit = ctc_logit + midlayer_ctc_logit
            elif self.after_ctc_loss == "only_mid":
                final_ctc_logit = midlayer_ctc_logit

        fusion_param["mycp_return"] = mycp_return

        return {
            "encoder_out": [x],  # T x B x C
            "ctc_logit": [] if final_ctc_logit is None else [fbank_midlayer_ctc_logit, ctc_logit_unit, midlayer_ctc_logit, ctc_logit, final_ctc_logit],  # T x B x C
            "interleaved_ctc_logits": interleaved_ctc_logits,  # T x B x C
            "encoder_padding_mask": [encoder_padding_mask],  # B x T
            # "oracle": [oracle, oracle_mask, force_emit],
            "mixup": mixup,
            "encoder_embedding": [],  # B x T x C
            "encoder_states": [],  # List[T x B x C]
            "src_tokens": [],
            "src_lengths": [],
            "fusion_param": [fusion_param],
        }

    def drop_branch_base_prob(self, x, x_fusion, unit, encoder_padding_mask, fusion_padding_mask, unit_padding_mask, drop_args, my_kwargs):
        
        pnet_drop_mode = my_kwargs["pnet_drop_mode"]
        pnet_drop_value = my_kwargs["pnet_drop_value"]
        drop_fbank_p1 = my_kwargs["drop_fbank_p1"]
        drop_unit_p1 = my_kwargs["drop_unit_p1"]
        drop_epoch1 = my_kwargs["drop_epoch1"]
        drop_fbank_p2 = my_kwargs["drop_fbank_p2"]
        drop_unit_p2 = my_kwargs["drop_unit_p2"]
        drop_epoch2 = my_kwargs["drop_epoch2"]
        drop_fbank_p3 = my_kwargs["drop_fbank_p3"]
        drop_unit_p3 = my_kwargs["drop_unit_p3"]
        begin_fusion_epoch = my_kwargs["begin_fusion_epoch"]
        
        rand_number = drop_args["rand_number"]
        rand_tensor = drop_args["rand_tensor"]
        my_training_kwargs = my_kwargs["my_training_kwargs"]
        if my_training_kwargs is not None:
            now_epoch = drop_args["now_epoch"]
        
        use_unit_attn = 0
        use_fbank_attn = 0
        use_add_fbank_unit_attn = 0
        
        mycp_return = None
        
        if pnet_drop_mode == "newcode_drop_paper" and self.training:
            if rand_number < pnet_drop_value / 2:
                use_unit_attn = 1
            if rand_number > 1 - pnet_drop_value / 2:
                use_fbank_attn = 1
            if pnet_drop_value / 2 <= rand_number <= 1 - pnet_drop_value / 2:
                use_add_fbank_unit_attn = 1
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        elif pnet_drop_mode == "drop_unit_with_epoch" and self.training:
            if now_epoch <= 10:
                if rand_number < pnet_drop_value:
                    use_unit_attn = 1
                if pnet_drop_value <= rand_number < 0.5 + pnet_drop_value / 2:
                    use_fbank_attn = 1
                if 0.5 + pnet_drop_value / 2 <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif 10 <= now_epoch < 30:
                use_unit_attn = 0
                if  rand_number < pnet_drop_value:
                    use_fbank_attn = 1
                if pnet_drop_value <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif 30 <= now_epoch:
                use_unit_attn = 0
                if  rand_number < 1 - pnet_drop_value:
                    use_fbank_attn = 1
                if 1 - pnet_drop_value <= rand_number:
                    use_add_fbank_unit_attn = 1
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        elif pnet_drop_mode == "drop_unit_with_epoch_eachp" and self.training:
            drop_fbank_p1=1.5
            drop_unit_p1=0.0
            drop_epoch1=15
            drop_fbank_p2=0.7
            drop_unit_p2=0.0
            drop_epoch2=30
            drop_fbank_p3=0.7
            drop_unit_p3=0.0
            if now_epoch <= drop_epoch1:
                if rand_number < drop_fbank_p1:
                    use_unit_attn = 1
                if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                    use_fbank_attn = 1
                if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif drop_epoch1 < now_epoch <= drop_epoch2:
                if rand_number < drop_fbank_p2:
                    use_unit_attn = 1
                if drop_fbank_p2 <= rand_number < drop_fbank_p2 + drop_unit_p2:
                    use_fbank_attn = 1
                if drop_fbank_p2 + drop_unit_p2 <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif drop_epoch2 < now_epoch:
                if rand_number < drop_fbank_p3:
                    use_unit_attn = 1
                if drop_fbank_p3 <= rand_number < drop_fbank_p3 + drop_unit_p3:
                    use_fbank_attn = 1
                if drop_fbank_p3 + drop_unit_p3 <= rand_number:
                    use_add_fbank_unit_attn = 1
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        elif pnet_drop_mode == "drop_unit_with_epoch_eachp_fix" and self.training:
            drop_fbank_p1=0.3
            drop_unit_p1=0.0
            drop_epoch1=8
            drop_fbank_p2=0.6
            drop_unit_p2=0.2
            drop_epoch2=22
            drop_fbank_p3=0.3
            drop_unit_p3=0.0
            if now_epoch <= drop_epoch1:
                if rand_number < drop_fbank_p1:
                    use_fbank_attn = 1
                if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                    use_unit_attn = 1
                if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif drop_epoch1 < now_epoch <= drop_epoch2:
                if rand_number < drop_fbank_p2:
                    use_fbank_attn = 1
                if drop_fbank_p2 <= rand_number < drop_fbank_p2 + drop_unit_p2:
                    use_unit_attn = 1
                if drop_fbank_p2 + drop_unit_p2 <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif drop_epoch2 < now_epoch:
                if rand_number < drop_fbank_p3:
                    use_fbank_attn = 1
                if drop_fbank_p3 <= rand_number < drop_fbank_p3 + drop_unit_p3:
                    use_unit_attn = 1
                if drop_fbank_p3 + drop_unit_p3 <= rand_number:
                    use_add_fbank_unit_attn = 1
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn
            
            if self.output_rand_branch_file is not None:
                
                self.output_rand_branch_file.write(str(use_fbank_attn) + "_" + str(use_unit_attn) + "_" + str(use_add_fbank_unit_attn) + "\n")

                if drop_epoch1 < now_epoch <= drop_epoch2:
                    if self.first_stage_2:
                        self.output_rand_branch_file.write("\n\n########\nnow first in stage 2########\n\n\n")
                        self.first_stage_2 = False
                if drop_epoch2 < now_epoch:
                    if self.first_stage_3:
                        self.output_rand_branch_file.write("\n\n########\nnow first in stage 3########\n\n\n")
                        self.first_stage_3 = False
            
        elif pnet_drop_mode == "drop_unit_with_epoch_eachp_fix_cp" and self.training:
            drop_fbank_p1=0.3
            drop_unit_p1=0.0
            drop_epoch1=8
            drop_fbank_p2=0.6
            drop_unit_p2=0.2
            drop_epoch2=22
            drop_fbank_p3=0.3
            drop_unit_p3=0.0

            if now_epoch <= drop_epoch1:
                if rand_number < drop_fbank_p1:
                    use_fbank_attn = 1
                if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                    use_unit_attn = 1
                if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif drop_epoch1 < now_epoch <= drop_epoch2:
                if rand_number < drop_fbank_p2:
                    use_fbank_attn = 1
                if drop_fbank_p2 <= rand_number < drop_fbank_p2 + drop_unit_p2:
                    use_unit_attn = 1
                if drop_fbank_p2 + drop_unit_p2 <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif drop_epoch2 < now_epoch:
                if rand_number < drop_fbank_p3:
                    use_fbank_attn = 1
                if drop_fbank_p3 <= rand_number < drop_fbank_p3 + drop_unit_p3:
                    use_unit_attn = 1
                if drop_fbank_p3 + drop_unit_p3 <= rand_number:
                    use_add_fbank_unit_attn = 1
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        elif pnet_drop_mode == "drop_unit_linear_fix" and self.training:
            drop_epoch1=10
            drop_epoch2=25

            epoch_len = drop_epoch2 - drop_epoch1
            if now_epoch < drop_epoch1:
                unit_prob = 1 - now_epoch / drop_epoch1
                fusion_prob = 0
                fbank_prob = 1 - unit_prob
            elif drop_epoch1 <= now_epoch < drop_epoch2:
                fusion_prob = now_epoch / epoch_len - drop_epoch1 / epoch_len
                unit_prob = 0
                fbank_prob = 1 - fusion_prob
            elif drop_epoch2 <= now_epoch:
                fusion_prob = 1
                unit_prob = 0
                fbank_prob = 0

            if rand_number < fbank_prob:
                use_fbank_attn = 1
            if fbank_prob <= rand_number < fbank_prob + unit_prob:
                use_unit_attn = 1
            if fbank_prob + unit_prob <= rand_number:
                use_add_fbank_unit_attn = 1

            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
            
        elif pnet_drop_mode == "drop_unit_linear_fix_value" and self.training:
            drop_epoch1=25
            drop_fbank_p1=0.2
            drop_unit_p1=0.2

            epoch_len = drop_epoch2 - drop_epoch1
            if now_epoch < drop_epoch1:
                fbank_prob = drop_fbank_p1 * now_epoch / drop_epoch1
                unit_prob = drop_unit_p1 - drop_unit_p1 * now_epoch / drop_epoch1
                fusion_prob = 1 - unit_prob - fbank_prob
            elif drop_epoch1 <= now_epoch:
                fbank_prob = drop_fbank_p1
                unit_prob = 0
                fusion_prob = 1 - unit_prob - fbank_prob

            if rand_number < fbank_prob:
                use_fbank_attn = 1
            if fbank_prob <= rand_number < fbank_prob + unit_prob:
                use_unit_attn = 1
            if fbank_prob + unit_prob <= rand_number:
                use_add_fbank_unit_attn = 1

            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn
        elif pnet_drop_mode == "tensor_drop_fix" and self.training:
            drop_fbank_p1=0.2
            drop_unit_p1=0.2

            fbank_p1 = drop_fbank_p1
            unit_p1 = drop_fbank_p1 + drop_unit_p1
            
            fbank_mask = rand_tensor <= fbank_p1
            fbank_mask = fbank_mask.unsqueeze(-1).repeat(1, 1, x.size(-1))
            unit_mask = (fbank_p1 < rand_tensor) | (rand_tensor <= unit_p1)
            unit_mask = unit_mask.unsqueeze(-1).repeat(1, 1, x.size(-1))
            fusion_mask = ~fbank_mask | ~unit_mask
            
            x = x * fbank_mask + unit * unit_mask + x_fusion * fusion_mask
            # x[fbank_mask] = x[fbank_mask]
            # x[unit_mask] = unit[unit_mask]
            # x[fusion_mask] = x_fusion[fusion_mask]
            
        elif pnet_drop_mode == "drop_unit_fbank" and self.training:
            # if now_epoch <= begin_fusion_epoch:
            #     if rand_number < pnet_drop_value:
            #         use_unit_attn = 1
            #     if pnet_drop_value <= rand_number < 0.5 + pnet_drop_value / 2:
            #         use_fbank_attn = 1
            #     if 0.5 + pnet_drop_value / 2 <= rand_number:
            #         use_add_fbank_unit_attn = 1
            # elif begin_fusion_epoch < now_epoch <= 25:
            #     use_unit_attn = 0
            #     if  rand_number < pnet_drop_value:
            #         use_fbank_attn = 1
            #     if pnet_drop_value <= rand_number:
            #         use_add_fbank_unit_attn = 1
            use_fbank_attn = 1
            if begin_fusion_epoch < now_epoch <= 25:
                use_unit_attn = 0
                if  rand_number < pnet_drop_value:
                    use_fbank_attn = 1
                if pnet_drop_value <= rand_number:
                    use_add_fbank_unit_attn = 1
            elif 25 < now_epoch:
                use_unit_attn = 0
                if  rand_number < 1 - pnet_drop_value:
                    use_fbank_attn = 1
                if 1 - pnet_drop_value <= rand_number:
                    use_add_fbank_unit_attn = 1
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        elif pnet_drop_mode == "unit_fbank_tune" and self.training:
            if now_epoch <= 5:
                use_unit_attn = 1
                use_fbank_attn = 0
                use_add_fbank_unit_attn = 0
            elif 5 <= now_epoch:
                use_unit_attn = 0
                use_fbank_attn = 1
                use_add_fbank_unit_attn = 0
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        elif pnet_drop_mode == "drop_fix_p" and self.training:
            drop_fbank_p1=0.2
            drop_unit_p1=0.2
            if rand_number < drop_fbank_p1:
                use_fbank_attn = 1
            if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                use_unit_attn = 1
            if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                use_add_fbank_unit_attn = 1
            x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
        
        elif pnet_drop_mode == "branch_fusion_cat_linear_drop" and self.training:
            drop_fbank_p1=0.0
            drop_unit_p1=0.0
            drop_epoch1=10
            drop_fbank_p2=0.6
            drop_unit_p2=0.2
            drop_epoch2=25
            drop_fbank_p3=0.5
            drop_unit_p3=0.1
            
            all_feature_tensor = torch.cat((x, unit, x_fusion), dim=-1)
            mask_tensor = torch.full_like(all_feature_tensor, 0, requires_grad=False)
            
            if now_epoch <= drop_epoch1:
                if rand_number < drop_fbank_p1:
                    mask_tensor[:,:,:self.encoder_embed_dim] = 1
                if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                    mask_tensor[:,:,self.encoder_embed_dim:self.encoder_embed_dim*2] = 1
                if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                    mask_tensor[:,:,self.encoder_embed_dim*2:] = 1
            elif drop_epoch1 < now_epoch <= drop_epoch2:
                if rand_number < drop_fbank_p2:
                    mask_tensor[:,:,:self.encoder_embed_dim] = 1
                if drop_fbank_p2 <= rand_number < drop_fbank_p2 + drop_unit_p2:
                    mask_tensor[:,:,self.encoder_embed_dim:self.encoder_embed_dim*2] = 1
                if drop_fbank_p2 + drop_unit_p2 <= rand_number:
                    mask_tensor[:,:,self.encoder_embed_dim*2:] = 1
            elif drop_epoch2 < now_epoch:
                if rand_number < drop_fbank_p3:
                    mask_tensor[:,:,:self.encoder_embed_dim] = 1
                if drop_fbank_p3 <= rand_number < drop_fbank_p3 + drop_unit_p3:
                    mask_tensor[:,:,self.encoder_embed_dim:self.encoder_embed_dim*2] = 1
                if drop_fbank_p3 + drop_unit_p3 <= rand_number:
                    mask_tensor[:,:,self.encoder_embed_dim*2:] = 1
            
            x = self.branch_cat(all_feature_tensor * mask_tensor)

        elif pnet_drop_mode == "branch_fusion_cat_linear_drop_with_cp" and self.training:
            drop_fbank_p1=0.6
            drop_unit_p1=0.2
            threshold = 0.5
            
            all_feature_tensor = torch.cat((x, unit, x_fusion), dim=-1)
            mask_tensor = torch.full_like(all_feature_tensor, 0, requires_grad=False)
            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag = self.cp_flag(input_feature_tensor)
            
            if rand_number < drop_fbank_p1:
                mask_tensor[:,:,:self.encoder_embed_dim] = 1
            if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                mask_tensor[:,:,self.encoder_embed_dim:self.encoder_embed_dim*2] = 1
            if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                mask_tensor[:,:,self.encoder_embed_dim*2:] = 1
            
            if threshold > cp_flag:
                mask_tensor[:,:,self.encoder_embed_dim*2:] = 0
            x = self.branch_cat(all_feature_tensor * mask_tensor)
            
        elif pnet_drop_mode == "branch_fusion_drop_with_cp" and self.training:
            drop_fbank_p1=0.6
            drop_unit_p1=0.2
            
            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag = self.cp_flag(input_feature_tensor)
            softmax_output = F.softmax(cp_flag, dim=0)
            max_indices = torch.argmax(softmax_output, dim=-1)
            mask = max_indices.bool().unsqueeze(-1).expand_as(x)
            
            if rand_number < drop_fbank_p1:
                use_fbank_attn = 1
            if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                use_unit_attn = 1
            if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                use_add_fbank_unit_attn = 1
            drop_fusion_x = x 
        
            x = torch.where(mask, x_fusion, drop_fusion_x)
            
        elif pnet_drop_mode == "branch_fusion_drop_with_cp_fix":
            drop_fbank_p1=0.4
            drop_unit_p1=0.1
            
            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag = self.cp_flag(input_feature_tensor)
            softmax_output = F.softmax(cp_flag, dim=0)
            max_indices = torch.argmax(softmax_output, dim=-1)
            mask = max_indices.bool().unsqueeze(-1).expand_as(x)
            
            if rand_number < drop_fbank_p1:
                use_fbank_attn = 1
            if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                use_unit_attn = 1
            if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                use_add_fbank_unit_attn = 1
            drop_fusion_x = x 
        
            x = torch.where(mask, x_fusion, drop_fusion_x)

        elif pnet_drop_mode == "branch_fusion_drop_with_cp_fix_fix":
            drop_fbank_p1=0.4
            drop_unit_p1=0.1
            
            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag = self.cp_flag(input_feature_tensor)
            softmax_output = F.softmax(cp_flag, dim=-1)
            max_indices = torch.argmax(softmax_output, dim=-1)
            mask = max_indices.bool().unsqueeze(-1).expand_as(x)
            
            if rand_number < drop_fbank_p1:
                use_fbank_attn = 1
            if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                use_unit_attn = 1
            if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                use_add_fbank_unit_attn = 1
            drop_fusion_x = x 
        
            x = torch.where(mask, x_fusion, drop_fusion_x)
            
        elif pnet_drop_mode == "branch_fusion_with_cp_fix_randdrop":
            drop_fbank_p1=0.7
            drop_unit_p1=0.1
            
            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag_3 = self.cp_flag_3(input_feature_tensor)
            softmax_output = F.softmax(cp_flag_3, dim=-1)
            max_value, max_indices = torch.max(softmax_output, dim=-1)
            max_value = max_value.unsqueeze(-1).expand_as(x)
            mask = max_indices.unsqueeze(-1).expand_as(x)
            
            if rand_number < drop_fbank_p1:
                use_fbank_attn = 1
            if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                use_unit_attn = 1
            if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                use_add_fbank_unit_attn = 1
                
            drop_x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn
            fusion_cp_x = torch.where(mask == 0, x, torch.where(mask == 1, unit, x_fusion))
            
            max_mask = max_value > 0.7
            x = torch.where(max_mask, fusion_cp_x, drop_x)
            
        elif pnet_drop_mode == "branch_fusion_with_cp_fix":
            drop_fbank_p1=0.4
            drop_unit_p1=0.1
            
            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag_3 = self.cp_flag_3(input_feature_tensor)
            softmax_output = F.softmax(cp_flag_3, dim=-1)
            max_value, max_indices = torch.max(softmax_output, dim=-1)
            max_value = max_value.unsqueeze(-1).expand_as(x)
            mask = max_indices.unsqueeze(-1).expand_as(x)
            
            x = torch.where(mask == 0, x, torch.where(mask == 1, unit, x_fusion))
            
        elif pnet_drop_mode == "branch_fusion_with_cp_fix_randdrop_target":
            if self.training:
                drop_fbank_p1=0.8
                drop_unit_p1=0.0
                drop_epoch1=8
                drop_fbank_p2=0.5
                drop_unit_p2=0.2
                drop_epoch2=22
                drop_fbank_p3=0.3
                drop_unit_p3=0.0
                if now_epoch <= drop_epoch1:
                    if rand_number < drop_fbank_p1:
                        use_fbank_attn = 1
                        rand_target = torch.full_like(x, 0)
                    if drop_fbank_p1 <= rand_number < drop_fbank_p1 + drop_unit_p1:
                        use_unit_attn = 1
                        rand_target = torch.full_like(x, 1)
                    if drop_fbank_p1 + drop_unit_p1 <= rand_number:
                        use_add_fbank_unit_attn = 1
                        rand_target = torch.full_like(x, 2)
                elif drop_epoch1 < now_epoch <= drop_epoch2:
                    if rand_number < drop_fbank_p2:
                        use_fbank_attn = 1
                        rand_target = torch.full_like(x, 0)
                    if drop_fbank_p2 <= rand_number < drop_fbank_p2 + drop_unit_p2:
                        use_unit_attn = 1
                        rand_target = torch.full_like(x, 1)
                    if drop_fbank_p2 + drop_unit_p2 <= rand_number:
                        use_add_fbank_unit_attn = 1
                        rand_target = torch.full_like(x, 2)
                elif drop_epoch2 < now_epoch:
                    if rand_number < drop_fbank_p3:
                        use_fbank_attn = 1
                        rand_target = torch.full_like(x, 0)
                    if drop_fbank_p3 <= rand_number < drop_fbank_p3 + drop_unit_p3:
                        use_unit_attn = 1
                        rand_target = torch.full_like(x, 1)
                    if drop_fbank_p3 + drop_unit_p3 <= rand_number:
                        use_add_fbank_unit_attn = 1
                        rand_target = torch.full_like(x, 2)
                x = x * use_fbank_attn + unit * use_unit_attn + x_fusion * use_add_fbank_unit_attn / 2
                
                input_feature_tensor = torch.cat((x, unit), dim=-1)
                cp_flag_3 = self.cp_flag_3(input_feature_tensor.detach())
                softmax_output = F.softmax(cp_flag_3, dim=-1)
                
                rand_target = rand_target[:,:,0]

                mycp_return = {}
                mycp_return["softmax_output"] = softmax_output
                mycp_return["rand_target"] = rand_target
                
                if self.output_rand_branch_file is not None:
                    
                    self.output_rand_branch_file.write(str(use_fbank_attn) + "_" + str(use_unit_attn) + "_" + str(use_add_fbank_unit_attn) + "\n")

                    if drop_epoch1 < now_epoch <= drop_epoch2:
                        if self.first_stage_2:
                            self.output_rand_branch_file.write("\n\n########\nnow first in stage 2########\n\n\n")
                            self.first_stage_2 = False
                    if drop_epoch2 < now_epoch:
                        if self.first_stage_3:
                            self.output_rand_branch_file.write("\n\n########\nnow first in stage 3########\n\n\n")
                            self.first_stage_3 = False

            else:
                
                input_feature_tensor = torch.cat((x, unit), dim=-1)
                cp_flag_3 = self.cp_flag_3(input_feature_tensor)
                softmax_output = F.softmax(cp_flag_3, dim=-1)
                _, max_indices = torch.max(softmax_output, dim=-1)
                mask = max_indices.unsqueeze(-1).expand_as(x)
                # print(f"mask is : {mask}")
                # mask.fill_(0)
                # mask.fill_(1)
                # mask.fill_(2)
                x = torch.where(mask == 0, x, torch.where(mask == 1, unit, x_fusion))
                
        elif pnet_drop_mode == "all_cp_fusion_with_linear": 
            
            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag = self.cp_flag(input_feature_tensor)
            # cp_flag = self.cp_flag(input_feature_tensor.detach())
            softmax_output = F.softmax(cp_flag, dim=-1)
            _, max_indices = torch.max(softmax_output, dim=-1)
            mask = max_indices.unsqueeze(-1).expand_as(x)
            
            # mask.fill_(0)
            mask.fill_(1)
            
            forward_ori_input = torch.where(mask == 0, x, unit)
            output_feature_tensor = torch.cat((forward_ori_input, x_fusion), dim=-1)
            # output_feature_tensor = torch.cat((forward_ori_input.detach(), x_fusion), dim=-1)
            x = self.cp_fusion_out(output_feature_tensor)
            
            mycp_return = {}
            mycp_return["softmax_output"] = softmax_output
            mycp_return["rand_target"] = None
            
        elif pnet_drop_mode == "all_cp_fusion_with_linear_attn":

            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag = self.cp_flag(input_feature_tensor)
            # cp_flag = self.cp_flag(input_feature_tensor.detach())
            softmax_output = F.softmax(cp_flag, dim=-1)
            _, max_indices = torch.max(softmax_output, dim=-1)
            mask = max_indices.unsqueeze(-1).expand_as(x)
            
            # mask.fill_(0)
            # mask.fill_(1)
            
            forward_ori_input = torch.where(mask == 0, x, unit)
            output_feature_tensor = torch.cat((forward_ori_input, x_fusion), dim=-1)
            output_feature_tensor = self.cp_flag_act(output_feature_tensor)
            output_feature_tensor = self.cp_flag_back(output_feature_tensor)
            # output_feature_tensor = torch.cat((forward_ori_input.detach(), x_fusion), dim=-1)
            
            verify_mask = encoder_padding_mask & unit_padding_mask
            # exit_True = torch.any(verify_mask)

            x_forward, forward_weight = self.forward_attn(
                    query=output_feature_tensor, key=x_fusion, value=x_fusion, key_padding_mask=fusion_padding_mask
                    )
            x_backward, backward_weight = self.backward_attn(
                query=x_fusion, key=output_feature_tensor, value=output_feature_tensor, key_padding_mask=verify_mask
                )

            dual_attention_tensor = torch.cat((x_forward, x_backward), dim=-1)
            x = self.cp_fusion_out(dual_attention_tensor)
            
            mycp_return = {}
            mycp_return["softmax_output"] = softmax_output
            mycp_return["rand_target"] = None
                
        elif pnet_drop_mode == "randdrop_target_finetune":

            input_feature_tensor = torch.cat((x, unit), dim=-1)
            cp_flag_3 = self.cp_flag_3(input_feature_tensor.detach())
            softmax_output = F.softmax(cp_flag_3, dim=-1)
            _, max_indices = torch.max(softmax_output, dim=-1)
            mask = max_indices.unsqueeze(-1).expand_as(x)
            # mask.fill_(0)
            # mask.fill_(1)
            # mask.fill_(2)
            x = torch.where(mask == 0, x, torch.where(mask == 1, unit, x_fusion))
            
        else:
            x = x_fusion
            # x = unit
            # x = x
            
        return x, mycp_return


    def reorder_encoder_out(self, encoder_out, new_order):
        new_encoder_out = (
            [] if len(encoder_out["encoder_out"]) == 0
            else [x.index_select(1, new_order) for x in encoder_out["encoder_out"]]
        )

        new_ctc_logit = (
            [] if len(encoder_out["ctc_logit"]) == 0
            else [x.index_select(1, new_order) for x in encoder_out["ctc_logit"] if x is not None]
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
            "ctc_logit": new_ctc_logit,  # T x B x C
            "encoder_padding_mask": new_encoder_padding_mask,  # B x T
            "encoder_embedding": new_encoder_embedding,  # B x T x C
            "encoder_states": encoder_states,  # List[T x B x C]
            "src_tokens": [],  # B x T
            "src_lengths": [],  # B x 1
        }

class UnitEncoder_s2t_Valid_Clean(FairseqEncoder):
    def __init__(self, args, task=None, embed_tokens=None):
        super().__init__(None)

        dim = args.encoder_embed_dim
        self.dropout_module = FairseqDropout(
            p=args.dropout, module_name=self.__class__.__name__
        )
        self.embed_scale = math.sqrt(dim)
        if args.encoder_no_scale_embedding:
            self.embed_scale = 1.0
        self.padding_idx = 1

        self.use_kmeans_center_embeding = args.use_kmeans_center_embeding
        if self.use_kmeans_center_embeding:
            self.unit_embed = Embedding(args.unit_nums + 4, args.unit_embeding_dim, self.padding_idx)
            self.unit_embed.weight.requires_grad = False
            self.unit_embed_project = nn.Linear(args.unit_embeding_dim, args.encoder_embed_dim)
        else:
            self.unit_embed = Embedding(args.unit_nums + 4, args.encoder_embed_dim, self.padding_idx)

        self.hubert_down_sampling = args.hubert_down_sampling
        if self.hubert_down_sampling:
            self.subsample = Conv1dSubsampling(
                num_layers=1, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim], 
                kernel_size=5, stride=2, norm="none", act="none"
                )
        # else:
        #     self.subsample = Conv1dSubsampling(
        #         num_layers=2, in_dim=args.encoder_embed_dim, filters=[args.encoder_embed_dim * 4, args.encoder_embed_dim], 
        #         kernel_size=5, stride=2, norm="none", act="glu"
        #         )
            
        self.encoder_embed_linear = getattr(args, "encoder_embed_linear", False)
        self.encoder_embed_norm = getattr(args, "encoder_embed_norm", False)
        if self.encoder_embed_linear:
            self.linear = nn.Linear(dim, dim)
        if self.encoder_embed_norm:
            self.embed_ln = LayerNorm(dim)

        self.attn_type = getattr(args, "encoder_attention_type", "selfattn")
        if self.attn_type == "rel_pos":
            self.embed_positions = RelPositionalEncoding(
                args.max_source_positions, args.encoder_embed_dim
            )
        elif self.attn_type in ["rel_selfattn", "rel_pos_legacy"]:
            self.embed_positions = LegacyRelPositionalEncoding(
                args.encoder_embed_dim, args.dropout, args.max_source_positions
            )
        elif self.attn_type == "rope":
            self.embed_positions = None
        else:  # Use absolute positional embedding
            self.embed_positions = PositionalEmbedding(
                args.max_source_positions, args.encoder_embed_dim, self.padding_idx
            )

        self.layers = nn.ModuleList(
            [S2TTransformerEncoderLayer(args) for _ in range(args.fusion_after_n_layer_unit + args.add_bottom_encoder)]
        )

        if args.encoder_normalize_before:
            self.layer_norm = LayerNorm(dim)
        else:
            self.layer_norm = None

        if args.use_enc_dlcl:
            self.history = DynamicLinearCombination(args, is_encoder=True)
        else:
            self.history = None

        # self.use_ctc = getattr(args, "ctc_weight", 0) > 0
        self.use_ctc = True
        if self.use_ctc:
            self.ctc_layer = args.ctc_layer
            self.inter_ctc = True if self.ctc_layer != 0 and self.ctc_layer != args.encoder_layers else False
            self.ctc_layer = 0
            self.inter_ctc = True if self.ctc_layer != 0 and self.ctc_layer != args.encoder_layers else False
            if self.inter_ctc:
                logger.info("Intermedia CTC loss in layer %d" % self.ctc_layer)
            self.ctc = CTC(dim,
                           dictionary_size=len(task.source_dictionary),
                           dropout=args.dropout,
                           need_layernorm=True if self.inter_ctc else False)

            if getattr(args, "share_ctc_and_embed", False) and \
                    task.source_dictionary == task.target_dictionary and \
                    embed_tokens is not None and dim == embed_tokens.embedding_dim:
                self.ctc.ctc_projection.weight = embed_tokens.weight

        self.interleaved_ctc_drop_prob = args.interleaved_ctc_drop_prob
        self.share_interleaved_ctc = getattr(args, "share_interleaved_ctc", False)
        self.interleaved_ctc_layers = []
        self.use_inter_ctc = False
        if args.interleaved_ctc_layers is not None:
            self.use_inter_ctc = True
            interleaved_ctc_layers = args.interleaved_ctc_layers.split(",")
            for layer_idx in interleaved_ctc_layers:
                layer_idx = int(layer_idx)
                if layer_idx <= 0:
                    layer_idx += args.encoder_layers
                self.interleaved_ctc_layers.append(layer_idx)

                logger.info("Interleaved CTC loss in layer %d" % layer_idx)

            if not (self.use_ctc and self.share_interleaved_ctc):
                if not self.share_interleaved_ctc:
                    for layer_idx in self.interleaved_ctc_layers:
                        inter_layer_norm = LayerNorm(dim)
                        inter_ctc = CTC(dim,
                                        dictionary_size=len(task.source_dictionary),
                                        dropout=args.dropout,
                                        )
                        setattr(self, "inter_ctc%d" % layer_idx, inter_ctc)
                        setattr(self, "inter_layer_norm%d" % layer_idx, inter_layer_norm)
                else:
                    self.ctc = CTC(dim,
                                   dictionary_size=len(task.source_dictionary),
                                   dropout=args.dropout,
                                   )
                    if getattr(args, "share_ctc_and_embed", False) and \
                            task.source_dictionary == task.target_dictionary and \
                            embed_tokens is not None and dim == embed_tokens.embedding_dim:
                        self.ctc.ctc_projection.weight = embed_tokens.weight
        
        ########
        self.save_dict = {}
        self.after_ctc_loss = args.after_ctc_loss
        self.pre_down_sample_fusion = args.pre_down_sample_fusion
        ########

    def forward(self, unit, unit_lengths, **kwargs):
        
        my_kwargs = kwargs["my_kwargs"]
        pre_embeding = my_kwargs["pre_embeding"]
        after_ctc_loss = my_kwargs["after_ctc_loss"]
        incorporate_after_fbank_encoder = my_kwargs["incorporate_after_fbank_encoder"]
        unit_encoder_pre = my_kwargs["unit_encoder_pre"]
        add_bottom_encoder = my_kwargs["add_bottom_encoder"]
        fusion_after_n_layer_unit = my_kwargs["fusion_after_n_layer_unit"]
        
        layer_idx = -1
        mixup = None

        if self.history is not None:
            self.history.clean()

        # # (B, T, D) -> (T, B, D)
        # x = unit.transpose(0, 1)
        # input_lengths = unit_lengths

        ######
        x = self.unit_embed(unit).transpose(0, 1)
        input_lengths = unit_lengths
        if self.use_kmeans_center_embeding:
            x = self.unit_embed_project(x)
        ######
        
        # if True:
        #     unit_max = torch.max(unit).item()
        #     unit_min = torch.min(unit).item()
        #     unit = (unit_max - unit_min) * torch.rand_like(unit.to(torch.float16)) + unit_min
        #     # unit = (unit_max - unit_min) * torch.rand_like(unit.to(torch.float32)) + unit_min

        # down-sampling
        if self.hubert_down_sampling and not self.pre_down_sample_fusion:
            x, input_lengths = self.subsample(x, input_lengths)
            # encoder_padding_mask = lengths_to_padding_mask(input_lengths)
            
        encoder_padding_mask = lengths_to_padding_mask(input_lengths)
        if encoder_padding_mask is not None:
            x = x * (1 - encoder_padding_mask.transpose(0, 1).unsqueeze(-1).type_as(x))

        if self.encoder_embed_norm:
            x = self.embed_ln(x)

        # embedding scaling
        x = self.embed_scale * x

        # position embedding
        if self.attn_type in ["rel_pos", "rel_pos_legacy", "rel_selfattn"]:
            positions = self.embed_positions(x)
        elif self.attn_type == "rope":
            positions = None
        else:
            positions = self.embed_positions(encoder_padding_mask).transpose(0, 1)
            x += positions
            positions = None

        if self.encoder_embed_linear:
            x = self.linear(x)

        # # down-sampling
        # if self.hubert_down_sampling:
        #     x, input_lengths = self.subsample(x, input_lengths)
        #     encoder_padding_mask = lengths_to_padding_mask(input_lengths)

        x = self.dropout_module(x)

        # add emb into history
        if self.history is not None:
            self.history.push(x)

        layer_idx += 1
        ctc_logit = None
        interleaved_ctc_logits = []

        for layer in self.layers:
            if self.history is not None:
                x = self.history.pop()

            # encoder layer
            x = layer(x, encoder_padding_mask, pos_emb=positions, **kwargs)

            layer_idx += 1

            if self.use_ctc and self.inter_ctc and self.ctc_layer == layer_idx:
                ctc_logit = self.ctc(x.clone(), encoder_padding_mask, "Source Layer %d" % layer_idx)

            if self.history is not None:
                self.history.push(x)

        if self.history is not None:
            x = self.history.pop()

        # not_pass_ln = add_bottom_encoder and not fusion_after_n_layer_unit
        # if not not_pass_ln:
        #     if self.layer_norm is not None:
        #         # x = self.layer_norm(x)
        #         x_ctc = self.layer_norm(x)

        #     if self.use_ctc and ctc_logit is None:
        #         ctc_logit = self.ctc(x_ctc, encoder_padding_mask, "Source output", is_top=True)

        if self.use_ctc and ctc_logit is None:
            ctc_logit = self.ctc(x, encoder_padding_mask, "Source output", is_top=True)
        # ctc_logit = self.ctc(x, encoder_padding_mask, "Source output", is_top=True)

        return {
            "encoder_out": [x],  # T x B x C
            "ctc_logit": [] if ctc_logit is None else [ctc_logit],  # T x B x C
            "interleaved_ctc_logits": interleaved_ctc_logits,  # T x B x C
            "encoder_padding_mask": [encoder_padding_mask],  # B x T
            # "oracle": [oracle, oracle_mask, force_emit],
            "mixup": mixup,
            "encoder_embedding": [],  # B x T x C
            "encoder_states": [],  # List[T x B x C]
            "src_tokens": [],
            "src_lengths": [input_lengths],
        }

class FeatureFusion_Valid_Clean(nn.Module):
    def __init__(self, d1, d2, fusion_method='attention', num_heads=1,
        ########
        all_args=None,
        ########
    ):
        super(FeatureFusion_Valid_Clean, self).__init__()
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
        self.gate_init_func = all_args.gate_init_func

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
            if self.gate_init_func == "fbank_full":
                nn.init.constant_(self.alpha, 1)
                nn.init.constant_(self.beta, 0)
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
        if self.fusion_func == 'linear_sum_gating' or self.fusion_func == 'linear_sum_gating_renorm':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.sigmoid_func = nn.Sigmoid() #nn.ReLU() #nn.Sigmoid()
            self.bias_matrix = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'double_linear_gating_grad' or self.fusion_func == 'double_linear_gating_grad_fix':
            self.fbank_gate_func_for_fbank = nn.Linear(d1, d1)
            self.hubert_gate_func_for_fbank = nn.Linear(d1, d1)
            self.sigmoid_func = nn.Sigmoid() #nn.ReLU() #nn.Sigmoid()
            self.fbank_gate_func_for_unit = nn.Linear(d1, d1)
            self.hubert_gate_func_for_unit = nn.Linear(d1, d1)
            self.bias_matrix_for_fbank = nn.Parameter(torch.zeros(d1), requires_grad=True)
            self.bias_matrix_for_unit = nn.Parameter(torch.zeros(d1), requires_grad=True)
            # nn.init.normal_(self.weight_func.weight, mean=0, std=d1 ** -0.5)
        if self.fusion_func == 'double_attn_gating':
            self.fbank_gate_func = nn.Linear(d1, d1)
            self.hubert_gate_func = nn.Linear(d1, d1)
            self.layer_norm_for_fbank = LayerNorm(d1)
            self.layer_norm_for_unit = LayerNorm(d1)
            self.attention_for_fbank = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)
            self.attention_for_unit = nn.MultiheadAttention(embed_dim=d1, num_heads=num_heads)
            self.sigmoid_func = nn.Sigmoid() #nn.ReLU() #nn.Sigmoid()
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
        my_training_kwargs = my_kwargs["my_training_kwargs"]
        if my_training_kwargs is not None:
            now_epoch = my_training_kwargs["now_epoch"]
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
                
            elif self.fusion_func == 'linear_sum_gating' or self.fusion_func == 'linear_sum_gating_renorm':
                if self.fusion_func == 'linear_sum_gating_renorm' and self.training and now_epoch % 5 == 0 and now_epoch <= 20:
                    print("self.fusion_func == \'linear_sum_gating_renorm\'")
                    nn.init.xavier_normal_(self.fbank_gate_func.weight)
                    nn.init.xavier_normal_(self.hubert_gate_func.weight)                    
                    if self.fbank_gate_func.bias is not None:
                        nn.init.constant_(self.fbank_gate_func.bias, 0)
                        nn.init.constant_(self.hubert_gate_func.bias, 0)
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                # final_gate = F.softmax(fbank_gate + hubert_gate + self.bias_matrix, dim=-1, dtype=torch.float32)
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
            elif self.fusion_func == 'double_linear_gating_grad':
                fbank_gate_for_fbank = self.fbank_gate_func_for_fbank(audio_out_fbank)
                hubert_gate_for_fbank = self.hubert_gate_func_for_fbank(audio_out_unit)
                final_gate_for_fbank = self.sigmoid_func(fbank_gate_for_fbank + hubert_gate_for_fbank + self.bias_matrix_for_fbank)
                fbank_gate_for_unit = self.fbank_gate_func_for_unit(audio_out_fbank)
                hubert_gate_for_unit = self.hubert_gate_func_for_unit(audio_out_unit)
                final_gate_for_unit = self.sigmoid_func(fbank_gate_for_unit + hubert_gate_for_unit + self.bias_matrix_for_unit)
                
                # fusion_out = final_gate_for_fbank * audio_out_fbank + final_gate_for_unit * audio_out_unit
                fusion_out = (final_gate_for_fbank + 0.5) * audio_out_fbank + audio_out_unit
                # fusion_out = audio_out_fbank + final_gate_for_unit * audio_out_unit
                
                fusion_param["final_gate_for_fbank"] = final_gate_for_fbank
                # fusion_param["final_gate_for_unit"] = final_gate_for_unit
                fusion_param["audio_out_fbank"] = audio_out_fbank
                fusion_param["audio_out_unit"] = audio_out_unit
            elif self.fusion_func == 'double_linear_gating_grad_fix':
                fbank_gate_for_fbank = self.fbank_gate_func_for_fbank(audio_out_fbank)
                hubert_gate_for_fbank = self.hubert_gate_func_for_fbank(audio_out_unit)
                final_gate_for_fbank = self.sigmoid_func(fbank_gate_for_fbank + hubert_gate_for_fbank + self.bias_matrix_for_fbank)
                fbank_gate_for_unit = self.fbank_gate_func_for_unit(audio_out_fbank)
                hubert_gate_for_unit = self.hubert_gate_func_for_unit(audio_out_unit)
                final_gate_for_unit = self.sigmoid_func(fbank_gate_for_unit + hubert_gate_for_unit + self.bias_matrix_for_unit)
                
                fusion_out = final_gate_for_fbank * audio_out_fbank + final_gate_for_unit * audio_out_unit
                
                fusion_param["final_gate_for_fbank"] = final_gate_for_fbank
                fusion_param["final_gate_for_unit"] = final_gate_for_unit
                fusion_param["audio_out_fbank"] = audio_out_fbank
                fusion_param["audio_out_unit"] = audio_out_unit
            elif self.fusion_func == 'double_attn_gating':
                fbank_gate = self.fbank_gate_func(audio_out_fbank)
                hubert_gate = self.hubert_gate_func(audio_out_unit)
                final_gate = self.sigmoid_func(fbank_gate + hubert_gate + self.bias_matrix)
                
                audio_out_unit_attn, _ = self.attention_for_unit(
                    query=audio_out_fbank, key=audio_out_unit, value=audio_out_unit, key_padding_mask=encoder_padding_mask_unit
                    )
                audio_out_fbank_attn, _ = self.attention_for_fbank(
                    query=audio_out_unit, key=audio_out_fbank, value=audio_out_fbank, key_padding_mask=encoder_padding_mask_fbank
                    )
                
                fusion_out = final_gate * audio_out_fbank_attn + (1 - final_gate) * audio_out_unit_attn
                fusion_param["fusion_func_weight"] = torch.mean(final_gate).item()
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

class TransformerDecoderScriptable(TransformerDecoder):
    def extract_features(
            self,
            prev_output_tokens,
            encoder_out: Optional[Dict[str, List[Tensor]]] = None,
            incremental_state: Optional[Dict[str, Dict[str, Optional[Tensor]]]] = None,
            full_context_alignment: bool = False,
            alignment_layer: Optional[int] = None,
            alignment_heads: Optional[int] = None,
    ):
        # call scriptable method from parent class
        x, extra = self.extract_features_scriptable(
            prev_output_tokens,
            encoder_out,
            incremental_state,
            full_context_alignment,
            alignment_layer,
            alignment_heads,
        )
        return x, extra

    def get_normalized_probs_scriptable(
            self,
            net_output: Tuple[Tensor, Optional[Dict[str, List[Optional[Tensor]]]]],
            log_probs: bool,
            sample: Optional[Dict[str, Tensor]] = None,
    ):
        """Get normalized probabilities (or log probs) from a net's output."""

        if hasattr(self, "adaptive_softmax") and self.adaptive_softmax is not None:
            if sample is not None:
                assert "target" in sample
                target = sample["target"]
            else:
                target = None
            out = self.adaptive_softmax.get_log_prob(net_output[0], target=target)
            return out.exp_() if not log_probs else out

        logits = net_output[0]
        if log_probs:
            return utils.log_softmax(logits, dim=-1, onnx_trace=self.onnx_trace)
        else:
            return utils.softmax(logits, dim=-1, onnx_trace=self.onnx_trace)


@register_model_architecture(model_name="s2t_transformer_valid_clean", arch_name="s2t_transformer_valid_clean")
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

    # settings for DLCL
    args.use_enc_dlcl = getattr(args, "use_enc_dlcl", False)
    args.use_dec_dlcl = getattr(args, "use_dec_dlcl", False)
    args.init_value = getattr(args, 'init_value', 'avg')
    args.weight_type = getattr(args, 'weight_type', 'scalar')
    args.encoder_learnable = getattr(args, 'encoder_learnable', True)
    args.decoder_learnable = getattr(args, 'decoder_learnable', True)
    args.normalize_embed = getattr(args, 'normalize_embed', False)
    args.history_dropout = getattr(args, 'history_dropout', 0.0)
    args.history_window_size = getattr(args, 'history_window_size', -1)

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

    # mixup
    args.inter_mixup = getattr(args, "inter_mixup", False)
    args.inter_mixup_layer = getattr(args, "inter_mixup_layer", None)
    args.inter_mixup_beta = getattr(args, "inter_mixup_beta", 0.5)
    args.inter_mixup_prob = getattr(args, "inter_mixup_prob", 1)
    args.inter_mixup_ratio = getattr(args, "inter_mixup_ratio", 1)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_s")
def s2t_transformer_valid_clean_s(args):
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 256)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 256 * 8)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 4)
    args.decoder_attention_heads = getattr(args, "decoder_attention_heads", 4)
    args.dropout = getattr(args, "dropout", 0.1)
    base_architecture(args)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_s_relative")
def s2t_transformer_valid_clean_s_relative(args):
    args.max_encoder_relative_length = 100
    args.max_decoder_relative_length = 20
    args.k_only = True
    s2t_transformer_valid_clean_s(args)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_xs")
def s2t_transformer_valid_clean_xs(args):
    args.encoder_layers = getattr(args, "encoder_layers", 6)
    args.decoder_layers = getattr(args, "decoder_layers", 3)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 256 * 4)
    args.dropout = getattr(args, "dropout", 0.3)
    s2t_transformer_valid_clean_s(args)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_sp")
def s2t_transformer_valid_clean_sp(args):
    args.encoder_layers = getattr(args, "encoder_layers", 16)
    s2t_transformer_valid_clean_s(args)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_m")
def s2t_transformer_valid_clean_m(args):
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 512 * 4)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 8)
    args.decoder_attention_heads = getattr(args, "decoder_attention_heads", 8)
    args.dropout = getattr(args, "dropout", 0.15)
    base_architecture(args)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_mp")
def s2t_transformer_valid_clean_mp(args):
    args.encoder_layers = getattr(args, "encoder_layers", 16)
    s2t_transformer_valid_clean_m(args)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_l")
def s2t_transformer_valid_clean_l(args):
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 1024)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 1024 * 4)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 16)
    args.decoder_attention_heads = getattr(args, "decoder_attention_heads", 16)
    args.dropout = getattr(args, "dropout", 0.2)
    base_architecture(args)


@register_model_architecture("s2t_transformer_valid_clean", "s2t_transformer_valid_clean_lp")
def s2t_transformer_valid_clean_lp(args):
    args.encoder_layers = getattr(args, "encoder_layers", 16)
    s2t_transformer_valid_clean_l(args)
