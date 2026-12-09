import torch
import torch.nn as nn
import torch.nn.functional as F
from models.bit_cd import BASE_Transformer
import math

NUM_TOKEN = 5
PROMPT_DROPOUT = 0

class PromptBIT(BASE_Transformer):
    """
    BIT (TGRS 2021) combined VPT ()
    """

    def __init__(
        self,
        input_nc=3,
        output_nc=2,
        with_pos="learned",
        resnet_stages_num=4,
        token_len=4,
        token_trans=True,
        enc_depth=1,
        dec_depth=1,
        dim_head=64,
        decoder_dim_head=64,
        tokenizer=True,
        if_upsample_2x=True,
        pool_mode="max",
        pool_size=2,
        backbone="resnet18",
        decoder_softmax=True,
        with_decoder_pos=None,  
        with_decoder=True,
        pretrained=True,
    ):
        super().__init__(
            input_nc,
            output_nc,
            with_pos,
            resnet_stages_num,
            token_len,
            token_trans,
            enc_depth,
            dec_depth,
            dim_head,
            decoder_dim_head,
            tokenizer,
            if_upsample_2x,
            pool_mode,
            pool_size,
            backbone,
            decoder_softmax,
            with_decoder_pos,
            with_decoder,
            pretrained,
        )
        self.vpt = nn.Parameter(1, NUM_TOKEN, )
        self.prompt_dropout(PROMPT_DROPOUT)

        # initiate prompt:
        if self.prompt_config.INITIATION == "random":
            # Shallow Prompt Tuning
            val = math.sqrt(6. / float(3 * reduce(mul, patch_size, 1) + prompt_dim))  # noqa

            self.prompt_embeddings = nn.Parameter(torch.zeros(
                1, NUM_TOKEN, dim_head))
            # xavier_uniform initialization
            nn.init.uniform_(self.prompt_embeddings.data, -val, val)

            # if self.prompt_config.DEEP:  # noqa DEEP Visual Prompting
            #     total_d_layer = config.transformer["num_layers"]-1
            #     self.deep_prompt_embeddings = nn.Parameter(torch.zeros(
            #         total_d_layer, num_tokens, prompt_dim))
            #     # xavier_uniform initialization
            #     nn.init.uniform_(self.deep_prompt_embeddings.data, -val, val)

        else:
            raise ValueError("Other initiation scheme is not supported")

    def incorporate_prompt(self, x):