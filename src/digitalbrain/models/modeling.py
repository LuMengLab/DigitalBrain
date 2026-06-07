from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss
from transformers import BertModel, BertPreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput, ModelOutput
from transformers.models.bert.modeling_bert import (
    BertAttention,
    BertEncoder,
    BertIntermediate,
    BertOutput,
    BertPooler,
    BertPredictionHeadTransform,
)
from transformers.utils import logging

from digitalbrain.configuration_digitalbrain import DigitalBrainConfig


logger = logging.get_logger(__name__)


DECODER_WARNING = (
    "DigitalBrain uses bidirectional attention by default. "
    "Set config.is_decoder=False unless decoder behavior is intentional."
)


@dataclass
class DigitalBrainBaseOutput(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    pooler_output: Optional[torch.FloatTensor] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor, ...], ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    attention_mask: Optional[torch.Tensor] = None
    extended_attention_mask: Optional[torch.Tensor] = None


@dataclass
class DigitalBrainMaskedGeneOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    id_loss: Optional[torch.FloatTensor] = None
    value_loss: Optional[torch.FloatTensor] = None
    prediction_ids: Optional[torch.FloatTensor] = None
    prediction_values: Optional[torch.FloatTensor] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None


@dataclass
class DigitalBrainPreTrainingOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    gene_id_loss: Optional[torch.FloatTensor] = None
    gene_value_loss: Optional[torch.FloatTensor] = None
    region_loss: Optional[torch.FloatTensor] = None
    gene_id_predictions: Optional[torch.FloatTensor] = None
    gene_value_predictions: Optional[torch.FloatTensor] = None
    region_predictions: Optional[torch.FloatTensor] = None
    cls_hidden_state: Optional[torch.FloatTensor] = None
    gene_hidden_state: Optional[torch.FloatTensor] = None
    region_hidden_state: Optional[torch.FloatTensor] = None
    gene_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    region_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    gene_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    region_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None


@dataclass
class DigitalBrainPostTrainingOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    gene_id_loss: Optional[torch.FloatTensor] = None
    gene_value_loss: Optional[torch.FloatTensor] = None
    region_loss: Optional[torch.FloatTensor] = None
    cell_type_loss: Optional[torch.FloatTensor] = None
    gene_id_predictions: Optional[torch.FloatTensor] = None
    gene_value_predictions: Optional[torch.FloatTensor] = None
    region_predictions: Optional[torch.FloatTensor] = None
    cell_type_predictions: Optional[torch.FloatTensor] = None
    cls_hidden_state: Optional[torch.FloatTensor] = None
    gene_hidden_state: Optional[torch.FloatTensor] = None
    region_hidden_state: Optional[torch.FloatTensor] = None
    gene_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    region_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    gene_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    region_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None


class DigitalBrainPredictionHead(nn.Module):
    def __init__(self, config, output_size: Optional[int] = None):
        super().__init__()
        output_size = output_size or config.vocab_size
        self.transform = BertPredictionHeadTransform(config)
        self.decoder = nn.Linear(config.hidden_size, output_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_size))
        self.decoder.bias = self.bias

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.transform(hidden_states))


class DigitalBrainGeneEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=getattr(config, "pad_token_id", None),
        )
        self.use_values = bool(getattr(config, "use_values", False))
        input_size = config.hidden_size + 1 if self.use_values else config.hidden_size

        self.value_projection = nn.Sequential(
            nn.Linear(input_size, config.hidden_size),
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.position_embedding_type = getattr(config, "position_embedding_type", "absolute")
        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1)),
            persistent=False,
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_values: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values_length: int = 0,
    ) -> torch.Tensor:
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided.")

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)

        input_shape = inputs_embeds.size()[:-1]
        seq_length = input_shape[1]

        if self.use_values:
            if input_values is None:
                raise ValueError("input_values is required when config.use_values=True.")
            values = input_values.to(inputs_embeds.dtype).unsqueeze(-1)
            inputs_embeds = torch.cat([inputs_embeds, values], dim=-1)

        embeddings = self.value_projection(inputs_embeds)

        if self.position_embedding_type == "absolute":
            if position_ids is None:
                position_ids = self.position_ids[
                    :, past_key_values_length : seq_length + past_key_values_length
                ]
            embeddings = embeddings + self.position_embeddings(position_ids)

        return self.dropout(self.layer_norm(embeddings))


def _prepend_cls_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    cls_mask = torch.ones(
        attention_mask.size(0),
        1,
        dtype=dtype,
        device=attention_mask.device,
    )
    return torch.cat([cls_mask, attention_mask], dim=1)


def _split_cls(hidden_states: torch.Tensor, use_cls_token: bool):
    if not use_cls_token:
        return None, hidden_states
    return hidden_states[:, 0], hidden_states[:, 1:]


def _zero_loss(reference: torch.Tensor) -> torch.Tensor:
    return reference.new_zeros(())


class DigitalBrainGeneModel(BertPreTrainedModel):
    config_class = DigitalBrainConfig

    def __init__(self, config, add_pooling_layer: bool = True):
        super().__init__(config)
        self.embeddings = DigitalBrainGeneEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config) if add_pooling_layer else None
        self.use_cls_token = bool(getattr(config, "use_cls_token", True))
        self.cls_token_id = int(getattr(config, "cls_token_id", 0))
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, new_embeddings):
        self.embeddings.word_embeddings = new_embeddings

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        input_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, ...], ...]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        use_cache = use_cache if self.config.is_decoder else False

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify either input_ids or inputs_embeds, not both.")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided.")

        input_shape = input_ids.size() if input_ids is not None else inputs_embeds.size()[:-1]
        batch_size, seq_length = input_shape
        device = input_ids.device if input_ids is not None else inputs_embeds.device
        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0

        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length + past_key_values_length),
                device=device,
            )

        embedding_output = self.embeddings(
            input_ids=input_ids,
            input_values=input_values,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            past_key_values_length=past_key_values_length,
        )

        if self.use_cls_token:
            cls_ids = torch.full(
                (batch_size, 1),
                self.cls_token_id,
                dtype=torch.long,
                device=device,
            )
            cls_embedding = self.embeddings.word_embeddings(cls_ids)
            embedding_output = torch.cat([cls_embedding, embedding_output], dim=1)
            attention_mask = _prepend_cls_mask(attention_mask, attention_mask.dtype)

        encoder_input_shape = embedding_output.size()[:-1]
        extended_attention_mask = self.get_extended_attention_mask(attention_mask, encoder_input_shape)

        if self.config.is_decoder and encoder_hidden_states is not None:
            encoder_shape = encoder_hidden_states.size()[:-1]
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_shape, device=device)
            encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)
        else:
            encoder_extended_attention_mask = None

        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=self.get_head_mask(head_mask, self.config.num_hidden_layers),
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_extended_attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None

        if not return_dict:
            return (sequence_output, pooled_output) + encoder_outputs[1:]

        return DigitalBrainBaseOutput(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            past_key_values=encoder_outputs.past_key_values,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
            cross_attentions=encoder_outputs.cross_attentions,
            attention_mask=attention_mask,
            extended_attention_mask=extended_attention_mask,
        )


class DigitalBrainRegionModel(BertModel):
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, ...], ...]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        if not return_dict:
            return outputs

        if input_ids is not None:
            input_shape = input_ids.size()
            device = input_ids.device
        else:
            input_shape = inputs_embeds.size()[:-1]
            device = inputs_embeds.device

        if attention_mask is None:
            attention_mask = torch.ones(input_shape, device=device)
        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape)

        return DigitalBrainBaseOutput(
            last_hidden_state=outputs.last_hidden_state,
            pooler_output=outputs.pooler_output,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
            attention_mask=attention_mask,
            extended_attention_mask=extended_attention_mask,
        )


class DigitalBrainForMaskedGeneModeling(BertPreTrainedModel):
    config_class = DigitalBrainConfig
    _keys_to_ignore_on_load_unexpected = [r"pooler"]

    def __init__(self, config):
        super().__init__(config)
        if config.is_decoder:
            logger.warning(DECODER_WARNING)
        self.gene_encoder = DigitalBrainGeneModel(config, add_pooling_layer=False)
        self.gene_id_classifier = DigitalBrainPredictionHead(config, config.vocab_size)
        self.gene_value_predictor = DigitalBrainPredictionHead(config, 1)
        self.use_values = bool(getattr(config, "use_values", False))
        self.use_cls_token = bool(getattr(config, "use_cls_token", True))
        self.post_init()

    def get_output_embeddings(self):
        return self.gene_id_classifier.decoder

    def set_output_embeddings(self, new_embeddings):
        self.gene_id_classifier.decoder = new_embeddings

    def forward(
        self,
        input_gene_ids: Optional[torch.Tensor] = None,
        input_gene_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        id_labels: Optional[torch.Tensor] = None,
        value_labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.gene_encoder(
            input_ids=input_gene_ids,
            input_values=input_gene_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        _, sequence_output = _split_cls(outputs[0], self.use_cls_token)
        prediction_ids = self.gene_id_classifier(sequence_output)
        prediction_values = (
            self.gene_value_predictor(sequence_output).squeeze(-1) if self.use_values else None
        )

        loss = id_loss = value_loss = None
        if id_labels is not None:
            id_loss = CrossEntropyLoss()(
                prediction_ids.float().view(-1, self.config.vocab_size),
                id_labels.long().view(-1),
            )
            loss = id_loss
            if self.use_values:
                if value_labels is None:
                    raise ValueError("value_labels is required when config.use_values=True.")
                valid = id_labels.long().view(-1) != -100
                value_loss = MSELoss()(
                    prediction_values.view(-1)[valid].float(),
                    value_labels.view(-1)[valid].float(),
                )
                loss = 0.6 * id_loss + 0.4 * value_loss
            else:
                value_loss = _zero_loss(id_loss)

        if not return_dict:
            result = (prediction_ids, prediction_values) + outputs[2:]
            return ((loss, id_loss, value_loss) + result) if loss is not None else result

        return DigitalBrainMaskedGeneOutput(
            loss=loss,
            id_loss=id_loss,
            value_loss=value_loss,
            prediction_ids=prediction_ids,
            prediction_values=prediction_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class DigitalBrainForRegionModeling(BertPreTrainedModel):
    config_class = DigitalBrainConfig
    _keys_to_ignore_on_load_unexpected = [r"pooler"]

    def __init__(self, config):
        super().__init__(config)
        if config.is_decoder:
            logger.warning(DECODER_WARNING)
        self.region_encoder = DigitalBrainRegionModel(config, add_pooling_layer=False)
        self.region_classifier = DigitalBrainPredictionHead(config, config.vocab_size)
        self.post_init()

    def forward(
        self,
        input_region_ids: Optional[torch.Tensor] = None,
        region_attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        region_labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.region_encoder(
            input_ids=input_region_ids,
            attention_mask=region_attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        logits = self.region_classifier(outputs[0])
        loss = None
        if region_labels is not None:
            loss = CrossEntropyLoss()(logits.float().view(-1, self.config.vocab_size), region_labels.long().view(-1))

        if not return_dict:
            result = (logits,) + outputs[2:]
            return ((loss,) + result) if loss is not None else result

        return MaskedLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class DigitalBrainForPreTraining(BertPreTrainedModel):
    config_class = DigitalBrainConfig

    def __init__(self, config, region_config=None):
        super().__init__(config)
        if region_config is not None and config.hidden_size != region_config.hidden_size:
            raise ValueError(
                "Gene and region hidden sizes must match. "
                f"Got {config.hidden_size} and {region_config.hidden_size}."
            )

        self.region_config = region_config
        self.use_values = bool(getattr(config, "use_values", False))
        self.use_cls_token = bool(getattr(config, "use_cls_token", True))
        self.enable_region_module = bool(getattr(config, "enable_region_module", region_config is not None))
        self.enable_cross_attention = bool(getattr(config, "enable_cross_attention", False))

        self.gene_encoder = DigitalBrainGeneModel(config, add_pooling_layer=False)
        self.gene_id_classifier = DigitalBrainPredictionHead(config, config.vocab_size)
        self.gene_value_predictor = DigitalBrainPredictionHead(config, 1)

        if self.enable_region_module:
            if region_config is None:
                raise ValueError("region_config is required when enable_region_module=True.")
            self.region_encoder = DigitalBrainRegionModel(region_config, add_pooling_layer=False)
            self.region_classifier = DigitalBrainPredictionHead(region_config, region_config.vocab_size)
        else:
            self.region_encoder = None
            self.region_classifier = None

        if self.enable_cross_attention:
            self.cross_modal_encoder = CrossModalEncoder(config)
        else:
            self.cross_modal_encoder = None

        self.post_init()

    def forward(
        self,
        input_gene_ids: Optional[torch.Tensor] = None,
        input_gene_values: Optional[torch.Tensor] = None,
        gene_attention_mask: Optional[torch.Tensor] = None,
        gene_position_ids: Optional[torch.Tensor] = None,
        gene_head_mask: Optional[torch.Tensor] = None,
        input_region_ids: Optional[torch.Tensor] = None,
        region_attention_mask: Optional[torch.Tensor] = None,
        region_position_ids: Optional[torch.Tensor] = None,
        region_head_mask: Optional[torch.Tensor] = None,
        gene_id_labels: Optional[torch.Tensor] = None,
        gene_value_labels: Optional[torch.Tensor] = None,
        region_labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        gene_outputs = self.gene_encoder(
            input_ids=input_gene_ids,
            input_values=input_gene_values,
            attention_mask=gene_attention_mask,
            position_ids=gene_position_ids,
            head_mask=gene_head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        gene_hidden = gene_outputs.last_hidden_state
        region_outputs = None
        region_hidden = None

        if self.enable_region_module:
            region_outputs = self.region_encoder(
                input_ids=input_region_ids,
                attention_mask=region_attention_mask,
                position_ids=region_position_ids,
                head_mask=region_head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
            region_hidden = region_outputs.last_hidden_state

        cross_attentions = None
        if self.cross_modal_encoder is not None:
            if region_hidden is None:
                raise ValueError("Cross attention requires the region module and region inputs.")
            gene_hidden, region_hidden, cross_attentions = self.cross_modal_encoder(
                gene_hidden=gene_hidden,
                region_hidden=region_hidden,
                gene_self_mask=gene_outputs.extended_attention_mask,
                region_self_mask=region_outputs.extended_attention_mask,
                gene_cross_mask=self.invert_attention_mask(gene_outputs.attention_mask),
                region_cross_mask=self.invert_attention_mask(region_attention_mask)
                if region_attention_mask is not None
                else None,
                output_attentions=output_attentions,
            )

        cls_hidden, gene_sequence_hidden = _split_cls(gene_hidden, self.use_cls_token)
        gene_id_predictions = self.gene_id_classifier(gene_sequence_hidden)
        gene_value_predictions = (
            self.gene_value_predictor(gene_sequence_hidden).squeeze(-1) if self.use_values else None
        )
        region_predictions = self.region_classifier(region_hidden) if self.region_classifier is not None else None

        loss = gene_id_loss = gene_value_loss = region_loss = None
        if gene_id_labels is not None:
            gene_id_loss = CrossEntropyLoss()(
                gene_id_predictions.float().view(-1, self.config.vocab_size),
                gene_id_labels.long().view(-1),
            )
            loss = gene_id_loss
            if self.use_values:
                if gene_value_labels is None:
                    raise ValueError("gene_value_labels is required when config.use_values=True.")
                valid = gene_id_labels.long().view(-1) != -100
                gene_value_loss = MSELoss()(
                    gene_value_predictions.view(-1)[valid].float(),
                    gene_value_labels.view(-1)[valid].float(),
                )
                loss = 0.6 * gene_id_loss + 0.4 * gene_value_loss
            else:
                gene_value_loss = _zero_loss(gene_id_loss)

            if region_labels is not None and region_predictions is not None:
                region_loss = CrossEntropyLoss()(
                    region_predictions.float().view(-1, self.region_config.vocab_size),
                    region_labels.long().view(-1),
                )
                loss = 0.9 * loss + 0.1 * region_loss

        if not return_dict:
            result = (gene_id_predictions, gene_value_predictions, region_predictions)
            return ((loss, gene_id_loss, gene_value_loss, region_loss) + result) if loss is not None else result

        return DigitalBrainPreTrainingOutput(
            loss=loss,
            gene_id_loss=gene_id_loss,
            gene_value_loss=gene_value_loss,
            region_loss=region_loss,
            gene_id_predictions=gene_id_predictions,
            gene_value_predictions=gene_value_predictions,
            region_predictions=region_predictions,
            cls_hidden_state=cls_hidden,
            gene_hidden_state=gene_sequence_hidden,
            region_hidden_state=region_hidden,
            gene_hidden_states=gene_outputs.hidden_states,
            region_hidden_states=region_outputs.hidden_states if region_outputs is not None else None,
            gene_attentions=gene_outputs.attentions,
            region_attentions=region_outputs.attentions if region_outputs is not None else None,
            cross_attentions=cross_attentions,
        )


class DigitalBrainForPostTraining(DigitalBrainForPreTraining):
    _SUPPORTED_ABLATIONS = {"gene_only", "full"}

    def __init__(self, config, region_config=None, ablation_type: str = "full"):
        ablation_type = ablation_type or getattr(config, "ablation_type", "full")
        if ablation_type not in self._SUPPORTED_ABLATIONS:
            raise NotImplementedError(
                f"ablation_type={ablation_type!r} is not implemented in the refactored "
                "post-training compatibility wrapper."
            )

        self._apply_ablation_config(config, region_config, ablation_type)
        super().__init__(config, region_config=region_config)
        self.ablation_type = ablation_type
        self.post_training = bool(getattr(config, "post_training", False))
        cell_type_num = int(getattr(config, "cell_type_num", 1))
        self.pooler = BertPooler(config)
        self.cell_type_classifier = DigitalBrainPredictionHead(config, cell_type_num)
        self.pooler.apply(self._init_weights)
        self.cell_type_classifier.apply(self._init_weights)

    @staticmethod
    def _apply_ablation_config(config, region_config, ablation_type: str) -> None:
        config.ablation_type = ablation_type
        if ablation_type == "gene_only":
            config.enable_region_module = False
            config.enable_cross_attention = False
            return

        config.enable_region_module = True
        config.enable_cross_attention = bool(getattr(config, "enable_cross_attention", True))
        if region_config is None:
            raise ValueError("region_config is required when ablation_type is not 'gene_only'.")

    def forward(
        self,
        input_gene_ids: Optional[torch.Tensor] = None,
        input_gene_values: Optional[torch.Tensor] = None,
        gene_attention_mask: Optional[torch.Tensor] = None,
        gene_position_ids: Optional[torch.Tensor] = None,
        gene_head_mask: Optional[torch.Tensor] = None,
        input_region_ids: Optional[torch.Tensor] = None,
        region_attention_mask: Optional[torch.Tensor] = None,
        region_position_ids: Optional[torch.Tensor] = None,
        region_head_mask: Optional[torch.Tensor] = None,
        gene_id_labels: Optional[torch.Tensor] = None,
        gene_value_labels: Optional[torch.Tensor] = None,
        region_labels: Optional[torch.Tensor] = None,
        cell_type_labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        is_multi_node: Optional[bool] = False,
        **unused_kwargs,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        pretraining_outputs = super().forward(
            input_gene_ids=input_gene_ids,
            input_gene_values=input_gene_values,
            gene_attention_mask=gene_attention_mask,
            gene_position_ids=gene_position_ids,
            gene_head_mask=gene_head_mask,
            input_region_ids=input_region_ids,
            region_attention_mask=region_attention_mask,
            region_position_ids=region_position_ids,
            region_head_mask=region_head_mask,
            gene_id_labels=gene_id_labels,
            gene_value_labels=gene_value_labels,
            region_labels=region_labels,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        if pretraining_outputs.cls_hidden_state is not None:
            pooled_output = self.pooler.dense(pretraining_outputs.cls_hidden_state)
            pooled_output = self.pooler.activation(pooled_output)
        else:
            pooled_output = self.pooler(pretraining_outputs.gene_hidden_state)
        cell_type_predictions = self.cell_type_classifier(pooled_output)

        cell_type_loss = None
        loss = pretraining_outputs.loss
        if cell_type_labels is not None:
            cell_type_loss = CrossEntropyLoss()(
                cell_type_predictions.float().view(-1, int(getattr(self.config, "cell_type_num", 1))),
                cell_type_labels.long().view(-1),
            )
            loss = cell_type_loss if loss is None else 0.8 * loss + 0.2 * cell_type_loss

        if not return_dict:
            output = (
                pretraining_outputs.gene_id_predictions,
                pretraining_outputs.gene_value_predictions,
                pretraining_outputs.region_predictions,
                cell_type_predictions,
            )
            losses = (
                loss,
                pretraining_outputs.gene_id_loss,
                pretraining_outputs.gene_value_loss,
                pretraining_outputs.region_loss,
                cell_type_loss,
            )
            return losses + output if loss is not None else output

        return DigitalBrainPostTrainingOutput(
            loss=loss,
            gene_id_loss=pretraining_outputs.gene_id_loss,
            gene_value_loss=pretraining_outputs.gene_value_loss,
            region_loss=pretraining_outputs.region_loss,
            cell_type_loss=cell_type_loss,
            gene_id_predictions=pretraining_outputs.gene_id_predictions,
            gene_value_predictions=pretraining_outputs.gene_value_predictions,
            region_predictions=pretraining_outputs.region_predictions,
            cell_type_predictions=cell_type_predictions,
            cls_hidden_state=pretraining_outputs.cls_hidden_state,
            gene_hidden_state=pretraining_outputs.gene_hidden_state,
            region_hidden_state=pretraining_outputs.region_hidden_state,
            gene_hidden_states=pretraining_outputs.gene_hidden_states,
            region_hidden_states=pretraining_outputs.region_hidden_states,
            gene_attentions=pretraining_outputs.gene_attentions,
            region_attentions=pretraining_outputs.region_attentions,
            cross_attentions=pretraining_outputs.cross_attentions,
        )


class CrossModalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        num_layers = int(getattr(config, "num_cross_hidden_layers", 0))
        self.layers = nn.ModuleList([CrossModalLayer(config) for _ in range(num_layers)])

    def forward(
        self,
        gene_hidden: torch.Tensor,
        region_hidden: torch.Tensor,
        gene_self_mask: Optional[torch.Tensor] = None,
        region_self_mask: Optional[torch.Tensor] = None,
        gene_cross_mask: Optional[torch.Tensor] = None,
        region_cross_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
    ):
        collected_attentions = [] if output_attentions else None
        for layer in self.layers:
            gene_hidden, region_hidden, attentions = layer(
                gene_hidden=gene_hidden,
                region_hidden=region_hidden,
                gene_self_mask=gene_self_mask,
                region_self_mask=region_self_mask,
                gene_cross_mask=gene_cross_mask,
                region_cross_mask=region_cross_mask,
                output_attentions=output_attentions,
            )
            if output_attentions:
                collected_attentions.extend(attentions)
        return gene_hidden, region_hidden, tuple(collected_attentions) if output_attentions else None


class CrossModalLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gene_self_attention = BertAttention(config)
        self.region_self_attention = BertAttention(config)
        self.gene_cross_attention = BertAttention(config)
        self.region_cross_attention = BertAttention(config)
        self.gene_intermediate = BertIntermediate(config)
        self.gene_output = BertOutput(config)
        self.region_intermediate = BertIntermediate(config)
        self.region_output = BertOutput(config)

    def forward(
        self,
        gene_hidden: torch.Tensor,
        region_hidden: torch.Tensor,
        gene_self_mask: Optional[torch.Tensor] = None,
        region_self_mask: Optional[torch.Tensor] = None,
        gene_cross_mask: Optional[torch.Tensor] = None,
        region_cross_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
    ):
        gene_self = self.gene_self_attention(
            gene_hidden,
            attention_mask=gene_self_mask,
            output_attentions=output_attentions,
        )
        region_self = self.region_self_attention(
            region_hidden,
            attention_mask=region_self_mask,
            output_attentions=output_attentions,
        )
        gene_self_output = gene_hidden + gene_self[0]
        region_self_output = region_hidden + region_self[0]

        gene_cross = self.gene_cross_attention(
            gene_self_output,
            encoder_hidden_states=region_self_output,
            encoder_attention_mask=region_cross_mask,
            output_attentions=output_attentions,
        )
        region_cross = self.region_cross_attention(
            region_self_output,
            encoder_hidden_states=gene_self_output,
            encoder_attention_mask=gene_cross_mask,
            output_attentions=output_attentions,
        )
        gene_cross_output = gene_self_output + gene_cross[0]
        region_cross_output = region_self_output + region_cross[0]

        gene_output = self.gene_output(
            self.gene_intermediate(gene_cross_output),
            gene_cross_output,
        )
        region_output = self.region_output(
            self.region_intermediate(region_cross_output),
            region_cross_output,
        )

        attentions = ()
        if output_attentions:
            attentions = (gene_self[1], region_self[1], gene_cross[1], region_cross[1])
        return gene_output, region_output, attentions


BertModelForRNASeq = DigitalBrainGeneModel
BertModelForRegionPath = DigitalBrainRegionModel
BertForMaskedRNASeq = DigitalBrainForMaskedGeneModeling
BertForRegionMLM = DigitalBrainForRegionModeling
MultiModalGenomicBert = DigitalBrainForPreTraining
MultiModalGenomicBertForPostTraining = DigitalBrainForPostTraining
