import sys
from typing import Literal
import torch
from torch import nn
from pydantic import BaseModel

sys.path.append("/home/ubuntu/flowtolearn-D2NWG")
#from CAML.src.evaluation.utils import get_model
#from CAML.src.models.feature_extractors.pretrained_fe import get_fe_metadata
# from CAML.src.evaluation.utils import get_model
# from CAML.src.models.feature_extractors.pretrained_fe import get_fe_metadata
from core.module.modules.setencoder_modules import PMA, SAB


class CAMLConfig(BaseModel):
    fe_type: str = "timm:vit_base_patch16_clip_224.openai:768"
    model: str = "CAML"
    dropout: float = 0.0
    fe_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    num_classes: int = 10
    encoder_size: Literal["tiny", "small", "base", "large"] = "tiny"


class CAMLEmbedding(nn.Module):
    def __init__(
        self,
        fe_type: str = "timm:vit_base_patch16_clip_224.openai:768",
        encoder_size: Literal["ultra_tiny", "tiny", "small", "base", "large"] = "tiny",
        dropout: float = 0.0,
        encode_type: Literal[
            "before_sequence_model", "after_sequence_model"
        ] = "after_sequence_model",
        device: torch.device = torch.device("cuda"),
        fe_dtype: Literal["float32", "float16", "bfloat16"] = "float32",
        num_classes: int = 10,
        way: int = 5,
        shot: int = 1,
        query_shot: int = 1,
        combine_method: Literal["mean", "pma", "linear_proj", "none"] = "mean",
        emb_dim: int = 1024,
        hidden_dim: int = 256,  # Hidden dimension used in pma
        num_heads: int = 2,  # Number of heads in the Multi-head Attention layer, only used if combine_method is "pma"
        use_lora: bool = False,
        lora_config: dict | None = None,
        only_train_combining_layers: bool = False,
        **kwargs,
    ):
        super(CAMLEmbedding, self).__init__()
        self.fe_type = fe_type
        self.encoder_size = encoder_size
        self.dropout = dropout
        self.encode_type = encode_type
        self.num_classes = num_classes
        self.way = way
        self.shot = shot
        self.query_shot = query_shot
        self.combine_method = combine_method
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.use_lora = use_lora
        self.lora_config = lora_config or {}
        self.only_train_combining_layers = only_train_combining_layers

        # Define the combining layer
        if self.combine_method == "linear_proj":
            self.combine_layer = nn.Sequential(
                nn.Linear(self.emb_dim * self.way * self.query_shot, self.emb_dim),
                nn.Linear(self.emb_dim, self.emb_dim),
            )
        elif self.combine_method == "pma":
            self.combine_layer = nn.Sequential(
                PMA(dim=emb_dim, num_heads=self.num_heads, num_seeds=1),
                SAB(dim_in=emb_dim, dim_out=hidden_dim, num_heads=self.num_heads),
                SAB(dim_in=hidden_dim, dim_out=hidden_dim, num_heads=self.num_heads),
                nn.Linear(hidden_dim, emb_dim),
                # nn.Linear(emb_dim, emb_dim),
            )
        else:
            self.combine_layer = nn.Identity()

        if device == torch.device("cuda") and not torch.cuda.is_available():
            device = torch.device("cpu")
            print("CUDA not available, using CPU")
        self.device = device

        # Initialize CAML encoder model
        caml_config = CAMLConfig(
            fe_type=fe_type,
            dropout=dropout,
            num_classes=num_classes,
            fe_dtype=fe_dtype,
            encoder_size=encoder_size,
        )
        fe_metadata = get_fe_metadata(caml_config)
        self.model, model_path = get_model(caml_config, fe_metadata, self.device)
        if model_path:
            print(f"Loading pre-trained CAML model from {model_path}")
            state_dict = torch.load(model_path, map_location=self.device)

            ## Remove output_projection layer from the TransformerEncoder
            # This is subject to change in the number of classes and is only used as a classifier head
            state_dict.pop("transformer_encoder.output_proj.weight")

            self.model.load_state_dict(state_dict, strict=False)
        else:
            print("No pre-trained CAML model found, using random weights")

        # Freeze the feature extractor part
        for param in self.model.feature_extractor.parameters():
            param.requires_grad = False

        # Freeze the transformer encoder part as well if only_train_projection is True
        if self.only_train_combining_layers:
            print("Only training the combining layers of CAML-based dataset encoder")
            for param in self.model.transformer_encoder.parameters():
                param.requires_grad = False

        # Apply LoRA to the model when use_lora is True
        # if self.use_lora:
        #     print("Applying LoRA to the Transformer Encoder model")
        #     apply_lora_to_multihead_attention(
        #         self.model.transformer_encoder, **self.lora_config
        #     )
        #     mark_only_lora_as_trainable(self.model.transformer_encoder)
            

    def combine_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Combine a batch of query features to form a single embedding for each few-shot dataset

        Args:
            embeddings (torch.Tensor): Query features of the few-shot datasets, shape (batch_size, way*query_shot, emb_dim)

        Returns:
            torch.Tensor: Combined embeddings of the few-shot datasets,
                            shape (batch_size, emb_dim) if combine_method == "mean", "linear_proj" or "pma"
                            shape (batch_size, way*query_shot, emb_dim) if combine_method is "none"
        """
        if self.combine_method == "linear_proj":
            embeddings = embeddings.reshape(embeddings.shape[0], -1)
        combined_embeddings = self.combine_layer(embeddings)
        if self.combine_method == "mean":
            final_embeddings = combined_embeddings.mean(dim=1)
        elif self.combine_method == "pma":
            final_embeddings = combined_embeddings.squeeze(
                1
            )  # (batch_size, 1, emb_dim) => (batch_size, emb_dim)

        else:
            final_embeddings = combined_embeddings
        return final_embeddings

    def extract_features_only(
        self, inputs: torch.Tensor,
    ) -> torch.Tensor:
        """

        Args:
            inputs (torch.Tensor): Tensor containing a mini-batch of few-shot datasets, shape (batch_size, num_images_per_dataset, C, H, W)
                                    Order of images in each few-shot dataset has to be maintained correctly (support set first, query set second)
            support_labels (torch.Tensor): Labels of the support images (batch_size, num_support_images_per_dataset)
            features_as_input (bool): If True, inputs is assumed to be a tensor of features, shape (batch_size, num_images_per_dataset, emb_dim)

        Returns:
            torch.Tensor: Embeddings of the few-shot datasets, shape (batch_size, emb_dim) if combine_method == "mean", "linear_proj" or "pma", (batch_size, way*query_shot, emb_dim) if combine_method is "none"

        """

        features_list = []
        for dataset in inputs:
            dataset = dataset.to(self.device)
            features = self.model.get_feature_vector(
                dataset,
            )  # shape (way*(shot + query_shot), fe_dim)
            features_list.append(features)


        # Concatenate the query features of all the few-shot datasets
        batch_features = torch.stack(
            features_list, dim=0
        )  # shape (batch_size, way*(shot + query_shot), fe_dim)

        return batch_features

    def forward(
        self, inputs: torch.Tensor, support_labels: torch.Tensor | None = None, features_as_input: bool = False
    ) -> torch.Tensor:
        """

        Args:
            inputs (torch.Tensor): Tensor containing a mini-batch of few-shot datasets, shape (batch_size, num_images_per_dataset, C, H, W)
                                    Order of images in each few-shot dataset has to be maintained correctly (support set first, query set second)
            support_labels (torch.Tensor): Labels of the support images (batch_size, num_support_images_per_dataset)
            features_as_input (bool): If True, inputs is assumed to be a tensor of features, shape (batch_size, num_images_per_dataset, emb_dim)

        Returns:
            torch.Tensor: Embeddings of the few-shot datasets, shape (batch_size, emb_dim) if combine_method == "mean", "linear_proj" or "pma", (batch_size, way*query_shot, emb_dim) if combine_method is "none"

        """

        query_features_list = []
        if support_labels is None:
            for dataset in inputs:
                dataset = dataset.to(self.device)
                query_features = self.model.encode(
                    dataset,
                    self.way,
                    self.shot,
                    self.query_shot,
                    self.encode_type,
                    features_as_input=features_as_input,
                )  # shape (way*query_shot, emb_dim)
                query_features_list.append(query_features)

        else:
            for dataset, support_labels_indiv in zip(inputs, support_labels):
                dataset = dataset.to(self.device)
                support_labels_indiv = support_labels_indiv.to(self.device)
                query_features = self.model.encode(
                    dataset,
                    self.way,
                    self.shot,
                    self.query_shot,
                    self.encode_type,
                    support_labels=support_labels_indiv,
                    features_as_input=features_as_input,
                )  # shape (way*query_shot, emb_dim)
                query_features_list.append(query_features)

        # Concatenate the query features of all the few-shot datasets
        batch_query_features = torch.stack(
            query_features_list, dim=0
        )  # shape (batch_size, way*query_shot, emb_dim)

        # Combine the query features to form a single embedding for each few-shot dataset
        outputs = self.combine_embeddings(
            batch_query_features
        )  # shape (batch_size, emb_dim) if combine_method == "mean", "linear_proj" or "pma", (batch_size, way*query_shot, emb_dim) if combine_method is "none"

        return outputs