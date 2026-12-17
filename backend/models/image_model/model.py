"""
Image Deepfake Detection Model

Defines the EfficientNetV2-L architecture for binary
classification of Real vs Fake images.

Author: Malik Alfred Lasisi
Project: Multimodal Deepfake Detection System
"""


import torch
import torch.nn as nn

from timm import create_model

from .config import (
    MODEL_NAME,
    NUM_CLASSES,
    DROPOUT,
    DEVICE,
)



class EfficientNetV2(nn.Module):
    """
    EfficientNetV2-L Binary Classifier

    Output:
        Raw logit

    IMPORTANT:
        No Sigmoid here.
        BCEWithLogitsLoss applies sigmoid internally.
    """


    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout_rate: float = DROPOUT,
        pretrained: bool = False,
    ):

        super().__init__()



        # -----------------------------
        # Backbone
        # -----------------------------

        self.base_model = create_model(
            MODEL_NAME,
            pretrained=pretrained,
            num_classes=0
        )


        num_features = self.base_model.num_features



        # -----------------------------
        # Classification Head
        # -----------------------------

        self.classifier = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),

            nn.Flatten(),

            nn.Linear(
                num_features,
                512
            ),

            nn.SiLU(),


            # safer than BatchNorm for inference
            nn.BatchNorm1d(
                512
            ),


            nn.Dropout(
                dropout_rate
            ),


            # raw output
            nn.Linear(
                512,
                num_classes
            )

        )



    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:


        features = self.base_model.forward_features(
            x
        )


        logits = self.classifier(
            features
        )


        return logits.squeeze(1)



    # ---------------------------------
    # Transfer Learning Helpers
    # ---------------------------------


    def freeze_layers(self):

        """
        Freeze backbone.
        """


        for param in self.base_model.parameters():

            param.requires_grad = False



        # unfreeze last layers

        for param in list(
            self.base_model.parameters()
        )[-30:]:

            param.requires_grad = True





    def unfreeze_all(self):

        for param in self.parameters():

            param.requires_grad = True





    def freeze_all(self):

        for param in self.parameters():

            param.requires_grad = False






# ====================================
# MODEL LOADER
# ====================================


def load_model(
    weight_path: str = None,
    device: str = DEVICE,
):


    model = EfficientNetV2(
        pretrained=False
    )



    if weight_path:


        checkpoint = torch.load(
            weight_path,
            map_location=device
        )



        print("\n==============================")
        print("CHECKPOINT LOADING")
        print("==============================")


        print(
            "Checkpoint type:"
        )

        print(
            type(checkpoint)
        )



        if isinstance(
            checkpoint,
            dict
        ):



            if "model_state_dict" in checkpoint:


                print(
                    "Using model_state_dict"
                )


                state_dict = checkpoint[
                    "model_state_dict"
                ]


            else:


                print(
                    "Using direct state_dict"
                )


                state_dict = checkpoint



        else:


            state_dict = checkpoint




        model.load_state_dict(
            state_dict
        )


        print(
            "\nMODEL WEIGHTS LOADED SUCCESSFULLY"
        )




    model.to(
        device
    )


    model.eval()



    return model






# ====================================
# TEST
# ====================================


if __name__ == "__main__":


    model = EfficientNetV2()


    model.eval()



    dummy = torch.randn(
        1,
        3,
        224,
        224
    )



    with torch.no_grad():

        output = model(
            dummy
        )



    print(
        "Output:",
        output
    )


    print(
        "Shape:",
        output.shape
    )


    print(
        "\nModel initialized successfully."
    )