from typing import Tuple

import torch
import torch.nn as nn

from .base import Trainer
from ..models import classifiers
from ..models import inverted


class MaxSoftmaxSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, beta):
        # Save the input tensor for backward pass
        ctx.save_for_backward(input)
        ctx.beta = beta

        # Perform the forward pass (select maximum value)
        max_val, _ = torch.max(input, dim=0)

        return max_val

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the saved input tensor
        input, = ctx.saved_tensors
        beta = ctx.beta

        # Compute the softmax over the input for gradient distribution
        softmax_grad = torch.softmax(input * beta, dim=0)

        # Multiply the incoming gradient (grad_output) by the softmax weights
        grad = grad_output * softmax_grad

        return grad, None


class SoftMaxPoolingTrainer(Trainer):
    def _get_milnet(self) -> nn.Module:
        i_classifier = classifiers.FCLayer(
            in_size=self.args.feats_size,
            out_size=self.args.num_classes
        ).cuda()

        model = i_classifier.cuda()

        return model

    def _run_model(
            self,
            bag_feats,
            bag_label
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, ins_prediction = self.milnet(bag_feats)
        ins_prediction = ins_prediction.squeeze(0)
        
        if self.args.criterion == 'cross_entropy_no_sigmoid':
            ins_prediction = torch.sigmoid(ins_prediction)

        max_prediction = MaxSoftmaxSTE.apply(
            ins_prediction, self.args.softmax_beta
        )

        max_loss = self.criterion(max_prediction.view(1, -1), bag_label.view(1, -1))
        loss = max_loss

        with torch.no_grad():
            if self.args.criterion != 'cross_entropy_no_sigmoid':
                bag_prediction = torch.sigmoid(max_prediction).squeeze().cpu().numpy()
                ins_prediction = torch.sigmoid(ins_prediction).squeeze().cpu().numpy()
            else:
                bag_prediction = max_prediction.squeeze().cpu().numpy()
                ins_prediction = ins_prediction.squeeze().cpu().numpy()
        return bag_prediction, loss, ins_prediction


class InvertedSoftMaxPoolingTrainer(SoftMaxPoolingTrainer):
    def _get_milnet(self) -> nn.Module:
        model = inverted.Inverted(self.args.feats_size, self.args.num_classes, \
             self.args.activation, self.args.dropout_inverted)
        model = model.cuda()
        return model
    
    def __str__(self):
        return 'InvertedSoftMaxPooling'