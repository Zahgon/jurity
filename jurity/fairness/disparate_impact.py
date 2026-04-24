# -*- coding: utf-8 -*-
# Copyright FMR LLC <opensource@fidelity.com>
# SPDX-License-Identifier: Apache-2.0

import warnings
from typing import List, Union

import numpy as np
import pandas as pd

from jurity.fairness.base import _BaseBinaryFairness, _BaseMultiClassMetric
from jurity.utils import check_and_convert_list_types
from jurity.utils import check_inputs
from jurity.utils import split_array_based_on_membership_label


class BinaryDisparateImpact(_BaseBinaryFairness):

    def __init__(self):
        super().__init__("Disparate Impact",
                         "Disparate Impact is the ratio of predictions for a 'positive' outcome in a binary "
                         "classification task between members of group 1 and group 2, respectively.",
                         lower_bound=0.8,
                         upper_bound=1.2,
                         ideal_value=1)

    @staticmethod
    def get_score(predictions: Union[List, np.ndarray, pd.DataFrame],
                  memberships: Union[List, np.ndarray, pd.DataFrame],
                  membership_label: Union[str, float, int] = 1) -> float:
        """
        Disparate Impact is the ratio of predictions for a "positive" outcome in a binary classification task
        between members of group 1 and group 2, respectively.

        .. math::

            \\frac{Pr(\\hat{Y} = 1 | D = \\text{group 1})}
                {Pr(\\hat{Y} = 1 | D = \\text{group 2})}

        Parameters
        ----------
        predictions: Union[List, np.ndarray, pd.Series]
            Binary predictions from some black-box classifier (0/1).
        memberships: Union[List, np.ndarray, pd.Series]
            Binary membership labels (0/1).
        membership_label: Union[str, float, int]
            Value indicating group membership.
            Default value is 1.

        Returns
        ----------
        Disparate impact between groups.
        """
        pass


class MultiDisparateImpact(_BaseMultiClassMetric):

    def __init__(self, list_of_classes):
        super().__init__("Disparate Impact",
                         "Measures the ratio of predictions for a 'positive' outcome in a \
                         classification task (One vs. Others) between members of group 1 and group 2, respectively.",
                         lower_bound=0.8,
                         upper_bound=1.2,
                         ideal_value=1,
                         list_of_classes=list_of_classes)

    def _binary_score(self, predictions, is_member, membership_label=1):
        pass
