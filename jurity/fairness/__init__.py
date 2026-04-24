# -*- coding: utf-8 -*-
# Copyright FMR LLC <opensource@fidelity.com>
# SPDX-License-Identifier: Apache-2.0

import inspect
from typing import List, Union, Optional
from typing import NamedTuple

import numpy as np
import pandas as pd

from jurity.fairness.base import _BaseBinaryFairness
from jurity.fairness.base import _BaseMultiClassMetric
from jurity.utils import is_one_dimensional
from jurity.utils_proba import get_argmax_memberships
from jurity.utils_proba import get_bootstrap_results
from .average_odds import AverageOdds
from .disparate_impact import BinaryDisparateImpact, MultiDisparateImpact
from .equal_opportunity import EqualOpportunity
from .fnr_difference import FNRDifference
from .for_difference import FORDifference
from .generalized_entropy import GeneralizedEntropyIndex
from .predictive_equality import PredictiveEquality
from .statistical_parity import BinaryStatisticalParity, MultiStatisticalParity
from .theil_index import TheilIndex


class BinaryFairnessMetrics(NamedTuple):
    """
    Class containing a variety of fairness metrics for binary classification.
    """

    AverageOdds = AverageOdds
    DisparateImpact = BinaryDisparateImpact
    EqualOpportunity = EqualOpportunity
    FNRDifference = FNRDifference
    FORDifference = FORDifference
    GeneralizedEntropyIndex = GeneralizedEntropyIndex
    PredictiveEquality = PredictiveEquality
    StatisticalParity = BinaryStatisticalParity
    TheilIndex = TheilIndex

    @staticmethod
    def get_all_scores(labels: Union[List, np.ndarray, pd.Series],
                       predictions: Union[List, np.ndarray, pd.Series],
                       memberships: Union[List, np.ndarray, pd.Series],
                       surrogates: Union[List, np.ndarray, pd.Series] = None,
                       membership_labels: Union[str, float, int, List, np.array] = 1,
                       bootstrap_results: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Calculates and tabulates all fairness metric scores.
        Parameters
        ----------
        labels: Union[List, np.ndarray, pd.Series]
            Binary ground truth labels for each sample.
        predictions: Union[List, np.ndarray, pd.Series]
            Binary prediction for each sample from a black-box classifier binary (0/1).
        memberships: Union[List, np.ndarray, pd.Series, List[List], pd.DataFrame]
            Membership attribute for each sample.
                If deterministic, it is the binary label for each sample [0, 1, 0, ..., 1]
                If probabilistic, it is the likelihoods array of membership labels
                                  for each sample, i.e., a two-dim array [[0.6, 0.2, 0.2], ..., [..]]
        surrogates: Union[List, np.ndarray, pd.Series]
            Surrogate class attribute for each sample.
                If the membership is deterministic, surrogates are not needed.
                If the membership is probabilistic,
                    - if surrogates are given, inferred metrics are used
                                               to calculate the fairness metric as proposed in [1]_.
                    - when surrogates are not given, the arg max likelihood is used as the membership for each sample.
            Default is None.
        membership_labels: Union[int, float, str, List[int],np.array[int]]
            Labels indicating group membership.
                If the membership is deterministic, a single str/int is expected, e.g., 1.
                If the membership is probabilistic, a list or np.array of int is expected,
                                                    with the index of the protected groups in the memberships array,
                                                    e.g, [1, 2, 3], if 1-2-3 indexes are protected.
                Default value is 1 for deterministic case or [1] for probabilistic case.
        bootstrap_results: Optional[pd.DataFrame]
            A Pandas dataframe with inferred scores based surrogate class memberships.
            Default value is None.
            When given, other parameters will be discarded and bootstrap results will be used.
        Returns
        ----------
        Pandas data frame with all implemented binary fairness metrics.
        """
        pass

    @staticmethod
    def _get_score_logic(metric, name,
                         labels, predictions,
                         memberships, surrogates,
                         membership_labels, bootstrap_results):

        # Standard deterministic calculation
        pass


class MultiClassFairnessMetrics(NamedTuple):
    """
    Class containing a variety of fairness metrics for multi-class classification.
    """

    DisparateImpact = MultiDisparateImpact
    StatisticalParity = MultiStatisticalParity

    @staticmethod
    def get_all_scores(predictions: Union[List, np.ndarray, pd.Series],
                       is_member: Union[List, np.ndarray, pd.Series],
                       list_of_classes: List[str]):
        """
        Calculates and tabulates all of the fairness metric scores.

        Parameters
        ----------
        predictions: Union[List, np.ndarray, pd.Series]
            Binary predictions from some black-box classifier (0/1).
        is_member: Union[List, np.ndarray, pd.Series]
            Binary membership labels (0/1).
        list_of_classes: List[str]
            List with class labels.

        Returns
        ----------
        Pandas data frame with all implemented multi-class fairness metrics.
        """
        pass
