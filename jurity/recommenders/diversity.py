# -*- coding: utf-8 -*-
# Copyright FMR LLC <opensource@fidelity.com>
# SPDX-License-Identifier: Apache-2.0

from typing import Union, Callable, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, pairwise_distances_chunked
import warnings
from jurity.utils import Constants, tocsr, sample_users, get_sorted_clicks, check_true
from jurity.recommenders.base import _BaseRecommenders


def interlist_diversity(predicted_results: pd.DataFrame, click_column: str, k: int,
                        user_id_column: str = Constants.user_id, item_id_column: str = Constants.item_id,
                        user_sample_size: Union[int, float, None] = 10000, seed: int = Constants.default_seed,
                        metric: Union[str, Callable] = 'cosine', num_runs: int = 10, n_jobs: int = 1,
                        working_memory: int = None) -> Tuple[float, int]:
    """
    Inter-List Diversity@k measures the inter-list diversity of the recommendations when only k recommendations are
    made to the user. It measures how user's lists of recommendations are different from each other. This metric has a
    range in :math:`[0, 1]`. The higher this metric is, the more diversified lists of items are recommended to different
    users. Let :math:`U` denote the set of :math:`N` unique users, :math:`u_i`, :math:`u_j \in U` denote the i-th and
    j-th user in the user set, :math:`i, j \in \{1,2,\cdots,N\}`. :math:`R_{u_i}` is the binary indicator vector
    representing provided recommendations for :math:`u_i`. :math:`I` is the set of all unique user pairs,
    :math:`\\forall~i<j, \{u_i, u_j\} \in I`.

    .. math::
            Inter \mbox{-} list~diversity = \\frac{\sum_{i,j, \{u_i, u_j\} \in I}(cosine\_distance(R_{u_i}, R_{u_j}))}{|I|}

    By default, the reported metric is averaged over a number of ``num_runs`` (default=10) evaluations with each run
    using ``user_sample_size`` (default=10000) users, to ease the computing process and meanwhile get close
    approximation of this metric. When ``user_sample_size=None``, all users will be used in evaluation.

    Parameters
    ----------
    predicted_results: pd.DataFrame
        Recommendations data frame with (user_id, item_id, score) in each row.
    k: int
        Top-k recommendations to consider.
    user_id_column: str
        User id column name.
    item_id_column: str
        Item id column name.
    click_column: str
        Recommendation score column name.
    user_sample_size: Union[int, float, None]
        When input is an integer, it defines the number of randomly sampled users. When input is float, it defines the
        proportion of users to randomly sample for evaluation. If it is None, all users are included. Default=10,000.
    seed: int
        The seed used to create random state.
    metric: Union[str, Callable]
        Default = 'cosine'. The distance metric leveraged by sklearn.metrics.pairwise_distances_chunked.
        The metric to use when calculating distance between instances in a feature array.
        If metric is a string, it must be one of the options allowed by scipy.spatial.distance.pdist for its metric
        parameter, or a metric listed in pairwise.PAIRWISE_DISTANCE_FUNCTIONS. If metric is a callable function,
        it is called on each pair of instances (rows) and the resulting value recorded.
        The callable should take two arrays from X as input and return a value indicating the distance between them.
    num_runs: int
        num_runs is used to report the approximation of Inter-List Diversity over multiple runs on smaller
        samples of users, default=10, for a speed-up on evaluations. The sampling size is defined by
        user_sample_size. The final result is averaged over the multiple runs.
    n_jobs: int
        Number of jobs to use for computation in parallel, leveraged by sklearn.metrics.pairwise_distances_chunked.
        -1 means using all processors. Default=1.
    working_memory: Union[int, None]
        Maximum memory for temporary distance matrix chunks, leveraged by sklearn.metrics.pairwise_distances_chunked.
        Example input: working_memory = 1024. When None (default), the value of sklearn.get_config()['working_memory'],
        i.e. 1024M, is used.

    Returns
    -------
    Inter-list diversity metric, number of unique users as the support to get the metric
    """
    pass


def reduce_func(D_chunk, start):
    """
    The function which is applied on each chunk of the distance matrix, reducing it to needed values.
    reduce_func(D_chunk, start) is called repeatedly, where D_chunk is a contiguous vertical slice of the pairwise
    distance matrix, starting at row start. It should return one of: None; an array, a list, or a sparse matrix of
    length D_chunk.shape[0]; or a tuple of such objects. Returning None is useful for in-place operations,
    rather than reductions.
    """
    pass


class InterListDiversity:
    """Inter-List Diversity@k

    Inter-List Diversity@k measures the inter-list diversity of the recommendations when only k recommendations are
    made to the user. It measures how user's lists of recommendations are different from each other. This metric has a
    range in :math:`[0, 1]`. The higher this metric is, the more diversified lists of items are recommended to different
    users. Let :math:`U` denote the set of :math:`N` unique users, :math:`u_i`, :math:`u_j \in U` denote the i-th and
    j-th user in the user set, :math:`i, j \in \{1,2,\cdots,N\}`. :math:`R_{u_i}` is the binary indicator vector
    representing provided recommendations for :math:`u_i`. :math:`I` is the set of all unique user pairs,
    :math:`\\forall~i<j, \{u_i, u_j\} \in I`.

    .. math::
            Inter \mbox{-} list~diversity = \\frac{\sum_{i,j, \{u_i, u_j\} \in I}(cosine\_distance(R_{u_i}, R_{u_j}))}{|I|}

    By default, the reported metric is averaged over a number of ``num_runs`` (default=10) evaluations with each run
    using ``user_sample_size`` (default=10000) users, to ease the computing process and meanwhile get close
    approximation of this metric. When ``user_sample_size=None``, all users will be used in evaluation.
    """

    def __init__(self, click_column, k: int = None, user_id_column: str = Constants.user_id,
                 item_id_column: str = Constants.item_id, user_sample_size: Union[int, float] = 10000,
                 seed: int = Constants.default_seed, metric: Union[str, Callable] = 'cosine', num_runs: int = 10,
                 n_jobs: int = 1, working_memory: int = None):
        """Initialize the parameters for Inter-List Diversity metric.

        Parameters
        ----------
        click_column: str
            Recommendation score column name.
        k: int
            Top-k recommendations to consider.
        user_id_column: str
            User id column name.
        item_id_column: str
            Item id column name.
        user_sample_size: Union[int, float, None]
            When input is an integer, it defines the number of randomly sampled users. When input is float, it defines
            the proportion of users to randomly sample for evaluation. If it is None, all users are included.
            Default=10,000.
        seed: int
            The seed used to create random state.
        metric: Union[str, Callable]
            Default = 'cosine'. The distance metric leveraged by sklearn.metrics.pairwise_distances_chunked.
            The metric to use when calculating distance between instances in a feature array.
            If metric is a string, it must be one of the options allowed by scipy.spatial.distance.pdist for its metric
            parameter, or a metric listed in pairwise.PAIRWISE_DISTANCE_FUNCTIONS. If metric is a callable function,
            it is called on each pair of instances (rows) and the resulting value recorded.
            The callable should take two arrays from X as input and return a value indicating the distance between them.
        num_runs: int
            num_runs is used to report the approximation of Inter-List Diversity over multiple runs on smaller
            samples of users, default=10, for a speed-up on evaluations. The sampling size is defined by
            user_sample_size. The final result is averaged over the multiple runs.
        n_jobs: int
            Number of jobs to use for computation in parallel, leveraged by sklearn.metrics.pairwise_distances_chunked.
            -1 means using all processors. Default=1.
        working_memory: Union[int, None]
            Maximum memory for temporary distance matrix chunks, leveraged by sklearn.metrics.pairwise_distances_chunked.
            When None (default), the value of sklearn.get_config()['working_memory'], i.e. 1024M, is used.
        """

        self.user_id_column = user_id_column
        self.item_id_column = item_id_column
        self.click_column = click_column
        self.k = k
        self.user_sample_size = user_sample_size
        self.seed = seed
        self.metric = metric
        self.num_runs = num_runs
        self.n_jobs = n_jobs
        self.working_memory = working_memory

        self._validate_arguments()

    def get_score(self, actual_results: pd.DataFrame, predicted_results: pd.DataFrame, batch_accumulate: bool = False,
                  return_extended_results: bool = False) -> Union[float, dict]:
        """Evaluates the current metric on the given data.

        Parameters
        ---------
        actual_results: Ignored.
            Ignored for calculating Inter-List Diversity while it is kept for making the API design consistent across
            different recommender metrics.
        predicted_results: pd.DataFrame
            A pandas DataFrame for the recommended user item interaction data, captured from a recommendation algorithm.
            The DataFrame should contain a minimum of two columns, including self._user_id_column, self._item_id_column,
            and anything else the metric may need. Each row contains the interaction of one user with one item, and the
            scores associated with this interaction. There can be multiple interactions per user, and there can be
            multiple users per DataFrame. However, the interactions for a specific user must be contained within a
            single DataFrame.
        batch_accumulate: bool
            Should not be True for calculating Inter-List Diversity while it is kept for making the API design
            consistent across different recommender metrics.
        return_extended_results: bool
            Whether the extended results such as the support should also be returned. If specified, the returned results
            will be of type ``dict``. Inter-list diversity currently returns ``Inter-List Diversity`` and
            the ``support``, which is the number of unique users to calculate it.

        Returns
        -------
        metric: Union[float, dict]
            The averaged result(s). The return type is determined by ``return_extended_results`` parameters.
        """
        pass

    def _validate_arguments(self):
        """Validate arguments for Inter-List Diversity"""
        pass

    def __str__(self):
        return 'Inter-List Diversity@{}'.format(self.k)


def intralist_diversity(predicted_results: pd.DataFrame, item_features: pd.DataFrame, click_column: str, k: int,
                        user_id_column: str = Constants.user_id, item_id_column: str = Constants.item_id,
                        user_sample_size: Union[int, float, None] = 10000, seed: int = Constants.default_seed,
                        metric: Union[str, Callable] = 'cosine', n_jobs: int = 1, num_runs: int = 10):
    """
    Intra-List Diversity@k measures the intra-list diversity of the recommendations when only k recommendations are
    made to the user. Given a list of items recommended to one user and the item features, the averaged pairwise cosine
    distances of items is calculated. Then the results from all users are averaged as the metric Intra-List Diversity@k.
    This metric has a range in :math:`[0, 1]`. The higher this metric is, the more diversified
    items are recommended to each user. Let :math:`U` denote the set of :math:`N` unique users, :math:`u_i` denote
    the i-th user in the user set, :math:`i \in \{1,2,\cdots,N\}`. :math:`v_p^{u_i}`, :math:`v_q^{u_i}` are the
    item features of the p-th and q-th item in the list of items recommended to :math:`u_i`,
    :math:`p, q \in \{0,1,\cdots,k-1\}`. :math:`I^{u_i}` is the set of all unique pairs of item indices for :math:`u_i`,
    :math:`\\forall~p<q, \{p, q\} \in I^{u_i}`.

    .. math::
            Intra\mbox{-} list~diversity = \\frac{1}{N}\sum_{i=1}^N \\frac{\sum_{p, q, \{p, q\} \in I^{u_i}}(cosine\_distance(v_p^{u_i}, v_q^{u_i}))}{|I^{u_i}|}

    By default, the reported metric is averaged over a number of ``num_runs`` (default=10) evaluations with each run
    using ``user_sample_size`` (default=10000) users, to ease the computing process and meanwhile get close
    approximation of this metric. When ``user_sample_size=None``, all users will be used in evaluation.

    Parameters
    ----------
    predicted_results: pd.DataFrame
        Recommendations data frame with (user_id, item_id, score) in each row.
    item_features: pd.DataFrame
        features data frame with (item_id, feature_1, feature_2, ..., feature_n) in each row.
    k: int
        Top-k recommendations to consider.
    user_id_column: str
        User id column name.
    item_id_column: str
        Item id column name.
    click_column: str
        Recommendation score column name.
    user_sample_size: Union[int, float, None]
        When input is an integer, it defines the number of randomly sampled users. When input is float, it defines the
        proportion of users to randomly sample for evaluation. If it is None, all users are included. Default=10,000.
    seed: int
        The seed used to create random state.
    metric: Union[str, Callable]
        Default = 'cosine'. The distance metric leveraged by sklearn.metrics.pairwise_distances_chunked.
        The metric to use when calculating distance between instances in a feature array.
        If metric is a string, it must be one of the options allowed by scipy.spatial.distance.pdist for its metric
        parameter, or a metric listed in pairwise.PAIRWISE_DISTANCE_FUNCTIONS. If metric is a callable function,
        it is called on each pair of instances (rows) and the resulting value recorded.
        The callable should take two arrays from X as input and return a value indicating the distance between them.
    num_runs: int
        num_runs is used to report the approximation of Intra-List Diversity over multiple runs on smaller
        samples of users, default=10, for a speed-up on evaluations. The sampling size is defined by
        user_sample_size. The final result is averaged over the multiple runs.
    n_jobs: int
        Number of jobs to use for computation in parallel, leveraged by sklearn.metrics.pairwise_distances.
        -1 means using all processors. Default=1.

    Returns
    -------
    Intra-list diversity metric, number of unique users as the support to get the metric
    """
    pass


class IntraListDiversity(_BaseRecommenders):
    """Intra-List Diversity@k

    Intra-List Diversity@k measures the intra-list diversity of the recommendations when only k recommendations are
    made to the user. Given a list of items recommended to one user and the item features, the averaged pairwise cosine
    distances of items is calculated. Then the results from all users are averaged as the metric Intra-List Diversity@k.
    This metric has a range in :math:`[0, 1]`. The higher this metric is, the more diversified
    items are recommended to each user. Let :math:`U` denote the set of :math:`N` unique users, :math:`u_i` denote
    the i-th user in the user set, :math:`i \in \{1,2,\cdots,N\}`. :math:`v_p^{u_i}`, :math:`v_q^{u_i}` are the
    item features of the p-th and q-th item in the list of items recommended to :math:`u_i`,
    :math:`p, q \in \{0,1,\cdots,k-1\}`. :math:`I^{u_i}` is the set of all unique pairs of item indices for :math:`u_i`,
    :math:`\\forall~p<q, \{p, q\} \in I^{u_i}`.

    .. math::
            Intra\mbox{-} list~diversity = \\frac{1}{N}\sum_{i=1}^N \\frac{\sum_{p, q, \{p, q\} \in I^{u_i}}(cosine\_distance(v_p^{u_i}, v_q^{u_i}))}{|I^{u_i}|}

    By default, the reported metric is averaged over a number of ``num_runs`` (default=10) evaluations with each run
    using ``user_sample_size`` (default=10000) users, to ease the computing process and meanwhile get close
    approximation of this metric. When ``user_sample_size=None``, all users will be used in evaluation.
    """

    def __init__(self, item_features: pd.DataFrame, click_column, k: int = None,
                 user_id_column: str = Constants.user_id,
                 item_id_column: str = Constants.item_id, user_sample_size: Union[int, float] = 10000,
                 seed: int = Constants.default_seed, metric: Union[str, Callable] = 'cosine', n_jobs: int = 1, num_runs: int = 10):
        """Initialize the parameters for Intra-List Diversity metric.

        Parameters
        ----------
        item_features: pd.DataFrame
            features data frame with (item_id, feature_1, feature_2, ..., feature_n) in each row.
        click_column: str
            Recommendation score column name.
        k: int
            Top-k recommendations to consider.
        user_id_column: str
            User id column name.
        item_id_column: str
            Item id column name.
        user_sample_size: Union[int, float, None]
            When input is an integer, it defines the number of randomly sampled users. When input is float, it defines
            the proportion of users to randomly sample for evaluation. If it is None, all users are included.
            Default=10,000.
        seed: int
            The seed used to create random state.
        metric: Union[str, Callable]
            Default = 'cosine'. The distance metric leveraged by sklearn.metrics.pairwise_distances_chunked.
            The metric to use when calculating distance between instances in a feature array.
            If metric is a string, it must be one of the options allowed by scipy.spatial.distance.pdist for its metric
            parameter, or a metric listed in pairwise.PAIRWISE_DISTANCE_FUNCTIONS. If metric is a callable function,
            it is called on each pair of instances (rows) and the resulting value recorded.
            The callable should take two arrays from X as input and return a value indicating the distance between them.
        num_runs: int
            num_runs is used to report the approximation of Intra-List Diversity over multiple runs on smaller
            samples of users, default=10, for a speed-up on evaluations. The sampling size is defined by
            user_sample_size. The final result is averaged over the multiple runs.
        n_jobs: int
            Number of jobs to use for computation in parallel, leveraged by sklearn.metrics.pairwise_distances.
            -1 means using all processors. Default=1.
        
        """
        super().__init__(user_id_column=user_id_column, item_id_column=item_id_column)
       
        self.item_features = item_features
        self.click_column = click_column
        self.k = k
        self.user_sample_size = user_sample_size
        self.seed = seed
        self.metric = metric
        self.num_runs = num_runs
        self.n_jobs = n_jobs
        self._validate_arguments()

    def get_score(self, actual_results: pd.DataFrame, predicted_results: pd.DataFrame, batch_accumulate: bool = False,
                  return_extended_results: bool = False) -> Union[float, dict]:
        """Evaluates the current metric on the given data.

        Parameters
        ---------
        predicted_results: pd.DataFrame
            A pandas DataFrame for the recommended user item interaction data, captured from a recommendation algorithm.
            The DataFrame should contain a minimum of two columns, including self._user_id_column, self._item_id_column,
            and anything else the metric may need. Each row contains the interaction of one user with one item, and the
            scores associated with this interaction. There can be multiple interactions per user, and there can be
            multiple users per DataFrame. However, the interactions for a specific user must be contained within a
            single DataFrame.
        batch_accumulate: bool
            Should not be True for calculating Intra-List Diversity while it is kept for making the API design
            consistent across different recommender metrics.
        return_extended_results: bool
            Whether the extended results such as the support should also be returned. If specified, the returned results
            will be of type ``dict``. Intra-list diversity currently returns ``Intra-List Diversity`` and
            the ``support``, which is the number of unique users to calculate it.

        Returns
        -------
        metric: Union[float, dict]
            The averaged result(s). The return type is determined by ``return_extended_results`` parameters.
        """
        pass

    def _get_extended_results(self, results: List[np.ndarray]) -> dict:
        pass

    def _validate_arguments(self):
        """Validate arguments for Intra-List Diversity"""
        pass

    def __str__(self):
        return 'Intra-List Diversity@{}'.format(self.k)
