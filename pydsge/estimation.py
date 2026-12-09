#!/bin/python
# -*- coding: utf-8 -*-

import numpy as np
import logging
import pandas as pd
import os
import pathos
import time
import tqdm
from typing import NamedTuple
from emcwrap import get_prior
from .exceptions import InvalidProposalError, UnresolvedForecastError, UnresolvedRegimeError
from .filtering import get_ll
from .mpile import get_par, set_par
from .path_solver import resolve_regime_path_solver
from .regime_path import resolve_regime_fallback_digits


class ProposalEvaluation(NamedTuple):
    log_posterior: float
    log_prior: float
    log_likelihood: float | None
    outcome: str
    regime_l: int = -1
    regime_k: int = -1


def prep_estim(
    self,
    N=None,
    linear=None,
    load_R=False,
    seed=None,
    dispatch=False,
    ncores=None,
    l_max=3,
    k_max=16,
    dry_run=True,
    use_prior_transform=None,
    verbose=True,
    debug=False,
    verify_regime_path=True,
    regime_fallback_decimal_digits=...,
    regime_path_solver=None,
    **filterargs
):
    """Initializes the tools necessary for estimation

    During sampling, a zero prior density or an InvalidProposalError from
    the model yields a log posterior of minus infinity. Other exceptions
    propagate to the caller.

    ...

    Parameters
    ----------
    N : int, optional
        Number of ensemble members for the TEnKF. Defaults to 300 if no previous information is available.
    linear : bool, optional
        Whether a liniar or nonlinear filter is used. Defaults to False if no previous information is available.
    load_R : bool, optional
        Whether to load `filter.R` from prevous information.
    seed : bool, optional
        Random seed. Defaults to 0
    dispatch : bool, optional
        Whether to use a dispatcher to create jitted transition and observation functions. Defaults to False.
    verify_regime_path : bool, optional
        Check the inequality at every date on the regime grid. Defaults to True.
        The numerical safeguards for sensitive regimes apply with either setting.
    regime_fallback_decimal_digits : int or None, optional
        Significant decimal digits for regime recovery. Defaults to the model's
        setting (initially 200). With None, a required high-precision check
        raises UnresolvedRegimeError. The TEnKF has its own fallback_decimal_digits.
    regime_path_solver : str, optional
        Float64 path solver order for all proposals: 'band-lu', 'lu-band', 'band'
        or 'lu'. Omit to use the model setting (initially 'band-lu').
    verbose : bool/int, optional
        Whether display messages:
            0 - no messages
            1 - duration
            2 - duration & error messages
            3 - duration, error messages & vectors
            4 - maximum informative
    """

    import warnings

    digits = resolve_regime_fallback_digits(regime_fallback_decimal_digits, self.fdict)
    solver = resolve_regime_path_solver(regime_path_solver, self.fdict)
    # all that should be reproducible
    np.random.seed(seed)

    if N is None:
        if "filter_n" in self.fdict.keys():
            N = int(self.fdict["filter_n"])
        else:
            N = 300

    if linear is None:
        if "linear" in self.fdict.keys():
            linear = self.fdict["linear"]
        else:
            linear = False
    elif linear and linear != 'IF':
        l_max, k_max = 1, 0

    if seed is None:
        if "seed" in self.fdict.keys():
            seed = self.fdict["seed"]
        else:
            seed = 0

    if not "reduced_form" in filterargs:
        filterargs["reduced_form"] = True

    if use_prior_transform is None:
        if "use_prior_transform" in self.fdict.keys():
            use_prior_transform = self.fdict["use_prior_transform"]
        else:
            use_prior_transform = False

    self.fdict["filter_n"] = N
    self.fdict["linear"] = linear
    self.fdict["seed"] = seed
    self.fdict["use_prior_transform"] = use_prior_transform

    self.debug |= debug

    set_par(self, "prior_mean", verbose=verbose > 3, l_max=l_max, k_max=k_max,
            verify_regime_path=verify_regime_path, regime_fallback_decimal_digits=digits,
            regime_path_solver=solver)

    if linear and linear != 'IF':
        self.create_filter(ftype="KalmanFilter", **filterargs)
    elif linear == 'IF':
        self.create_filter(ftype="IF", **filterargs)
    else:
        self.create_filter(N=N, ftype="EnKF", **filterargs)

    if "filter_R" in self.fdict.keys():
        self.filter.R = self.fdict["filter_R"]
    elif load_R:
        raise AttributeError(
            "[estimation:]".ljust(15, " ") + "`filter.R` not in `fdict`."
        )

    # dry run before the fun beginns
    if dry_run:
        if np.isinf(get_ll(self, verbose=verbose > 3, dispatch=dispatch)):
            raise ValueError(
                "[estimation:]".ljust(15, " ") +
                "likelihood of initial values is zero."
            )

    if verbose:
        print(
            "[estimation:]".ljust(15, " ")
            + " Model operational. %s states, %s observables, %s shocks, %s data points."
            % (len(self.vv), len(self.observables), len(self.shocks), len(self.data))
        )

    prior = self.prior
    par_fix = self.par_fix.copy()
    prior_arg = self.prior_arg

    # add to class so that it can be stored later
    self.fdict["prior_names"] = [pp for pp in prior.keys()]

    self.ndim = len(prior.keys())

    pfrozen, lprior, bptrans, pinitv, bounds = get_prior(
        prior, verbose=verbose)
    self.fdict["frozen_prior"] = pfrozen
    self.fdict["prior_bounds"] = bounds
    self.fdict["init_value"] = pinitv

    if verbose:
        print(
            "[estimation:]".ljust(15, " ")
            + " %s priors detected. Adding parameters to the prior distribution."
            % self.ndim
        )

    def llike(parameters, par_fix, linear, verbose, seed, raise_on_unresolved=False, raise_on_invalid=False,
              *, ll_contributions=None):

        if ll_contributions is not None:
            ll_contributions.fill(np.nan)
        random_state = np.random.get_state()
        with warnings.catch_warnings():
            try:
                warnings.simplefilter("error", RuntimeWarning)

                np.random.seed(seed)

                par_fix[prior_arg] = parameters
                par_active_lst = list(par_fix)

                # the gen_sys and following part replicates call to set_par, redundant
                self.gen_sys(
                    par=par_active_lst, l_max=l_max, k_max=k_max, verbose=verbose > 3,
                    verify_regime_path=verify_regime_path, regime_fallback_decimal_digits=digits,
                    regime_path_solver=solver
                )
                self.filter.Q = self.QQ(self.ppar) @ self.QQ(self.ppar)

                return get_ll(self, verbose=verbose > 2, dispatch=dispatch, ll_contributions=ll_contributions)

            except InvalidProposalError as err:
                if raise_on_invalid:
                    raise
                if isinstance(err, UnresolvedRegimeError):
                    if raise_on_unresolved:
                        raise
                    logging.getLogger(__name__).warning("Rejecting proposal. %s", err)
                if verbose:
                    print("[llike:]".ljust(15, " ") +
                          " Failure. Error msg: %s" % err)
                    if verbose > 1:
                        pardict = get_par(self, full=False, asdict=True)
                        print(pardict)
                        self.box_check([*pardict.values()])

                return -np.inf
            finally:
                np.random.set_state(random_state)

    linear_pa = linear

    def lprob(
            par, par_fix=par_fix, linear=None, verbose=verbose > 1, temp=1, use_prior_transform=use_prior_transform,
            *, raise_on_unresolved=False, return_evaluation=False, ll_contributions=None):
        """Optionally report prior, untempered likelihood and known rejection causes.

        For TEnKF, a caller-owned float64 ll_contributions vector receives the
        untempered log densities in observation order. Unevaluated entries are NaN.
        """

        if ll_contributions is not None:
            ll_contributions.fill(np.nan)
        if use_prior_transform:
            par = bptrans(par)

        lp = lprior(par)

        if np.isneginf(lp):
            if verbose:
                print("[lprob:]".ljust(15, " ") + " prior is -inf.")
            return ProposalEvaluation(lp, lp, None, "outside_prior") if return_evaluation else lp
        if not np.isfinite(lp):
            raise FloatingPointError(f"Invalid log prior: {lp}.")

        if linear is None:
            linear = linear_pa

        if verbose:
            st = time.time()

        try:
            likelihood = llike(par, par_fix, linear, verbose, seed, raise_on_unresolved,
                               raise_on_invalid=return_evaluation, ll_contributions=ll_contributions) if temp else None
        except InvalidProposalError as err:
            if not return_evaluation:
                raise
            if isinstance(err, UnresolvedRegimeError):
                return ProposalEvaluation(-np.inf, lp, -np.inf, "unresolved_regime", *err.args)
            if isinstance(err, UnresolvedForecastError):
                return ProposalEvaluation(-np.inf, lp, -np.inf, "unresolved_forecast")
            return ProposalEvaluation(-np.inf, lp, -np.inf, "invalid_proposal")
        ll = likelihood * temp if temp else 0

        if np.isneginf(ll):
            return ProposalEvaluation(ll, lp, likelihood, "zero_likelihood") if return_evaluation else ll

        ll += lp
        if not np.isfinite(ll):
            raise FloatingPointError(f"Invalid log posterior: {ll}.")

        if verbose and verbose < 3:
            print(
                "[lprob:]".ljust(15, " ")
                + " Sample took %ss, ll is %s, temp is %s."
                % (np.round(time.time() - st, 3), np.round(ll, 4), np.round(temp, 4))
            )

        if return_evaluation:
            return ProposalEvaluation(ll, lp, likelihood, "evaluated" if temp else "prior_only")
        return ll

    # make functions accessible
    self.lprob = lprob
    self.llike = llike
    self.lprior = lprior
    self.bptrans = bptrans if use_prior_transform else None

    if not debug and (ncores is None or ncores):
        create_pool(self, ncores)
    else:
        self.pool = None

    return


def create_pool(self, ncores=None, threadpool_limit=None):
    """Creates a reusable pool

    Parameters
    ----------

    ncores : int, optional
        Number of cores. Defaults to pathos' default, which is the number of cores.
    threadpool_limit : int, optional
        Number of threads that numpy uses independently of pathos. Only used if `threadpoolctl` is installed. Defaults to one.
    """

    import pathos

    if hasattr(self, "pool"):
        ncores = ncores or self.pool.ncpus
        self.pool.close()
    else:
        # pools should carry their count with them
        ncores = ncores or pathos.multiprocessing.cpu_count()

    if threadpool_limit:
        self.threadpool_limit = threadpool_limit
    elif not hasattr(self, "threadpool_limit"):
        self.threadpool_limit = 1

    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=self.threadpool_limit)
    except ImportError:
        print(
            "[create_pool:]".ljust(15, " ")
            + " Could not import package `threadpoolctl` to limit numpy multithreading. This might reduce multiprocessing performance."
        )

    self.pool = pathos.pools.ProcessPool(ncores)
    self.pool.clear()

    return self.pool


@property
def mapper(self):

    if getattr(self, "pool", None) is not None and not self.debug:
        return self.pool.imap
    else:
        return map
