# Copyright (c) 2026. Licensed under the Apache License, Version 2.0.

"""Unit tests for striped_zigzag CP permutation bijection and load balance."""

import pytest
import torch

from qwen4_turbo.qwen4.qsa_cp import get_striped_zigzag_perm


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("seq_len", [4096, 16384, 32768])
def test_striped_zigzag_perm_is_exact_bijection(cp_size, seq_len):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stripe_un, stripe_re, stripe_size = get_striped_zigzag_perm(seq_len, cp_size, device)
    assert stripe_size > 0 and seq_len % stripe_size == 0
    n_stripes = seq_len // stripe_size
    assert stripe_un.shape == (n_stripes,)
    assert stripe_re.shape == (n_stripes,)
    arange = torch.arange(n_stripes, device=device, dtype=torch.int32)
    assert torch.equal(stripe_un[stripe_re.long()], arange)
    assert torch.equal(stripe_re[stripe_un.long()], arange)
