"""Pedersen commitment stub for gradient-update integrity.

Construction:  C = g^m · h^r  mod N
  N  — 1024-bit safe prime (RFC 5054 Appendix A, Group 1)
       Q = (N-1)/2 is also prime, so the subgroup of order Q is cryptographically hard.
  g  — generator 2 (standard for this group)
  h  — derived via h = g^x mod N where x = SHA-256("titania-pedersen-h-v1") mod Q,
       so no party knows the discrete log of h to base g (nothing-up-my-sleeve).
  m  — SHA-256 hash of the serialised parameter update, reduced mod Q
  r  — uniform random blinding factor in [1, Q-1]

Properties:
  Binding:  changing the committed parameters changes C (DLP hardness).
  Hiding:   C reveals nothing about m without r (uniform distribution in G).

Limitations (stub):
  • 1024-bit group is below the current 2048-bit recommendation; replace for production.
  • m is a hash of the parameters, not the parameters themselves embedded in the field.
    A future ZK proof would instead prove a relation over the committed field elements.
  • r is returned alongside C for local storage only; it must NEVER be sent to the server.
"""
from __future__ import annotations

import hashlib
import secrets

import numpy as np

# RFC 5054 Appendix A, 1024-bit MODP group (safe prime: Q = (N-1)/2 is also prime)
_N = int(
    "EEAF0AB9ADB38DD69C33F80AFA8FC5E8"
    "6072618775FF3C0B9EA2314C9C256576"
    "D674DF7496EA81D3383B4813D692C6E0"
    "E0D5D8E250B98BE48E495C1D6089DAD1"
    "5DC7D7B46154D6B6CE8EF4AD69B15D49"
    "82559B297BCF1885C529F566660E57EC"
    "68EDBC3C05726CC02FD4CBF4976EAA9A"
    "FD5138FE8376435B9FC61D2FC0EB06E3",
    16,
)
_Q = (_N - 1) // 2  # Also prime (safe prime property)
_G = 2

# h = g^x mod N where x is derived from a public context string.
# Nobody knows the discrete log of h to base g.
_h_exp = (
    int.from_bytes(hashlib.sha256(b"titania-pedersen-h-generator-v1").digest(), "big") % (_Q - 1)
) + 1  # ensure x in [1, Q-1]
_H = pow(_G, _h_exp, _N)


def _params_to_message(params: list[np.ndarray]) -> int:
    """Hash serialised parameters to an integer in Z_Q."""
    flat = np.concatenate([p.flatten().astype(np.float32) for p in params])
    digest = hashlib.sha256(flat.tobytes()).digest()
    return int.from_bytes(digest, "big") % _Q


def commit(params: list[np.ndarray]) -> tuple[str, str]:
    """Commit to model parameters.

    Returns (commitment_hex, randomness_hex).
    Store randomness_hex locally; send only commitment_hex to the server.
    """
    m = _params_to_message(params)
    r = (int.from_bytes(secrets.token_bytes(128), "big") % (_Q - 1)) + 1
    c = pow(_G, m, _N) * pow(_H, r, _N) % _N
    return format(c, "x"), format(r, "x")


def verify(params: list[np.ndarray], commitment_hex: str, randomness_hex: str) -> bool:
    """Verify that commitment_hex opens to params given randomness_hex."""
    m = _params_to_message(params)
    c = int(commitment_hex, 16)
    r = int(randomness_hex, 16)
    expected = pow(_G, m, _N) * pow(_H, r, _N) % _N
    return c == expected
