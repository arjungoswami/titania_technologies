"""Anchor audit log entries to Ethereum Sepolia.

Each round's fit log is hashed (SHA-256 of its canonical JSON) and submitted
as calldata in a 0-ETH self-send. The on-chain tx hash and block number are
returned so the caller can embed them in the audit file.

Requires env vars:
  SEPOLIA_RPC_URL      — HTTP(S) RPC endpoint (Infura / Alchemy / public)
  ANCHOR_PRIVATE_KEY   — hex private key for the anchoring wallet (needs Sepolia ETH for gas)

If either var is absent, anchor_to_chain() returns None and anchoring is skipped.
"""
from __future__ import annotations

import hashlib
import json
import os


_last_nonce: int | None = None


def canonical_bytes(payload: dict) -> bytes:
    """Deterministic UTF-8 JSON encoding used for hashing."""
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def anchor_to_chain(payload: dict) -> dict | None:  # noqa: PLR0911
    """Hash payload and record the digest on Sepolia as transaction calldata.

    Returns a dict with tx_hash, block, and chain on success, or None if
    anchoring is not configured or fails.
    """
    global _last_nonce

    rpc_url = os.getenv("SEPOLIA_RPC_URL")
    private_key = os.getenv("ANCHOR_PRIVATE_KEY")
    if not rpc_url or not private_key:
        return None

    try:
        import warnings
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="websockets.*")
        from web3 import Web3

        w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not w3.is_connected():
            print("[anchor] WARNING: cannot connect to Sepolia RPC — skipping anchor")
            return None

        account = w3.eth.account.from_key(private_key)
        digest = hashlib.sha256(canonical_bytes(payload)).digest()

        priority_fee = w3.to_wei(1, "gwei")
        base_fee = w3.eth.get_block("latest")["baseFeePerGas"]
        max_fee = base_fee * 2 + priority_fee

        # Start from whichever nonce is higher: what the RPC reports (pending)
        # or one above the last nonce we used locally. Retry up to 3 times,
        # incrementing on nonce-too-low rejections from the node.
        rpc_nonce = w3.eth.get_transaction_count(account.address, "pending")
        nonce = max(rpc_nonce, (_last_nonce + 1) if _last_nonce is not None else rpc_nonce)

        for attempt in range(3):
            _last_nonce = nonce
            tx = {
                "from": account.address,
                "to": account.address,
                "value": 0,
                "data": digest,
                "nonce": nonce,
                "gas": 30000,
                "maxFeePerGas": max_fee,
                "maxPriorityFeePerGas": priority_fee,
                "chainId": 11155111,  # Sepolia
            }
            try:
                signed = account.sign_transaction(tx)
                tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
                break
            except Exception as exc:
                if "nonce" in str(exc).lower() and attempt < 2:
                    nonce += 1
                    continue
                raise

        receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
        result = {
            "tx_hash": tx_hash.hex(),
            "block": receipt["blockNumber"],
            "chain": "sepolia",
        }
        print(f"[anchor] Round anchored on Sepolia → tx {result['tx_hash'][:18]}… block {result['block']}")
        return result

    except Exception as exc:
        print(f"[anchor] WARNING: anchoring failed — {exc}")
        return None
