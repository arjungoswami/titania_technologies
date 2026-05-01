import os
from audit.anchor import anchor_to_chain

print("RPC:", os.getenv("SEPOLIA_RPC_URL", "NOT SET"))
print("KEY:", "SET" if os.getenv("ANCHOR_PRIVATE_KEY") else "NOT SET")
result = anchor_to_chain({"test": "ping", "round": 0})
print("Result:", result)
