# TEE Roadmap

The nine-day MVP does not implement enclave-backed aggregation yet.

The intended next step is to move server-side aggregation into an AWS Nitro Enclave, then persist:

- enclave measurement,
- attestation document,
- model round hash,
- participating hospital commitments.

This gives us a practical bridge from "privacy-preserving FL demo" to "attested privacy-preserving FL service."
