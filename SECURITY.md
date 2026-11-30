# Security

Do not disclose credentials or private deployment information in public reports. During anonymous review, use the submission's private/anonymous contact mechanism to report a concern.

The public neural loader uses tensor-only PyTorch checkpoint loading (`weights_only=True`) and validates the architecture/encoder contract. Use trusted model sources; checksums detect file changes but do not establish the identity or safety of a third party. The inherited pickle-based historical utilities are not the public CLI and should not load untrusted files. Keep all model/API credentials outside the repository.
