# Decode P2P KV release

For TCP and RDMA, retain the target KV during cancellation. Enter timed quarantine once the first CANCEL_READ broadcast has been submitted. Retry failed submissions while retaining the blocks. Worker acknowledgements gate lease queries. The default grace is 300,000 ms. Preserve the first quarantine deadline across repeated cancellation, transfer timeout, and lease-query retries. Release immediately if all ranks confirm physical stop. Otherwise release the target hold once at the cutoff, including when workers are unreachable, and record the unconfirmed release.
