# Merkle Tree & Proof-of-Work in CUDA

A GPU implementation of two blockchain primitives, written in CUDA:

- **Merkle root** — hash a list of transactions and pairwise-combine them bottom-up into a single
  root digest.
- **Proof of work** — brute-force a `nonce` such that `SHA-256(block_content || nonce)` is below a
  given difficulty target, with the search space split across thousands of GPU threads.

SHA-256 itself is the public-domain `crypto-algorithms` implementation (B-Con), called from
`__device__` code.

## Repository contents

| File | Purpose |
|---|---|
| `utils.cu` | All device and host code: string helpers, SHA-256 wrapper, kernels, public entry points |
| `README.md` | This file |

> **Note:** `utils.cu` includes `utils.h`, which is **not committed**. The project does not build
> as-is — you must supply the header described below.

## Requirements

- CUDA Toolkit (11.0 or newer recommended) with `nvcc`
- An NVIDIA GPU supported by your CUDA Toolkit
- A 64-bit C/C++ toolchain supported by your CUDA version

## Expected `utils.h` contract

The header must provide the SHA-256 implementation used by `apply_sha256` plus the sizing
constants referenced by the kernels. At minimum:

```c
/* Types */
typedef unsigned char BYTE;

/* SHA-256 (B-Con crypto-algorithms) */
#define SHA256_BLOCK_SIZE 32   /* digest size in bytes */
#define SHA256_HASH_SIZE  32   /* size assumed for every hash slot in utils.cu */

typedef struct {
    BYTE data[64];
    uint32_t datalen;
    uint64_t bitlen;
    uint32_t state[8];
} SHA256_CTX;

void sha256_init(SHA256_CTX *ctx);
void sha256_update(SHA256_CTX *ctx, const BYTE data[], size_t len);
void sha256_final(SHA256_CTX *ctx, BYTE hash[]);

/* Block sizing used by find_nonce() */
#define BLOCK_SIZE  <max bytes of block_content + nonce string>
#define NONCE_SIZE  <max digits of a nonce string + 1>
```

Note the mismatch described under **Known limitations**: the kernels index hash slots with
`SHA256_HASH_SIZE` bytes, while `apply_sha256` writes a `2 * SHA256_HASH_SIZE + 1` byte hex string.
To use the code safely, every hash slot must be at least `2 * SHA256_HASH_SIZE + 1` bytes (65 for
SHA-256) and the stride used in `compute_transaction_hashes_kernel` / `combine_hashes_kernel` must
match.

## Build

Put `utils.h` next to `utils.cu`, then:

```bash
nvcc -O2 -o merkle utils.cu
```

There is no `Makefile` or `CMakeLists.txt`; add one if you extend the project.

## API

```c
/* Build the Merkle root of n transactions.
 * transaction_size : fixed byte size of each transaction (NUL-terminated ASCII)
 * max_transactions_in_a_block : upper bound used to size the hash buffers
 * merkle_root : output buffer of SHA256_HASH_SIZE bytes */
void construct_merkle_root(int transaction_size, BYTE *transactions,
                           int max_transactions_in_a_block, int n,
                           BYTE merkle_root[SHA256_HASH_SIZE]);

/* Search for a nonce whose block hash meets the difficulty target.
 * difficulty    : hex string target the hash must be <= (lexicographic compare)
 * max_nonce     : exclusive upper bound of the nonce range
 * current_length: length of block_content (nonce is appended after it)
 * Returns 0 and fills valid_nonce/block_hash on success, 1 if the range is exhausted. */
int find_nonce(BYTE *difficulty, uint32_t max_nonce, BYTE *block_content,
               size_t current_length, BYTE *block_hash, uint32_t *valid_nonce);

/* Allocate/free once to absorb CUDA context start-up cost. */
void warm_up_gpu(void);
```

Illustrative usage:

```c
BYTE transactions[MAX_TX][TX_SIZE];   /* NUL-terminated strings */
BYTE root[SHA256_HASH_SIZE];

construct_merkle_root(TX_SIZE, (BYTE *)transactions, MAX_TX, n, root);

uint32_t nonce;
BYTE hash[SHA256_HASH_SIZE * 2 + 1];
if (find_nonce(difficulty, UINT32_MAX, block, strlen((char *)block), hash, &nonce) == 0) {
    /* nonce valid, hash holds the winning digest */
}
```

## How it works

### Merkle root — `construct_merkle_root`

1. Allocate device buffers for transactions, the current hash level, and the next level; copy the
   transactions from host to device.
2. `compute_transaction_hashes_kernel` — one thread per transaction, 256 threads per block. Each
   thread hashes its transaction and writes the hex digest into its slot.
3. `combine_hashes_kernel` — one thread per parent node. It concatenates two child digests as
   strings, hashes the result, and writes the parent. When a level has an odd number of nodes, the
   last node is duplicated, so every level shrinks by `ceil(n / 2)`.
4. Repeat until one node remains, copy it back, and free everything.

Level sizes shrink geometrically, so the whole tree costs `O(n)` hashes plus `log₂(n)` kernel
launches.

### Proof of work — `find_nonce`

1. Copy the difficulty target, block content, and a `found_flag = 0` to the device.
2. Launch `find_nonce_kernel` with 256 threads per block and up to 65,535 blocks. The nonce range
   `[0, max_nonce)` is split evenly: thread `tid` scans `[tid·k, (tid+1)·k)`, with
   `k = ceil(max_nonce / total_threads)`. This keeps the search inside a single kernel launch even
   when the range is larger than the number of resident threads.
3. Each thread copies the block content into a private buffer, appends the nonce as decimal text,
   hashes it, and compares the digest against the target. Threads poll `found_flag` and return
   early once any thread succeeds, so the winner is written exactly once.
4. The host synchronises, reads the flag, and on success copies back the nonce and digest.

## Known limitations

These are real issues in the current code, listed so they are not mistaken for surprises:

- **Missing `utils.h`** — the repository cannot be compiled without supplying it.
- **Hash slot size** — hex SHA-256 needs 64 characters + NUL, but slots are indexed by
  `SHA256_HASH_SIZE` (32). As written, `apply_sha256` overwrites the neighbouring slot and the
  string helpers in `combine_hashes_kernel` read past the end of a slot.
- **Difficulty comparison** — `compare_hashes` compares ASCII hex characters and only the first
  `SHA256_HASH_SIZE` of them, rather than decoding to bytes and comparing the full big-endian
  digest.
- **No error handling** — `cudaMalloc` / `cudaMemcpy` / kernel launches are not checked, so failures
  surface as silent garbage or a later crash.
- **No tests** — there are no known-answer vectors for the Merkle root or the nonce search.

Contributions that fix any of the above are welcome; the build and API will stay the same.
