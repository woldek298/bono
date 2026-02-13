#define S1RUNS (sizeof(nps_all)/sizeof(uint32_t))
#define NLIFO 4

// 512 threads per block – lepsza occupancy dla RTX 5070 Ti
#if (LSIZELOG2 == 9)
__constant__ uint32_t nps_all[] = { 3, 3, 4, 5, 6, 6, 6, 7, 7 };
#else
#error "Use LSIZELOG2 == 9 for RTX 5070 Ti"
#endif


__global__ void sieve(uint32_t *gsieve_all,
                      uint32_t* offset_all,
                      uint2 *primes)
{
  __shared__ uint32_t sieve[SIZE + 32];   // padding przeciw bank conflicts
  
  const uint32_t id = threadIdx.x;
  const uint32_t stripe = blockIdx.x;
  const uint32_t line = blockIdx.y; 
  const uint32_t entry = SIZE*32*(stripe+STRIPES/2);

  const uint32_t* offset = &offset_all[PCOUNT*line];
  
  for (uint32_t i = id; i < SIZE; i += LSIZE)
    sieve[i] = 0;

  __syncthreads();
  
  uint32_t poff = 0;

#pragma unroll
  for(int b = 0; b < S1RUNS; b++) {

    uint32_t nps = nps_all[b];
    const uint32_t var = LSIZE >> nps;
    const uint32_t lpoff = id & (var-1);
    uint32_t ip = id >> (LSIZELOG2-nps);

    const uint2 tmp1 = primes[poff+ip];
    const uint32_t prime = tmp1.x;

    uint32_t pos = offset[poff+ip] & 0x7FFFFFFF;
    const uint32_t orb = ((offset[poff+ip] >> 31) ^ 0x1);

    poff += 1u << nps;

    uint64_t t = (uint64_t)entry * prime;
    pos += (uint32_t)(t % prime);

    pos %= prime;

    pos += lpoff * prime;

    uint4 vpos = {pos,
                  pos + var * prime,
                  pos + var*2 * prime,
                  pos + var*3 * prime};

    const uint32_t add = var*4*prime;

    while (vpos.w < SIZE*32) {

      uint32_t word = vpos.x >> 5;
      uint32_t bit  = orb << (vpos.x & 31);

      unsigned mask = __activemask();
      uint32_t warpOr = __reduce_or_sync(mask, bit);

      if ((threadIdx.x & 31) == 0)
        atomicOr(&sieve[word + (word >> 5)], warpOr);

      vpos.x += add;
      vpos.y += add;
      vpos.z += add;
      vpos.w += add;
    }
  }

  __syncthreads();

  uint32_t *gsieve = &gsieve_all[SIZE*(STRIPES/2*line + stripe)];

  for (uint32_t i = id; i < SIZE; i += LSIZE)
    gsieve[i] = sieve[i];
}



__global__ void s_sieve(const uint32_t *gsieve1,
                        const uint32_t* gsieve2,
                        fermat_t *found320,
                        fermat_t *found352,
                        uint32_t *fcount,
                        uint32_t hashid,
                        uint32_t hashSize,
                        uint32_t depth)
{
  const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t lane = threadIdx.x & 31;

  uint32_t tmp1[WIDTH];
#pragma unroll
  for (int i = 0; i < WIDTH; ++i)
    tmp1[i] = __ldg(&gsieve1[SIZE*STRIPES/2*i + id]);

#pragma unroll
  for (int start = 0; start <= WIDTH-TARGET; ++start){

    uint32_t maskv = 0;

#pragma unroll
    for (int line = 0; line < TARGET; ++line)
      maskv |= tmp1[start+line];

    bool condition = (maskv != 0xFFFFFFFF);

    unsigned warpMask = __ballot_sync(0xFFFFFFFF, condition);
    int hits = __popc(warpMask);

    int base = 0;

    if (lane == 0 && hits)
      base = atomicAdd(&fcount[0], hits);

    base = __shfl_sync(0xFFFFFFFF, base, 0);

    int localOffset = __popc(warpMask & ((1u << lane) - 1));

    if (condition) {

      unsigned bit = 31-__clz(~maskv);
      unsigned multiplier = bit + id*32 + SIZE*32*STRIPES/2;

      fermat_t info;
      info.index = multiplier;
      info.origin = start;
      info.chainpos = 0;
      info.type = 0;
      info.hashid = hashid;

      found320[base + localOffset] = info;
    }
  }
}
