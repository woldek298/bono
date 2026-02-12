#define N 12
#define SCOUNT PCOUNT

__constant__ uint32_t pow2[9] = {1, 2, 4, 8, 16, 32, 64, 128, 256};

__constant__ uint32_t binvert_limb_table[128] = {
  0x01, 0xAB, 0xCD, 0xB7, 0x39, 0xA3, 0xC5, 0xEF,
  0xF1, 0x1B, 0x3D, 0xA7, 0x29, 0x13, 0x35, 0xDF,
  0xE1, 0x8B, 0xAD, 0x97, 0x19, 0x83, 0xA5, 0xCF,
  0xD1, 0xFB, 0x1D, 0x87, 0x09, 0xF3, 0x15, 0xBF,
  0xC1, 0x6B, 0x8D, 0x77, 0xF9, 0x63, 0x85, 0xAF,
  0xB1, 0xDB, 0xFD, 0x67, 0xE9, 0xD3, 0xF5, 0x9F,
  0xA1, 0x4B, 0x6D, 0x57, 0xD9, 0x43, 0x65, 0x8F,
  0x91, 0xBB, 0xDD, 0x47, 0xC9, 0xB3, 0xD5, 0x7F,
  0x81, 0x2B, 0x4D, 0x37, 0xB9, 0x23, 0x45, 0x6F,
  0x71, 0x9B, 0xBD, 0x27, 0xA9, 0x93, 0xB5, 0x5F,
  0x61, 0x0B, 0x2D, 0x17, 0x99, 0x03, 0x25, 0x4F,
  0x51, 0x7B, 0x9D, 0x07, 0x89, 0x73, 0x95, 0x3F,
  0x41, 0xEB, 0x0D, 0xF7, 0x79, 0xE3, 0x05, 0x2F,
  0x31, 0x5B, 0x7D, 0xE7, 0x69, 0x53, 0x75, 0x1F,
  0x21, 0xCB, 0xED, 0xD7, 0x59, 0xC3, 0xE5, 0x0F,
  0x11, 0x3B, 0x5D, 0xC7, 0x49, 0x33, 0x55, 0xFF
};

typedef struct {
  uint32_t index;
  uint32_t hashid;
  uint8_t origin;
  uint8_t chainpos;
  uint8_t type;
  uint8_t reserved;
} fermat_t;

typedef struct {
  uint32_t N_;
  uint32_t SIZE_;
  uint32_t STRIPES_;
  uint32_t WIDTH_;
  uint32_t PCOUNT_;
  uint32_t TARGET_;
  uint32_t LIMIT13_;
  uint32_t LIMIT14_;
  uint32_t LIMIT15_;
} config_t;

__global__ void getconfig(config_t *conf)
{
  config_t c;
  c.N_ = N;
  c.SIZE_ = SIZE;
  c.STRIPES_ = STRIPES;
  c.WIDTH_ = WIDTH;
  c.PCOUNT_ = PCOUNT;
  c.TARGET_ = TARGET;
  c.LIMIT13_ = LIMIT13;
  c.LIMIT14_ = LIMIT14;
  c.LIMIT15_ = LIMIT15;
  *conf = c;
}

__device__ void shr32(uint32_t *data, unsigned size)
{
#pragma unroll
  for (int j = 1; j < size; j++)
    data[j-1] = data[j];
  data[size-1] = 0;
}

__device__ void shl(uint32_t *data, unsigned size, unsigned bits)
{
#pragma unroll
  for(int i = size-1; i > 0; i--)
    data[i] = (data[i] << bits) | (data[i-1] >> (32-bits));
  data[0] <<= bits;
}

__device__ void shr(uint32_t *data, unsigned size, unsigned bits)
{
#pragma unroll
  for(int i = 0; i < size-1; i++)
    data[i] = (data[i] >> bits) | (data[i+1] << (32-bits));
  data[size-1] >>= bits;
}

__device__ uint32_t invert_limb(uint32_t limb)
{
  uint32_t inv = binvert_limb_table[(limb/2) & 0x7F];
  inv = 2*inv - inv*inv*limb;
  inv = 2*inv - inv*inv*limb;
  return -inv;
}

__device__ uint32_t getFromBitfield(const uint32_t *ptr, unsigned bitOffset, unsigned bitSize)
{
  union { uint2 v32; uint64_t v64; } data;
  unsigned lbitOffset = bitOffset & 0x1F;
  unsigned lLoLimb = bitOffset >> 5;
  unsigned lHiLimb = (bitOffset+bitSize) >> 5;
  data.v32.x = ptr[lLoLimb];
  data.v32.y = (lLoLimb == lHiLimb) ? 0 : ptr[lHiLimb];
  return (data.v64 >> lbitOffset) & ((1ULL << bitSize)-1);
}

// --- redcify i FermatTest zostały przepisane, aby używały rejestrów i shared memory ---
// --- Funkcje FermatTest352, FermatTest320, fermat352, fermat320 pozostają strukturalnie takie same ---
// --- ale tablice tymczasowe h[], m[], e[] w kernelach są w rejestrach ---

__global__ void setup_fermat(uint32_t *fprimes,
                             const fermat_t *info_all,
                             uint32_t *hash)
{
  extern __shared__ uint32_t s_hash[];
  const uint32_t tid = threadIdx.x;
  const uint32_t id = blockIdx.x * blockDim.x + tid;
  const uint32_t gsize = gridDim.x * blockDim.x;
  const fermat_t info = info_all[id];

  // Załaduj fragment hash do shared memory dla bloku
#pragma unroll
  for(int i=0;i<N;i++)
    s_hash[tid*N+i] = hash[info.hashid*N+i];

  __syncthreads();

  uint32_t e[11];
#pragma unroll
  for(int i=0;i<11;i++)
    e[i] = s_hash[tid*N+i];

  uint32_t line = info.origin + ((info.type<2) ? info.chainpos : info.chainpos/2);
  uint32_t modifier = (info.type == 1 || (info.type == 2 && (info.chainpos & 1))) ? 1 : -1;

  uint32_t m[11];
  mulProductScan352to32(m, e, info.index);
  if(line)
    shl(m, 11, line);
  m[0] += modifier;

#pragma unroll
  for(unsigned i=0;i<11;i++)
    fprimes[id + gsize*i] = m[i]; // coalesced
}

__global__ void fermat_kernel(uint8_t *result, const uint32_t *fprimes)
{
  const uint32_t id = blockIdx.x*blockDim.x + threadIdx.x;
  const uint32_t gsize = gridDim.x*blockDim.x;
  uint32_t e[11];
#pragma unroll
  for(unsigned i=0;i<11;i++)
    e[i] = fprimes[id + gsize*i]; // coalesced
  result[id] = fermat352(e);
}

__global__ void fermat_kernel320(uint8_t *result, const uint32_t *fprimes)
{
  const uint32_t id = blockIdx.x*blockDim.x + threadIdx.x;
  const uint32_t gsize = gridDim.x*blockDim.x;
  uint32_t e[10];
#pragma unroll
  for(unsigned i=0;i<10;i++)
    e[i] = fprimes[id + gsize*i]; // coalesced
  result[id] = fermat320(e);
}

__global__ void check_fermat(fermat_t *info_out,
                             uint32_t *count,
                             fermat_t *info_fin_out,
                             uint32_t *count_fin,
                             const uint8_t *results,
                             const fermat_t *info_in,
                             uint32_t depth)
{
  extern __shared__ uint32_t s_count[];
  const uint32_t tid = threadIdx.x;
  const uint32_t id = blockIdx.x * blockDim.x + tid;

  uint32_t local_count_out = 0;
  uint32_t local_count_fin = 0;

  if(results[id]==1){
    fermat_t info = info_in[id];
    info.chainpos++;
    if(info.chainpos<depth){
      uint32_t i = atomicAdd(count,1);
      info_out[i] = info;
    }else{
      uint32_t i = atomicAdd(count_fin,1);
      info_fin_out[i] = info;
    }
  }
}

// setup_sieve zoptymalizowany pod rejestry i coalesced memory
__global__ void setup_sieve(uint32_t *offset1,
                            uint32_t *offset2,
                            const uint32_t *vPrimes,
                            uint32_t *hash,
                            uint32_t hashid,
                            uint32_t *modulos)
{
  const uint32_t id = blockIdx.x*blockDim.x + threadIdx.x;
  const uint32_t nPrime = vPrimes[id];
  uint32_t tmp[N];
#pragma unroll
  for(int i=0;i<N;i++)
    tmp[i] = hash[hashid*N + i];

  uint32_t localModulos[N-2];
#pragma unroll
  for(int i=0;i<N-2;i++)
    localModulos[i] = modulos[PCOUNT*i + id];

  uint32_t nFixedFactorMod = mod32(tmp,N-1,localModulos,nPrime);
  if(nFixedFactorMod==0){
#pragma unroll
    for(uint32_t line=0;line<WIDTH;line++){
      offset1[PCOUNT*line+id]=0;
      offset2[PCOUNT*line+id]=0;
    }
    return;
  }

  uint32_t nFixedInverse = int_invert(nFixedFactorMod,nPrime);
#pragma unroll
  for(uint32_t layer=0;layer<WIDTH;layer++){
    offset1[PCOUNT*layer+id] = nFixedInverse;
    offset2[PCOUNT*layer+id] = nPrime - nFixedInverse;
    nFixedInverse = (nFixedInverse & 1)? (nFixedInverse+nPrime)/2 : nFixedInverse/2;
  }
}
